import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from reseed.modelling.utils import normalize, save_metrics_to_csv
from typing import List, Union, Tuple, Dict, Any
import wandb
import pandas as pd
import os
from torch.distributions import kl_divergence
from reseed.modelling.reseed import ReSEED

TESTING = os.uname()[1] == 'stephane-ao'  # True on local machine, False on server
IGNORE_INDEX = -100

class ConceptTrainer():
    def __init__(self, tokenizer, dataset, pretrained_model, exp_name, args):
        super().__init__()
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.exp_name = exp_name
        self.args = args
        self.class_weights = self.calculate_class_weights()
        self.model = ReSEED(tokenizer, pretrained_model, args, **self.dataset.get_kwargs())
        self.model.to(self.args.device)
        self._device = args.device
        self.important_token_ids = None
        # Used for batch accumulation
        self.update_step = 0
        self.num_accumulation_steps = 1
        # TODO remove low cpu batch
        self.batch_size = 3 if str(self._device) == 'cpu' else self.args.batch_size
    
    def pretrain_ae(self):
        """Pretrain the autoencoder using early stopping on validation loss"""
        print('Pretraining autoencoder...')
        best_val_loss = float('inf')
        patience = 10  # Number of epochs to wait before early stopping
        patience_counter = 0
        
        self.model.setup_ae_optimizer(None, 400, for_pretraining=True)

        num_epochs = 400 if not TESTING else 10
        
        # Training loop
        for epoch in range(num_epochs):
            self.model.train()
            epoch_loss = 0
            num_batches = 0
            
            # Training pass
            # Set up dataloader
            self.dataset.set_split('train')
            train_dataloader = th.utils.data.DataLoader(self.dataset, batch_size=self.args.batch_size, shuffle=False, 
                                                        num_workers=self.args.num_workers)
            for batch in train_dataloader:
                # Move batch to device
                for k, v in batch.items():
                    if isinstance(v, dict):
                        batch[k] = {k_: v_.to(self._device) for k_, v_ in batch[k].items()}
                    else:
                        batch[k] = v.to(self._device)
                        
                true_states = batch['states']['labels']
                true_states = true_states[batch['states']['attention_mask'].squeeze() == 1]
                self.model.zero_grad_ae()

                loss = 0
                
                # Get reconstructed states from autoencoder
                embeddings = self.model.embed_state(batch['states'], batch['actions'], decode=True)
                pred_states, latent_states = embeddings['state_reconst'], embeddings['latent_state_embs']

                if self.args.variational:
                    # Calculate reconstruction loss
                    loss += embeddings['kl_div']

                # Calculate reconstruction loss
                reconst_loss, _ = self.ae_loss(pred_states, true_states)
                loss += reconst_loss
                # Apply contrastive loss on latent states to encourage diversity
                # contrastive_loss, _ = self.contrastive_loss(latent_states.squeeze(), latent_states.squeeze())
                # Weight for contrastive loss (can be adjusted)
                # contrastive_weight = 0.1
                # Combine losses
                # loss = reconst_loss + contrastive_weight * contrastive_loss

                # print(latent_states.shape)
                # loss = loss + 0.1 * self.model.traj_encoder.orthogonality_loss(latent_states.squeeze())

                loss.backward()
                self.model.update_ae(in_pretraining=True)
                
                epoch_loss += loss.item()
                num_batches += 1
                
            train_loss = epoch_loss / num_batches
            
            # Validation pass
            self.model.eval()
            val_loss = 0
            num_val_batches = 0
            
            with th.no_grad():
                self.dataset.set_split('val')
                val_dataloader = th.utils.data.DataLoader(self.dataset, batch_size=self.args.batch_size, shuffle=False, 
                                                          num_workers=self.args.num_workers)
                for batch in val_dataloader:
                    # Move batch to device
                    for k, v in batch.items():
                        if isinstance(v, dict):
                            batch[k] = {k_: v_.to(self._device) for k_, v_ in batch[k].items()}
                        else:
                            batch[k] = v.to(self._device)

                    true_states = batch['states']['labels']
                    true_states = true_states[batch['states']['attention_mask'].squeeze() == 1]

                    # th.set_printoptions(profile="full")
                    # print(batch['states']['input'][0])
                    # exit()
                    
                    pred_states = self.model.embed_state(batch['states'], batch['actions'], decode=True)['state_reconst']
                    loss, _ = self.ae_loss(pred_states, true_states)
                    val_loss += loss.item()
                    num_val_batches += 1
                    
            val_loss = val_loss / num_val_batches
            
            print(f'Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}')
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.model.save_traj_encoder(self.exp_name, 'best')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'Early stopping triggered after {epoch + 1} epochs')
                    # Load best model
                    self.model.load_traj_encoder(self.exp_name, 'best')
                    break
        print('Pretraining autoencoder complete')

    def ae_loss(self, pred_state, true_state):
        batch_size = true_state.shape[0]
        true_state = true_state.reshape((batch_size, -1)).squeeze()
        group_sizes, arities = zip(*self.dataset.arity_groups)
        # True state (label) grouped by arity of input data
        state_labels = th.split(true_state, group_sizes, dim=-1)

        state_reconst_loss = 0
        # Compute the cross-entropy loss for each component
        for i in range(len(state_labels)):
            # Reshape and extract correct "channel" that maps to tuple element above
            logits = pred_state[i].reshape((batch_size * group_sizes[i], arities[i])).float()
            label = state_labels[i].reshape((batch_size * group_sizes[i],)).long()
            
            weights = self.class_weights[i]

            # th.set_printoptions(profile="full")
            # print(logits)
            # print(label)
            # exit(0)
            state_reconst_loss += F.cross_entropy(logits, label, weight=weights)

        # Optionally average the loss
        state_reconst_loss = state_reconst_loss / len(state_labels)

        return state_reconst_loss, {'ae': state_reconst_loss.item()}

    def calculate_class_weights(self):
        """Calculate class weights for each group based on state distribution"""
        self.dataset.set_split('train')
        class_weights = []
        
        # Get total number of states in dataset
        total_states = len(self.dataset.states)
        
        # For each group
        for group_idx, (group_size, arity) in enumerate(self.dataset.arity_groups):
            # Initialize counts for each class
            class_counts = th.zeros(arity)
            
            # Process memmap in chunks to avoid memory issues
            chunk_size = 10000
            for i in range(0, total_states, chunk_size):
                chunk = self.dataset.states[i:min(i+chunk_size, total_states)]
                # Reshape to get the relevant group's data
                chunk = chunk.reshape(-1, *self.dataset.state_shape)
                # Count occurrences of each class
                for j in range(arity):
                    class_counts[j] += (chunk == j).sum()
                
            # Calculate weights as inverse of frequency
            weights = 1.0 / class_counts
            # Normalize weights
            weights = weights / weights.sum() * arity
            
            class_weights.append(weights)

        # Move weights to device
        class_weights = [w.to(self.args.device) for w in class_weights]
        return class_weights

    def contrastive_loss(self, text_state_embs: th.Tensor, traj_state_embs: th.Tensor):
        """
        Calculate and return the contrastive loss between text and trajectories
        :param text_cls_tokens: text representations to compare to
        :param traj_cls_tokens: trajectory representations to compare to
        :return: Loss (float) and metrics (dict)
        """
        # Calculate the cosine similarity of the logits between each modality type
        metrics = {}
        total_loss = 0
        # Clip max comes form original clip paper section 2.5
        logit_scale = th.clip(self.model.logit_scale.exp(), max=100)
        num_comparisons = text_state_embs.shape[0]
        labels = th.arange(num_comparisons, device=self._device)

        # Normalize embeddings
        text_state_embs, traj_state_embs = normalize(text_state_embs), normalize(traj_state_embs)
        # Calculate cosine similarities
        text_logits = th.matmul(text_state_embs, traj_state_embs.t()) * logit_scale
        traj_logits = text_logits.t()
        # Calculate loss
        loss = (F.cross_entropy(text_logits, labels) + F.cross_entropy(traj_logits, labels)) / 2
        total_loss += loss
        # Calculate metrics
        _, preds = th.max(text_logits, dim=1)
        acc = th.mean((preds == labels).float())
        metrics[f'cont_acc'] = acc.item()
        metrics[f'cont_loss'] = loss.item()

        return total_loss, metrics

    def mse_loss(self, text_state_embs: th.Tensor, traj_state_embs: th.Tensor):
        """
        Calculate and return the contrastive loss between text and trajectories
        :param text_cls_tokens: text representations to compare to
        :param traj_cls_tokens: trajectory representations to compare to
        :return: Loss (float) and metrics (dict)
        """
        # Calculate the cosine similarity of the logits between each modality type
        metrics = {}
        total_loss = 0

        # Calculate loss
        loss = F.mse_loss(text_state_embs, traj_state_embs)
        total_loss += loss
        # Calculate metrics
        metrics[f'mse_loss'] = loss.item()
        return total_loss, metrics

    def causal_lm_loss(self, input_ids, attention_mask, labels, latent_state_embs=None, metric_key=''):
        """
        Calculates a reconstruction loss (e.g. causal language modelling) by predicting true values of future tokens
        :param modalities: List[Str] Modalities to predict masked tokens for
        :param labels: Dict[str, np.array]. Labels
        :return:
        """
        if self.args.att_only_last_cls or self.args.att_only_last_cls_only:
            # Remove attention from all CLS tokens except the last one
            # Create a mask where elements are True for all CLS tokens except the last one in each sequence
            mask = th.cumsum(input_ids == self.tokenizer.cls_token_id, dim=1) < th.sum(input_ids == self.tokenizer.cls_token_id, dim=1, keepdim=True)
            # Make sure we only consider positions that are actually CLS tokens
            if self.args.att_only_last_cls:
                mask = mask & (input_ids == self.tokenizer.cls_token_id)
            # Set attention to 0 for all CLS tokens except the last one
            attention_mask[mask] = 0

        embeddings = self.model.embed_text(input_ids, attention_mask, latent_state_embs=latent_state_embs, return_text_embs_only=True)

        logits = embeddings['decoded_text'][:, :-1]
        labels = labels[:, 1:]

        metrics = {}
        _, preds_ids = th.max(logits, dim=-1)

        # labels should already have non masked indices set to ignore index
        batch_size, seq_len, _ = logits.shape

        # Create a mask where each element is True if it is before the LAST CLS token in its row
        mask = th.cumsum(labels == self.tokenizer.cls_token_id, dim=1) < th.sum(labels == self.tokenizer.cls_token_id, dim=1, keepdim=True)
        # Apply the mask
        labels[mask] = IGNORE_INDEX
        labels[labels == self.tokenizer.cls_token_id] = IGNORE_INDEX

        causal_lm_loss = nn.functional.cross_entropy(logits.reshape(batch_size * seq_len, -1),
                                                     labels.reshape(batch_size * seq_len),
                                                     ignore_index=IGNORE_INDEX)

        metrics[metric_key + 'clm_loss'] = causal_lm_loss.item()

        preds_ids = preds_ids.cpu().numpy()
        np_labels = labels.cpu().numpy()
        acc_mask = np_labels != IGNORE_INDEX
        metrics[metric_key + 'clm_acc'] = np.mean( preds_ids[acc_mask] == np_labels[acc_mask] )
        preds_ids[np_labels == IGNORE_INDEX] = IGNORE_INDEX
        metrics[metric_key + 'clm_exact_match'] = np.sum(np.all(preds_ids == np_labels, axis=1)).item()

        # if self.print_example:
        #     np_inputs = input_ids.cpu().numpy()
        #     # np_inputs[np_labels == IGNORE_INDEX] = self.dataset.tokenizer.eos_token_id
        #     preds_ids[np_labels == IGNORE_INDEX] = self.dataset.tokenizer.eos_token_id
        #     np_labels[np_labels == IGNORE_INDEX] = self.dataset.tokenizer.eos_token_id
        #     print('INPUT:', self.dataset.tokenizer.decode(np_inputs[0], skip_special_tokens=True))
        #     print('PRED:', self.dataset.tokenizer.decode(preds_ids[0], skip_special_tokens=True))
        #     print('TRUE:', self.dataset.tokenizer.decode(np_labels[0], skip_special_tokens=True))

        return causal_lm_loss, metrics

    def causal_lm_eval(self, input_ids, attention_mask, labels, latent_state_embs=None, metric_key=''):
        start_state_len = input_ids.shape[1]

        pred_seq, logits = self.model.inference_decoding(input_ids, attention_mask, self.dataset.max_labels_text_len,
                                                         latent_state_embs=latent_state_embs)

        # Pad to length of labels
        if pred_seq.shape[1] < labels.shape[1]:
            pred_seq = F.pad(pred_seq, (0, labels.size(1) - pred_seq.size(1)), mode='constant',
                             value=self.dataset.tokenizer.eos_token_id)
        # Set irrelevant tokens to pad_token_id to make sure it doesn't effect exact match
        pred_seq[labels == self.dataset.tokenizer.pad_token_id] = self.dataset.tokenizer.pad_token_id

        # pick a random example, if incorrect, print it
        random_idx = np.random.randint(0, len(input_ids))
        if np.random.rand() < 0.25:
            print('INPUT:', self.dataset.tokenizer.decode(input_ids[random_idx], skip_special_tokens=True))
            print('PRED:', self.dataset.tokenizer.decode(pred_seq[random_idx].long(), skip_special_tokens=True))#.strip('.') + '.')
            print('TRUE:', self.dataset.tokenizer.decode(labels[random_idx], skip_special_tokens=True))

        metrics = self.dataset.get_eval_metrics(pred_seq, labels, metric_key)

        return 0, metrics


    def get_alignment_loss(self, batch, latent_state_embs=None, eval_=False):
        """
        Calculates and returns the alignment loss and metricsbetween text and trajectory.
        Additionally returns the latent state embeddings.
        """
        total_loss = th.tensor(0.).to(self._device)
        metrics = {}

        # Embed trajectory
        if self.args.cont or self.args.mse or self.args.rce or 'refeed' in self.args.cls_method or 'oracle' in self.args.cls_method:
            state_model_output = self.model.embed_state(batch['states'], batch['actions'], decode=(self.args.traj_loss == 'ae'))
            # Retrieve traj cls token(s). 
            state_embs = state_model_output['latent_state_embs'].squeeze()
            if self.args.traj_loss == 'ae':
                true_states = batch['states']['labels']
                true_states = true_states[batch['states']['attention_mask'].squeeze() == 1]
                ae_loss, ae_metrics = self.ae_loss(state_model_output['state_reconst'], true_states)
                if self.args.variational:
                    ae_loss += state_model_output['kl_div']
                total_loss = total_loss + ae_loss
                metrics.update(ae_metrics)

        if self.args.cls_method == 'oracle':
            latent_state_embs = state_embs
        elif latent_state_embs is not None:
            latent_state_embs = latent_state_embs
        else:
            latent_state_embs = None
        
        # print(latent_state_embs[0])
        # print(latent_state_embs[1])
        # print('--------------------------------')

        # Embed text
        input_ids, attention_mask = batch['text']['input'], batch['text']['attention_mask']

        position_ids = None
        # If eval, adjust inputs for left padding
        if eval_:
            position_ids = attention_mask.long().cumsum(dim=-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 0)

            # Trim all tensors to remove unnecessary left padding
            curr_length = th.max(position_ids) + 1
            amount_to_trim = input_ids.shape[1] - curr_length

            input_ids = input_ids[:, amount_to_trim:]
            position_ids = position_ids[:, amount_to_trim:]
            attention_mask = attention_mask[:, amount_to_trim:]
        
        text_model_output = self.model.embed_text(input_ids, attention_mask, position_ids=position_ids, 
                                                  latent_state_embs=latent_state_embs)
        text_state_embs = text_model_output['latent_state_embs']

        if self.args.kl:
            kl_div = kl_divergence(state_model_output['latent_state_dist'], text_model_output['latent_state_dist']).mean()
            total_loss = total_loss + kl_div
            metrics[f'kl_div_loss'] = kl_div.item()

        # Get contrastive loss
        if self.args.cont:
            cont_loss, cont_metrics = self.contrastive_loss(text_state_embs, state_embs)
            total_loss = total_loss + cont_loss
            metrics.update(cont_metrics)

        # (optional) Mean square error loss
        if self.args.mse:
            mse_loss, mse_metrics = self.mse_loss(text_state_embs, state_embs)
            total_loss = total_loss + mse_loss
            metrics.update(mse_metrics)

        # (optional) Language state decoding loss (i.e. decode the true state using the text latent state embeddings)
        if self.args.rce: 
            if text_state_embs is None:
                raise ValueError('hmm thats not right, text_state_embs is None')
            state_reconst = self.model.state_encoder.decode(text_state_embs)
            true_states = batch['states']['labels']
            true_states = true_states[batch['states']['attention_mask'].squeeze() == 1]
            ld_loss, ld_metrics = self.ae_loss(state_reconst, true_states)
            total_loss = total_loss + ld_loss
            ld_metrics = {k.replace('ae', 'ld'): v for k, v in ld_metrics.items()}
            metrics.update(ld_metrics)

        return total_loss, metrics, text_state_embs
    
    def get_lm_reconstruction_loss(self, batch, latent_state_embs=None, eval_=False):
        """
        Calculate the reconstruction loss of the language model.
        """
        # Step 3. Causal language modelling loss on outcome
        if eval_:
            causal_lm_loss, clm_metrics = self.causal_lm_eval(batch['text']['input'],
                                                              batch['text']['attention_mask'],
                                                              batch['text']['labels'],
                                                              latent_state_embs=latent_state_embs)
        else:
            causal_lm_loss, clm_metrics = self.causal_lm_loss(batch['text']['input'],
                                                              batch['text']['attention_mask'],
                                                              batch['text']['labels'],
                                                              latent_state_embs=latent_state_embs)
        return causal_lm_loss, clm_metrics


    def evaluate_model(self, splits, epoch, final_eval=False):
        wandb_metrics = {}
        for split in splits:
            print(f'------------------------------------------------')
            print(f'---- Evaling on splits {split:20} ----')
            print(f'------------------------------------------------')
            if not final_eval:
                wandb_metrics[f'{split}_total_loss'] = []
            self.dataset.set_split(split)
            self.model.eval()
            dl = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=False, #collate_fn=self.dataset.collate_fn, 
                            num_workers=self.args.num_workers)

            with th.no_grad():
                for i, batch in enumerate(dl):
                    for k, v in batch.items():
                        if isinstance(v, dict):
                            batch[k] = {k_: v_.to(self._device) for k_, v_ in batch[k].items()}
                        else:
                            batch[k] = v.to(self._device)

                    metrics = {}
                    total_loss = 0
                    latent_state_embs = None
                    if self.args.cls_method != 'none':
                        align_loss, align_metrics, embs = self.get_alignment_loss(batch, latent_state_embs=latent_state_embs, eval_=final_eval)
                        metrics.update(align_metrics)

                        if self.args.cls_method in ['refeed', 'oracle']:
                            latent_state_embs = embs

                        total_loss += align_loss


                    lm_loss, lm_metrics = self.get_lm_reconstruction_loss(batch, latent_state_embs, eval_=final_eval)
                    total_loss += lm_loss
                    metrics.update(lm_metrics)
                    
                    if total_loss != 0 and not final_eval:
                        wandb_metrics[f'{split}_total_loss'].append(total_loss.item())
                    for k, v in metrics.items():
                        wandb_metrics[f'{split}_{k}'] = wandb_metrics.get(f'{split}_{k}', []) + [v]

        for k in wandb_metrics:
            if isinstance(wandb_metrics[k], list):
                if '_match' not in k:
                    wandb_metrics[k] = np.mean(wandb_metrics[k])
                elif '_match' in k and 'superglue' not in self.dataset.name:
                    wandb_metrics[k] = np.sum(wandb_metrics[k])
            else:
                wandb_metrics[k] = wandb_metrics[k]

        to_delete = []
        to_add = {}
        for k, v in wandb_metrics.items():
            if 'partial_match_tp' in k:
                # Extract the split from the key name
                split_prefix = k.split('_partial_match_tp')[0]                
                # Set the keys for precision, recall, and F1 calculation
                if wandb_metrics[f'{split_prefix}_partial_match_total_pred'] > 0:
                    to_add[f'{split_prefix}_partial_match_precision'] = wandb_metrics[f'{split_prefix}_partial_match_tp'] / wandb_metrics[f'{split_prefix}_partial_match_total_pred']
                else:
                    to_add[f'{split_prefix}_partial_match_precision'] = 0
                if wandb_metrics[f'{split_prefix}_partial_match_total_actual'] > 0:
                    to_add[f'{split_prefix}_partial_match_recall'] = wandb_metrics[f'{split_prefix}_partial_match_tp'] / wandb_metrics[f'{split_prefix}_partial_match_total_actual']
                else:
                    to_add[f'{split_prefix}_partial_match_recall'] = 0
                precision_plus_recall = to_add[f'{split_prefix}_partial_match_precision'] + to_add[f'{split_prefix}_partial_match_recall']
                if precision_plus_recall > 0:
                    precision_times_recall = to_add[f'{split_prefix}_partial_match_precision'] * to_add[f'{split_prefix}_partial_match_recall']
                    to_add[f'{split_prefix}_partial_match_f1'] = 2 * precision_times_recall / precision_plus_recall
                else:
                    to_add[f'{split_prefix}_partial_match_f1'] = 0

                to_delete.append(f'{split_prefix}_partial_match_tp')
                to_delete.append(f'{split_prefix}_partial_match_total_pred')
                to_delete.append(f'{split_prefix}_partial_match_total_actual')
        
        for k in to_delete:
            del wandb_metrics[k]
        
        wandb_metrics.update(to_add)
        
        if epoch >= 0:
            wandb_metrics['epoch'] = epoch
        else:
            wandb_metrics['n_samples'] = self.args.n_samples
            # wandb_metrics['lr_param'] = self.args.lr
            # wandb_metrics['bs_param'] = self.args.batch_size
        wandb.log(wandb_metrics)

        # Load pandas csv, add metrics, and save csv here
        if final_eval:
            save_metrics_to_csv(wandb_metrics, self.exp_name, self.args)
        
        return wandb_metrics.get('val_clm_exact_match', None) or 0

    def train_model(self, epochs, zero_shot=False):
        """
        :param schedule: A sequence of stages to train the models with. Each stage is defined by a Tuple where
                         the first element is the length of the stage (in epochs) and the second is the losses to use
                         during that stage. For fair comparison, each model should get the same number of epochs
        :return:
        """
        epochs = 0 if zero_shot else epochs
        highest_val_exact_acc, highest_npt_val_loss = 0, float('-inf')
        print(f'Training model for {epochs} epochs.')

        if self.args.ae_training in ['pf', 'pt'] and not zero_shot and (self.args.cont or self.args.mse or self.args.cls_method != 'none'):
            self.pretrain_ae()
            if self.args.ae_training == 'pf':
                # Freeze autoencoder weights after pretraining
                for param in self.model.state_encoder.parameters():
                    param.requires_grad = False

        self.dataset.set_split('train')
        dl = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.args.num_workers)
        self.model.setup_optimizer(dl, total_epochs=epochs)

        # Early stopping logic
        patience = 5  # Number of epochs without improvement before stopping
        patience_counter = 0

        epoch = 0
        for epoch in range(epochs):
            self.print_example = False
            print(f'Starting epoch {epoch}', flush=True)
            # Training
            self.model.train()
            self.dataset.set_split('train')
            #self.optimizer.zero_grad()
            wandb_metrics = {f'train_total_loss': []}
            self.model.set_zero_grad()
            for i, batch in enumerate(dl):
                for k, v in batch.items():
                    if isinstance(v, dict):
                        batch[k] = {k_: v_.to(self._device) for k_, v_ in batch[k].items()}
                    else:
                        batch[k] = v.to(self._device)

                total_loss = 0
                metrics = {}

                latent_state_embs = None
                # Get alignment loss
                if self.args.cls_method != 'none':
                    
                    align_no_grad = (self.args.two_step and i % 2 == 1)

                    if align_no_grad:
                        with th.no_grad():
                            align_loss, align_metrics, embs = self.get_alignment_loss(batch, latent_state_embs=latent_state_embs)
                    else:
                        align_loss, align_metrics, embs = self.get_alignment_loss(batch, latent_state_embs=latent_state_embs)
                    metrics.update(align_metrics)

                    if self.args.cls_method in ['refeed', 'oracle']:
                        latent_state_embs = embs

                    total_loss += align_loss

                llm_no_grad = (self.args.two_step and i % 2 == 0)

                # Get causal language modelling loss
                if llm_no_grad:
                    with th.no_grad():
                        lm_loss, lm_metrics = self.get_lm_reconstruction_loss(batch, latent_state_embs, eval_=False)
                else:
                    lm_loss, lm_metrics = self.get_lm_reconstruction_loss(batch, latent_state_embs, eval_=False)
                metrics.update(lm_metrics)

                total_loss += lm_loss
                total_loss.backward()
                self.model.update(epoch)
                self.model.set_zero_grad()
                total_loss = total_loss.item()
                
                # Ensure total_loss is a float for logging
                wandb_metrics[f'train_total_loss'].append(total_loss)
                for k, v in metrics.items():
                    wandb_metrics[f'train_{k}'] = wandb_metrics.get(f'train_{k}', []) + [v]


                # Model update with option for gradient accumulation
                # total_loss = total_loss / self.num_accumulation_steps
                # total_loss.backward()
                # self.update_step += 1
                # if self.update_step % self.num_accumulation_steps == 0:
                #     self.model.update(epoch)
                #     self.model.set_zero_grad()

                th.cuda.empty_cache()

            wandb_metrics = {k: (np.mean(wandb_metrics[k]) if isinstance(wandb_metrics[k], list) else wandb_metrics[k]) for k in wandb_metrics}
            wandb_metrics['lr'] = self.model.warmup_scheduler.get_last_lr()[0]
            wandb_metrics['epoch'] = epoch + 1
            wandb.log(wandb_metrics)

            if (epoch + 1) % max(1, 1024 // len(self.dataset)) == 0:
                # Validation
                val_exact_match = self.evaluate_model(['val'], epoch + 1, final_eval=False)
                if val_exact_match >= highest_val_exact_acc:
                    highest_val_exact_acc = val_exact_match
                    self.model.save(self.exp_name, 'best')
                    patience_counter = 0
                    if val_exact_match == len(self.dataset):
                        break
                else:
                    patience_counter += 1
                    # samples_without_improvement += len(self.args.n_samples)
                    print(f"No improvement for {patience_counter} epochs")
                    
                    # Check if we should stop based on patience or samples threshold
                    if patience_counter >= patience: # or samples_without_improvement >= max_samples_without_improvement:
                        print(f"Early stopping after {epoch + 1} epochs due to no improvement for {patience_counter} epochs or samples")
                        if self.args.dataset == 'abcds' and wandb_metrics['train_clm_exact_match'] < 40:
                            pass
                        else:
                            break

        # TEST
        self.model.load(self.exp_name, 'best')
        self.evaluate_model(self.dataset.eval_splits, epoch, final_eval=True)
        self.dataset.print_errors()


