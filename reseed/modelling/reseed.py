import numpy as np
import torch as th
import torch.nn as nn
from torch.optim.lr_scheduler import ExponentialLR, StepLR
from types import SimpleNamespace
import typing as t
import yaml
from torch.distributions import Normal
from reseed.modelling.transformer import TextDecoder, HFTextDecoder
from reseed.modelling.transformer import LatentStateHead, ProjectionHead
from reseed.modelling.state_autoencoder import StateAutoEncoder
from reseed.modelling.warmup_scheduler import WarmUpScheduler


class ReSEED(nn.Module):
    def __init__(self, tokenizer, pretrained_model, args, arity_groups: t.Tuple=(None,),
                 max_seq_length: int=0, num_diff_actions: int=0):
        super().__init__()
        self.name = 'reseed'
        self.args = args

        pretrained_model_name, pretrained_model_tag = pretrained_model
        self.use_hf = pretrained_model_tag and 'hf' in pretrained_model_tag

        # Set up language decoder
        # if self.use_hf:
        self.tokenizer = tokenizer
        self.text_decoder = HFTextDecoder(tokenizer, self.args)

        print(f"Number of parameters in text decoder: {sum(p.numel() for p in self.text_decoder.parameters())}")
        # else:
        #     self.text_decoder = TextDecoder(tokenizer, self.args)

        # Setup Trajectory Auto-Encoder
        if self.args.cont or self.args.mse or self.args.rce or self.args.cls_method in ['oracle', 'refeed']:
            self.state_encoder = StateAutoEncoder(arity_groups, self.args)
            self.latent_state_to_cls = ProjectionHead(self.args, self.args.d_proj, self.args.d_model)
            print(f"Number of parameters in latent state to cls: {sum(p.numel() for p in self.latent_state_to_cls.parameters())}")
            if self.args.use_rnn:
                self.cls_to_init_latent_state = LatentStateHead(self.args, self.args.d_model, self.args.d_model)
                self.cls_to_latent_action = LatentStateHead(self.args, self.args.d_model, self.args.d_model)
                self.rnn_to_latent_state = LatentStateHead(self.args, self.args.d_model, self.args.d_proj)
                self.wm = nn.GRU(self.args.d_model, self.args.d_model, batch_first=True)
            else:
                self.cls_to_latent_state = LatentStateHead(self.args, self.args.d_model, self.args.d_proj)
                print(f"Number of parameters in cls to latent state: {sum(p.numel() for p in self.cls_to_latent_state.parameters())}")

            if self.args.variational:
                self.mu_head = nn.Linear(self.args.d_proj, self.args.d_proj)
                self.logvar_head = nn.Linear(self.args.d_proj, self.args.d_proj)
                if not self.args.use_rnn:
                    self.cls_to_latent_state = LatentStateHead(self.args, self.args.d_model, self.args.d_proj)
        else:
            self.state_encoder = None
        
        self.initializer_range = 0.02
        self.apply(self._init_weights)

        # Value taken from: https://huggingface.co/docs/transformers/model_doc/clip#transformers.CLIPConfig
        self.logit_scale_init_value = 2.6592
        self.logit_scale = nn.Parameter(th.ones([]) * self.logit_scale_init_value)

        if pretrained_model_tag is not None:
            self.load(pretrained_model_name, pretrained_model_tag)


    # def get_embeddings(self, modality, trajectory, attention_mask):
    #     return self.modality_encoders[modality](trajectory, attention_mask)

    def forward(self, modality, model_input, attention_mask):
        raise RunTimeError('forward in concept_learner should not be called')

    def embed_text(self, input_ids: th.Tensor, attention_mask: th.Tensor, latent_state_embs=None, position_ids=None, 
                   return_text_embs_only=False):
        # Go from latent state to state replacement token
        state_token_replacement = self.latent_state_to_cls(latent_state_embs) if latent_state_embs is not None else None
        # Embed text
        return_embs = self.text_decoder(input_ids, attention_mask, state_token_replacement, position_ids)
        latent_embs_required = self.args.cont or self.args.mse or self.args.rce or self.args.cls_method in ['oracle', 'refeed']
        if not latent_embs_required or return_text_embs_only:
            pass
        elif self.args.cls_method == 'oracle':
            return_embs['latent_state_embs'] = latent_state_embs
        elif self.args.use_rnn:
            out_embs = return_embs['out_embs']

            is_cls_token = input_ids == self.tokenizer.cls_token_id
            num_cls_tokens = th.sum(is_cls_token, dim=1, keepdim=True)
            max_cls_tokens = th.max(num_cls_tokens)

            batch_size, max_seq_length, emb_dim = out_embs.shape

            # h_0 for the RNN
            init_state_cls_embs = th.zeros(1, batch_size, emb_dim, device=out_embs.device)
            # input for the RNN
            # minus to account for the first CLS token, which we add back in later
            action_cls_embs = th.zeros(batch_size, max_cls_tokens - 1, emb_dim, device=out_embs.device)
            rnn_out_indices = th.zeros(batch_size, max_cls_tokens, dtype=th.long, device=out_embs.device)

            # Process CLS tokens in order (1st, 2nd, 3rd, etc.)
            for cls_idx in range(max_cls_tokens):
                # Find the position of the (cls_idx+1)th CLS token in each sequence
                cls_ordinal = th.cumsum(is_cls_token, dim=1) == cls_idx + 1
                # Determine which sequences have this CLS token
                has_cls = (th.sum(cls_ordinal, dim=1) > 0)
                # Replace the CLS token with the embedded action
                # For sequences that have this many CLS tokens, get the embeddings
                # For those that don't, use zeros
                cls_embs = th.zeros(batch_size, emb_dim, device=out_embs.device)
                cls_embs[has_cls] = out_embs[cls_ordinal & is_cls_token]

                if cls_idx == 0:
                    init_state_cls_embs[0] = cls_embs
                else:
                    action_cls_embs[:, cls_idx-1] = cls_embs

                rnn_out_indices[has_cls, cls_idx] = 1

            # Pass through RNN
            init_latent_state = self.cls_to_init_latent_state(init_state_cls_embs)
            latent_actions = self.cls_to_latent_action(action_cls_embs)
            output, hidden = self.wm(latent_actions, init_latent_state)
            # combine initial latent state with RNN predicted future latent states
            latent_state_embs = th.cat([init_latent_state.squeeze().unsqueeze(1), output], dim=1)
            # Extract correct (i.e. non-padded) output from RNN
            latent_state_embs = latent_state_embs[rnn_out_indices.bool()]
            if self.args.variational:
                mu, logvar = self.mu_head(latent_state_embs), self.logvar_head(latent_state_embs)
                return_embs['latent_state_dist'] = Normal(mu, th.exp(0.5 * logvar))
                return_embs['latent_state_embs'] = return_embs['latent_state_dist'].rsample() if self.training else mu
            else:
                return_embs['latent_state_embs'] = self.rnn_to_latent_state(latent_state_embs)
        else:
            if self.args.variational:
                out_embs = self.cls_to_latent_state(return_embs['out_embs'][input_ids == self.tokenizer.cls_token_id])
                mu, logvar = self.mu_head(out_embs), self.logvar_head(out_embs)
                return_embs['latent_state_dist'] = Normal(mu, th.exp(0.5 * logvar))
                return_embs['latent_state_embs'] = return_embs['latent_state_dist'].rsample() if self.training else mu
            else:
                return_embs['latent_state_embs'] = self.cls_to_latent_state(return_embs['out_embs'][input_ids == self.tokenizer.cls_token_id])
        return return_embs

    def embed_state(self, states: t.Dict, actions: t.Dict, **kwargs):
        # Embed trajectory
        state_inputs = (states['input'], actions['input'])
        state_attention_mask = (states['attention_mask'], actions['attention_mask'])
        return self.state_encoder(state_inputs, state_attention_mask, **kwargs)

    def inference_decoding(self, input_ids, attention_mask, max_new_tokens, latent_state_embs=None):
        state_token_replacement = self.latent_state_to_cls(latent_state_embs) if latent_state_embs is not None else None
        return self.text_decoder.inference_decoding(input_ids, attention_mask, max_new_tokens, state_token_replacement)

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, nn.Linear):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias.data, 0.0)
        elif isinstance(module, nn.Embedding):
            nn.init.xavier_uniform_(module.weight)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.weight, 1.0)
            nn.init.constant_(module.bias, 0.0)

    def setup_optimizer(self, dataloader, total_epochs):
        print('num_batches_per_epoch:', len(dataloader))
        self.total_epochs = total_epochs
        self.warmup_schedulers = {}
            
        if self.args.ae_training != 'ec': # equal co-training
            text_decoder_params = list(self.text_decoder.parameters()) + [self.logit_scale]
            self.optimizer = th.optim.AdamW(text_decoder_params, lr=self.args.lr, betas=(0.9, 0.98), eps=1e-06, weight_decay=self.args.wd)
        else:
            # Print all parameters by name
            print("All model parameters:")
            for name, param in self.named_parameters():
                print(f"Parameter: {name}, Shape: {param.shape}")
            self.optimizer = th.optim.AdamW(self.parameters(), lr=self.args.lr, betas=(0.9, 0.98), eps=1e-06, weight_decay=self.args.wd)
        lr_scheduler = ExponentialLR(self.optimizer, self.args.dr)
        #lr_scheduler = StepLR(self.optimizers[group_name], step_size=20, gamma=0.99)
        warmup_steps = self.args.warmup_steps #int(len(dataloader) * total_epochs * 0.05)
        print(f'Warming up for {warmup_steps} steps')

        self.warmup_scheduler = WarmUpScheduler(self.optimizer, lr_scheduler,
                                                len_loader=1,
                                                warmup_steps=warmup_steps,#max(, 200),
                                                warmup_start_lr=self.args.lr * 0.001,
                                                warmup_mode='linear')
        self.optimizer.zero_grad()
        self.setup_ae_optimizer(dataloader, total_epochs)

    def setup_ae_optimizer(self, dataloader, total_epochs, for_pretraining=False):
        if self.state_encoder is not None and self.args.ae_training != 'ec': # ec = equal co-training
            ae_params = self.state_encoder.parameters()
            ae_lr = 0.0001 if for_pretraining else self.args.lr * 0.2
            self.ae_optimizer = th.optim.Adam(ae_params, lr=ae_lr, betas=(0.9, 0.98), eps=1e-06, weight_decay=0.0001)
            self.ae_optimizer.zero_grad()
            if self.args.ae_training in ['sc', 'pt'] and not for_pretraining:
                ae_lr_scheduler = ExponentialLR(self.ae_optimizer, self.args.dr)
                warmup_steps = int(len(dataloader) * total_epochs * 0.1)
                self.ae_warmup_scheduler = WarmUpScheduler(self.ae_optimizer, ae_lr_scheduler,
                                                           len_loader=1,
                                                           warmup_steps=warmup_steps,#max(, 200),
                                                           warmup_start_lr=ae_lr * 0.001,
                                                           warmup_mode='linear')
        else:
            self.ae_optimizer = None

    def set_zero_grad(self):
        self.optimizer.zero_grad()
        if self.ae_optimizer is not None:
            self.ae_optimizer.zero_grad()

    def update(self, epoch: int):
        self.optimizer.step()
        self.warmup_scheduler.step()
        if self.ae_optimizer is not None and self.args.ae_training not in ['pf']:
            if self.args.ae_training == 'pt' and epoch > (self.total_epochs // 2):
                self.update_ae()
            else:
                self.update_ae(in_pretraining=True)

    def zero_grad_ae(self):
        if self.ae_optimizer is not None:
            self.ae_optimizer.zero_grad()

    def update_ae(self, in_pretraining=False):
        if self.ae_optimizer is not None:
            if in_pretraining:
                self.ae_optimizer.step()
            else:
                self.ae_optimizer.step()
                self.ae_warmup_scheduler.step()

    def save(self, name, tag):
        self.save_text_encoder(name, tag)
        self.save_traj_encoder(name, tag)

    def load(self, name, tag):
        self.load_text_encoder(name, tag)
        self.load_traj_encoder(name, tag)

    def save_text_encoder(self, name, tag):
        self.text_decoder.save(f'{name}_text_enc', tag)
        print(f'Text encoder saved to: {self.args.base_dir} / models / {name}_{tag}_text_enc')

    def save_traj_encoder(self, name, tag):
        if self.state_encoder is not None:
            self.state_encoder.save(f'{name}_traj_enc', tag)
            print(f'Trajectory encoder saved to: {self.args.base_dir} / models / {name}_{tag}_traj_enc')

    def load_text_encoder(self, name, tag):
        try:
            self.text_decoder.load(name + f'_text_enc', tag)
        except FileNotFoundError:
            print(f'Model {name}_text_enc not found. Training from scratch')

    def load_traj_encoder(self, name, tag):
        try:
            if self.state_encoder is not None:
                self.state_encoder.load(name + f'_traj_enc', tag)
        except FileNotFoundError:
            print(f'Model {name}_traj_enc not found. Training from scratch')
