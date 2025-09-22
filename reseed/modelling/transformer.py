from abc import ABC
import numpy as np
from pathlib import Path
import torch as th
import torch.nn as nn
from transformers import AutoConfig, GPT2LMHeadModel

from reseed.modelling.modality_processors import TextProcessor
from reseed.modelling.transformer_heads import TransformHead, TokenReconstructionHead, LatentStateHead, ProjectionHead
from reseed.modelling.utils import _init_weights, normalize

import typing as t
from types import SimpleNamespace


class TransformerMixin(object):

    def logits_to_output(self, logits):
        _, action_ids = th.max(logits, dim=-1)
        return action_ids

    def inference_decoding(self, start_seqs, attention_mask, max_new_tokens: int, state_token_replacement: t.Optional[th.Tensor]=None):
        with th.no_grad():
            if isinstance(start_seqs, np.ndarray):
                start_seqs = th.tensor(start_seqs, device=self.args.device)
            if isinstance(attention_mask, np.ndarray):
                attention_mask = th.tensor(attention_mask, device=self.args.device)

            position_ids = attention_mask.long().cumsum(dim=-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 0)

            # Trim all tensors to remove unnecessary left padding
            curr_length = th.max(position_ids) + 1
            new_length = 0
            amount_to_trim = start_seqs.shape[1] - curr_length
            start_seqs = start_seqs[:, amount_to_trim:]
            position_ids = position_ids[:, amount_to_trim:]
            attention_mask = attention_mask[:, amount_to_trim:]

            if self.args.att_only_last_cls or self.args.att_only_last_cls_only:
                mask = th.cumsum(start_seqs == self.tokenizer.cls_token_id, dim=1) < th.sum(start_seqs == self.tokenizer.cls_token_id, dim=1, keepdim=True)
                # Make sure we only consider positions that are actually CLS tokens
                if self.args.att_only_last_cls:
                    mask = mask & (start_seqs == self.tokenizer.cls_token_id)
                # Set attention to 0 for all CLS tokens except the last one
                attention_mask[mask] = 0
            
            # curr_seqs, att_mask = th.tensor(start_seqs, device=self.args.device, dtype=int), th.tensor(att_mask, device=self.args.device, dtype=int)
            input_ids = start_seqs
            batch_size, seq_len = start_seqs.shape
            # additional_padding = th.full((batch_size, max_length - seq_len), tokenizer.pad_token, device=self.args.device)
            # curr_seqs = th.cat((curr_seqs, additional_padding), dim=1)
            # curr_idxs = th.full((batch_size,), seq_len, device=self.args.device) - th.sum(curr_seqs == tokenizer.pad_token, dim=1) - 1
            dones = th.full((batch_size,), False, device=self.args.device)

            while not th.all(dones):
                full_output = self.forward(input_ids, attention_mask, state_token_replacement=state_token_replacement, position_ids=position_ids)
                full_logits = full_output['decoded_text']
                logits = full_logits[:, -1, :]# / temperature
                # logits = top_k_logits(logits, k=top_k)
                # log_probs = nn.functional.softmax(logits, dim=-1)

                new_tokens = th.argmax(logits, dim=1)
                # Replace any cls_token_id with eos_token_id in the new tokens. This should rarely happen, but causes issues if it does
                new_tokens = th.where(new_tokens == self.tokenizer.cls_token_id, 
                                      self.tokenizer.eos_token_id, 
                                      new_tokens)
                dones = th.logical_or(dones, new_tokens == self.tokenizer.eos_token_id)

                input_ids = th.cat((input_ids, new_tokens.reshape(batch_size, 1)), dim=1)
                attention_mask = th.cat( (attention_mask, th.ones( (batch_size, 1), device=self.args.device) ), dim=1)
                new_position_ids = position_ids[:, -1:].clone() + 1
                position_ids = th.cat( (position_ids, new_position_ids), dim=1)
                curr_length += 1
                new_length += 1
                if new_length >= max_new_tokens:
                    break

            decoded_seqs = input_ids[:, start_seqs.shape[1]:]

        return decoded_seqs, full_logits

    def save(self, name, tag):
        Path(self.base_dir / 'models').mkdir(parents=True, exist_ok=True)
        print(f'Saving model to: {self.base_dir} / models / {name}_{tag}')
        th.save(self.state_dict(), self.base_dir / 'models' / f'{name}_{tag}')

    def load(self, name, tag):
        tag = tag.strip('hf_')
        print(f'Loading model from: {self.base_dir} / models / {name}_{tag}')
        self.load_state_dict(th.load(self.base_dir / 'models' / f'{name}_{tag}', map_location=self.args.device), strict=False)


class TextDecoder(nn.Module, TransformerMixin):
    def __init__(self, tokenizer, args: SimpleNamespace=None):
        """
        Decoder Transformer.
        Based on: https://pytorch.org/docs/stable/_modules/torch/nn/modules/transformer.html#Transformer
        :param kwargs: kwargs that define the data. Requirements vary by dataset
        """
        super().__init__()
        self.args = args
        self.base_dir = args.base_dir
        self.tokenizer = tokenizer
        self.preprocessor = TextProcessor(tokenizer, self.args)
        # Decoder
        self.decoder_layers = nn.TransformerEncoderLayer(self.args.d_model, self.args.n_heads,
                                                         self.args.hidden_size, self.args.dropout_prob,
                                                         activation='gelu', batch_first=True)
        self.decoder_norm = nn.LayerNorm(self.args.d_model, eps=self.args.layer_norm_eps)
        self.decoder = nn.TransformerEncoder(self.decoder_layers, self.args.n_layers, self.decoder_norm)

        emb_weights = self.preprocessor.get_embedding_weights()
        self.lm_head = TokenReconstructionHead(self.args, emb_weights)
        self.latent_state_to_cls = ProjectionHead(self.args, self.args.d_proj, self.args.d_model)
        self.cls_to_latent_state = ProjectionHead(self.args, self.args.d_model, self.args.d_proj)

        self.to(self.args.device)

    def generate_square_subsequent_mask(self, sz: int) -> th.Tensor:
        """
        Generate a square mask for the sequence. The masked positions are filled with True.
        Unmasked positions are filled with False.
        """
        return th.triu(th.full((sz, sz), 1., device=self.args.device), diagonal=1).bool()

    def generate_causal_mask_for_left_padding(self, batch_size, seq_len, attention_mask):# pad_lengths, prefix_lengths):
        # -> batch_size x seq_len x seq_len.
        base_causal_mask = self.generate_square_subsequent_mask(seq_len).repeat(batch_size, 1, 1)
        causal_mask = th.full_like(base_causal_mask, False)

        pad_len = th.sum(attention_mask == 0, dim=1)
        # Unmasks the first pad_len tokens in each sequence since if they can't attend to themselves they become
        # NaN and mess everything else up

        for b in range(batch_size):
            causal_mask[b, pad_len[b]:, pad_len[b]:] = base_causal_mask[b, :seq_len-pad_len[b], :seq_len-pad_len[b]]

        if self.args.cls_method not in ['iter_cm', 'iter_pi', 'iter_cm+pi']:
            # Repeats per attention head. If above options are true, this is done in generate_causal_mask_and_position_ids_based_on_cls_token
            causal_mask = th.repeat_interleave(causal_mask, self.args.n_heads, dim=0).to(self.args.device)

        return causal_mask
        
    def generate_causal_mask_and_position_ids_based_on_cls_token(self, input_ids, base_causal_mask, base_position_ids):
        """
        Creates a causal mask and position ids such that the model views each cls token as a distinct step.
        Specifically, the causal mask is such that the model can only attend to tokens from the previous cls token to the current token (inclusive).
        And the position ids are such that the model views the steps starting from 1 from the previous cls token 
        NOTE: CLS tokens are at position 0, other tokens are at position 1, 2, ... This means that the first step is always 1.
        
        Args:
            input_ids (torch.Tensor): Input tensor of shape (batch_size, seq_len) containing token IDs
            
        Returns:
            th.Tensor: Causal attention mask of shape (batch_size * n_heads, seq_len, seq_len)
                            where True values are masked (cannot attend) and False values are unmasked (can attend)
        """
        # TODO: consider optimising this by removing the for loop if possible
        batch_size, seq_len = input_ids.shape

        # Add batch dimension to causal mask and position ids if they don't have one
        if base_causal_mask.ndim == 2:
            base_causal_mask = base_causal_mask.repeat(batch_size, 1, 1)
        if base_position_ids.ndim == 1:
            base_position_ids = base_position_ids.repeat(batch_size, 1)

        causal_mask = th.clone(base_causal_mask)
        position_ids = th.clone(base_position_ids)
        
        # Create base mask where all tokens can attend to all previous tokens
        # base_causal_mask = self.generate_square_subsequent_mask(seq_len).repeat(batch_size, 1, 1)
        # base_position_ids = th.arange(seq_len, device=self.args.device).repeat(batch_size, 1)

        cls_positions = (input_ids == self.tokenizer.cls_token_id).nonzero()

        for i, (batch_idx, cls_idx) in enumerate(cls_positions):
            causal_mask[batch_idx][cls_idx + 1:, :cls_idx] = True
            
            # if the first cls token in this batch
            if i == 0 or batch_idx != cls_positions[i - 1][0]:
                # first sequence starts at position 1 because position id 0 is solely for the cls token
                position_ids[batch_idx][:cls_idx] += 1
            # get next cls idx within this batch (or seq_len if no next cls idx)
            next_cls_idx = cls_positions[i + 1][1] if (i + 1 < len(cls_positions) and batch_idx == cls_positions[i + 1][0]) else seq_len
            # get the position id of the current cls token
            current_cls_position = position_ids[batch_idx][cls_idx].item()
            # shift all position ids after the current cls token by the position id of the current cls token to get position ids that start at 0 from the previous cls token
            position_ids[batch_idx][cls_idx:next_cls_idx] -= current_cls_position
        
        # Repeat mask for each attention head to match pytorch transformer input
        causal_mask = th.repeat_interleave(causal_mask, self.args.n_heads, dim=0)
        
        return causal_mask, position_ids

    def forward(self, input_ids: th.Tensor, attention_mask: th.Tensor, position_ids=None, 
                using_left_pad=False, latent_state_embs: t.Optional[th.Tensor]=None) -> t.Tuple[t.Dict[str, t.Any], th.Tensor]:
        """
        :param input_ids: Input ids to start decoding from
        :param attention_mask: Attention mask for input ids
        Returns
        """
        batch_size, seq_len = input_ids.shape

        causal_mask = (self.generate_causal_mask_for_left_padding(batch_size, seq_len, attention_mask)
                      if using_left_pad else
                      self.generate_square_subsequent_mask(seq_len))
        position_ids = self.preprocessor.get_position_ids(seq_len, position_ids)
        
        if self.args.cls_method in ['iter_cm', 'iter_pi', 'iter_cm+pi']:
            cm, pi = self.generate_causal_mask_and_position_ids_based_on_cls_token(input_ids, causal_mask, position_ids)
            if self.args.cls_method in ['iter_cm', 'iter_both']:
                causal_mask = cm
            if self.args.cls_method in ['iter_pi', 'iter_both']:
                position_ids = pi

        in_embs, attention_mask = self.preprocessor(input_ids, attention_mask, position_ids=position_ids)

        if self.args.cls_method == 'none':
            # Default LLM behaviour, 1-shot pass
            out_embs = self.decoder(in_embs,  mask=causal_mask, is_causal=False, src_key_padding_mask=(1 - attention_mask).bool())
            latent_state_embs = self.cls_to_latent_state(out_embs[input_ids == self.tokenizer.cls_token_id])

        elif latent_state_embs is not None:
            # 1-shot pass using pre-generated cls embeddings (either oracle, or previous passes)
            in_embs[input_ids == self.tokenizer.cls_token_id] = self.latent_state_to_cls(latent_state_embs)
            out_embs = self.decoder(in_embs,  mask=causal_mask, is_causal=False,#not using_left_pad,
                                    src_key_padding_mask=(1 - attention_mask).bool())

        elif self.args.cls_method in ['iter_refeed', 'iter_cm', 'iter_pi', 'iter_cm+pi']:
            # Iteratively do forward passes and update consecutive cls tokens
            # Count the number of cls tokens in each sequence
            cls_tokens_per_seq = th.sum(input_ids == self.tokenizer.cls_token_id, dim=1)
            # Get the maximum number of cls tokens in any sequence
            max_cls_tokens = th.max(cls_tokens_per_seq).item()
            # -1 because we do the final pass with gradients outside the loop
            for i in range(max_cls_tokens - 1):
                # iteratively update the embeddings for the cls tokens
                # no gradients are required for these passes since we can use the gradients from the final pass
                with th.no_grad():
                    out_embs = self.decoder(in_embs,  mask=causal_mask, is_causal=False,#not using_left_pad,
                                        src_key_padding_mask=(1 - attention_mask).bool())
                    # Get the embeddings for the i-th cls token in each sequence
                    latent_state_embs = out_embs[input_ids == self.tokenizer.cls_token_id]
                    # Transform the embeddings to the latent state space and normalize
                    latent_state_embs = self.cls_to_latent_state(latent_state_embs)
                    # Transform back to cls_embeddings and update the embeddings for the i-th cls token in each sequence
                    in_embs[input_ids == self.tokenizer.cls_token_id] = self.latent_state_to_cls(latent_state_embs)
            
            out_embs = self.decoder(in_embs,  mask=causal_mask, is_causal=False, src_key_padding_mask=(1 - attention_mask).bool())
            latent_state_embs = out_embs[input_ids == self.tokenizer.cls_token_id]
            latent_state_embs = self.cls_to_latent_state(latent_state_embs)

        elif self.args.cls_method == 'refeed':
            # Refeed the cls tokens through the decoder again, essentially doing a 2-shot pass
            out_embs = self.decoder(in_embs,  mask=causal_mask, is_causal=False, src_key_padding_mask=(1 - attention_mask).bool())
            # Get the embeddings for the i-th cls token in each sequence
            latent_state_embs = out_embs[input_ids == self.tokenizer.cls_token_id]
            # Transform the embeddings to the latent state space and normalize
            latent_state_embs = self.cls_to_latent_state(latent_state_embs)
            # Transform back to cls_embeddings and update the embeddings for the i-th cls token in each sequence
            in_embs[input_ids == self.tokenizer.cls_token_id] = self.latent_state_to_cls(latent_state_embs)

            out_embs = self.decoder(in_embs,  mask=causal_mask, is_causal=False,#not using_left_pad,
                                    src_key_padding_mask=(1 - attention_mask).bool())
            latent_state_embs = out_embs[input_ids == self.tokenizer.cls_token_id]
            latent_state_embs = self.cls_to_latent_state(latent_state_embs)

        return_embs = {'none': out_embs, 'decoded_text': self.lm_head(out_embs)}
        return return_embs, latent_state_embs

class HFTextDecoder(nn.Module, TransformerMixin):
    def __init__(self, tokenizer, args: SimpleNamespace):
        """
        Text decoder based on a hf model
        """
        super().__init__()
        self.preprocessor = None
        self.args = args
        self.hf_config = AutoConfig.from_pretrained(args.hf_model_name)
        self.tokenizer = tokenizer
        self.hf_config.n_embd = self.args.d_model
        self.hf_config.n_inner = self.args.hidden_size
        self.hf_config.n_layer = self.args.n_layers
        self.hf_config.n_head = self.args.n_heads
        self.base_dir = args.base_dir
        self.decoder = GPT2LMHeadModel(self.hf_config).to(self.args.device)
        self.decoder.resize_token_embeddings(len(self.tokenizer))
        self.to(self.args.device)

    def forward(self, input_ids: th.Tensor, attention_mask: th.Tensor, state_token_replacement=None, position_ids=None) -> t.Tuple[t.Dict[str, t.Any], th.Tensor]:
        """
        :param model_input: input modality. Input type depends on the modality being encoded (e.g. for text, use str)
        :param attention_mask: Attention mask on input modality. None if attention mask is dealt using modalit processor
        :return: Depending on if num classes has been defined and return_full_output, return either:
                 1) Full output of the transformer (all token embds). Shape = (batch size, seq len, d_model)
                 2) Single embedding for the full input (using the CLS token emb). Shape = (batch size, d_model)
                 3) If num classes has been defined, return logits. Shape = (batch size, num_classes)
        """
        # ATTENTION MASK HERE SHOULD BE 1st where we want att and 0s elsewhere
        batch_size, seq_len = input_ids.shape

        if position_ids is None:
            position_ids = th.arange(seq_len, device=self.args.device, dtype=int)
        
        if 'pi' in self.args.cls_method:
            position_ids = self.generate_position_ids_based_on_cls_token(input_ids, position_ids)

        if 'if' in self.args.type_ids:
            # Create a tensor that marks positions of cls tokens
            cls_positions = (input_ids == self.tokenizer.cls_token_id)
                
            # Create type_ids
            type_ids = th.zeros_like(input_ids, dtype=th.long, device=self.args.device)
            type_ones = (th.cumsum(cls_positions, dim=1) >= th.sum(cls_positions, dim=1, keepdim=True))
            type_ids[type_ones] = 1
            type_ids[cls_positions] = 0
        elif 'iaf' in self.args.type_ids:
            # Create a tensor that marks positions of cls tokens
            cls_positions = (input_ids == self.tokenizer.cls_token_id)
                
            # Create type_ids
            type_ids = th.ones_like(input_ids, dtype=th.long, device=self.args.device)
            type_zeros = (th.cumsum(cls_positions, dim=1) == 0)
            type_twos = (th.cumsum(cls_positions, dim=1) >= th.sum(cls_positions, dim=1, keepdim=True))
            type_ids[type_zeros] = 0
            type_ids[type_twos] = 2
            type_ids[cls_positions] = 1
        elif 'refeed' in self.args.type_ids:
            # Create type_ids
            type_ids = th.zeros_like(input_ids, dtype=th.long, device=self.args.device)

        elif self.args.type_ids != 'none':
            type_ids = th.zeros_like(input_ids, dtype=th.long, device=self.args.device)
        else:
            type_ids = None

        in_embs = self.decoder.transformer.wte(input_ids)
        if state_token_replacement is not None:
            # Update latent state embeddings if provided
            in_embs[input_ids == self.tokenizer.cls_token_id] = state_token_replacement
            if 'refeed' in self.args.type_ids:
                type_ids[input_ids == self.tokenizer.cls_token_id] = 1

        model_out = self.decoder.transformer(inputs_embeds=in_embs, attention_mask=attention_mask, token_type_ids=type_ids, position_ids=position_ids, use_cache=False)
        out_embs = model_out.last_hidden_state
        
        return_embs = {'out_embs': out_embs, 'decoded_text': self.decoder.lm_head(out_embs)}

        return return_embs
    

    # def inference_decoding(self, input_ids: th.Tensor, attention_mask: th.Tensor, max_new_tokens: int, latent_state_embs: t.Optional[th.Tensor]=None,
    #                        use_hf_decoding=False):
    #     if not use_hf_decoding:
    #         return super().inference_decoding(input_ids, attention_mask, max_new_tokens, latent_state_embs)


    #     output = self.decoder.generate(**{'input_ids': input_ids, 'attention_mask': attention_mask},
    #                                    max_new_tokens=max_new_tokens,
    #                                    return_dict_in_generate=True, output_scores=True,
    #                                    eos_token_id=self.tokenizer.eos_token_id,
    #                                    pad_token_id=self.tokenizer.pad_token_id,
    #                                    num_beams=1,
    #                                    do_sample=False)
        
    #     output.scores = th.softmax(th.stack(output.scores, dim=1), dim=-1)
    #     decoded_seqs = output.sequences

    #     return decoded_seqs, output.scores
    
    def generate_position_ids_based_on_cls_token(self, input_ids, base_position_ids):
        """
        Creates a causal mask and position ids such that the model views each cls token as a distinct step.
        Specifically, the causal mask is such that the model can only attend to tokens from the previous cls token to the current token (inclusive).
        And the position ids are such that the model views the steps starting from 1 from the previous cls token 
        NOTE: CLS tokens are at position 0, other tokens are at position 1, 2, ... This means that the first step is always 1.
        
        Args:
            input_ids (torch.Tensor): Input tensor of shape (batch_size, seq_len) containing token IDs
            
        Returns:
            th.Tensor: Causal attention mask of shape (batch_size * n_heads, seq_len, seq_len)
                            where True values are masked (cannot attend) and False values are unmasked (can attend)
        """
        # TODO: consider optimising this by removing the for loop if possible
        batch_size, seq_len = input_ids.shape

        # Add batch dimension to causal mask and position ids if they don't have one
        if base_position_ids.ndim == 1:
            base_position_ids = base_position_ids.repeat(batch_size, 1)

        position_ids = th.clone(base_position_ids)
        cls_positions = (input_ids == self.tokenizer.cls_token_id).nonzero()

        for i, (batch_idx, cls_idx) in enumerate(cls_positions):            
            # if the first cls token in this batch
            if i == 0 or batch_idx != cls_positions[i - 1][0]:
                # first sequence starts at position 1 because position id 0 is solely for the cls token
                position_ids[batch_idx][:cls_idx] += 1
            # get next cls idx within this batch (or seq_len if no next cls idx)
            next_cls_idx = cls_positions[i + 1][1] if (i + 1 < len(cls_positions) and batch_idx == cls_positions[i + 1][0]) else seq_len
            # get the position id of the current cls token
            current_cls_position = position_ids[batch_idx][cls_idx].item()
            # shift all position ids after the current cls token by the position id of the current cls token to get position ids that start at 0 from the previous cls token
            position_ids[batch_idx][cls_idx:next_cls_idx] -= current_cls_position
        
        # Repeat mask for each attention head to match pytorch transformer input
        return position_ids

    def load(self, name: str, tag: str):
        if tag == 'base_hf':
            print(f'Loading Pretrained HuggingFace Model {self.args.hf_model_name}')
            self.decoder = GPT2LMHeadModel.from_pretrained(self.args.hf_model_name).to(self.args.device)
            # Notice: resize_token_embeddings expect to receive the full size of the new vocabulary, i.e., the length of the tokenizer.
            self.decoder.resize_token_embeddings(len(self.tokenizer))
            self.args.d_model = self.decoder.config.n_embd
            self.args.hidden_size = self.decoder.config.n_inner
            self.args.n_layers = self.decoder.config.n_layer
            self.args.n_heads = self.decoder.config.n_head
            if self.args.freeze_position_ids:
                print(f'Freezing position embeddings for model')
                # Freeze the position embeddings in the GPT2 model
                for param in self.decoder.transformer.wpe.parameters():
                    param.requires_grad = False
                print(f'Position embeddings frozen successfully')
        else:
            print(f'Loading model from: {self.base_dir} / models / {name}_{tag}')
            self.load_state_dict(th.load(self.base_dir / 'models' / f'{name}_{tag}', map_location=self.args.device), strict=False)
            



if __name__ == '__main__':
    from reseed.arguments import get_arguments
    from reseed.modelling.utils import get_tokenizer
    args, _ = get_arguments()
    tokenizer = get_tokenizer(args)
    m = HFTextDecoder(tokenizer, args) 
    m.load('gpt2', 'base_hf')
    test_input = ['I love walking', 'The first program', 'My wife is a']
    test_label = [' my dog to the park', ' people write is hello world', ' great person']
    input = m.tokenizer(test_input, padding=True, return_tensors='pt', padding_side='left')
    label = m.tokenizer(test_label, padding=True, return_tensors='pt', padding_side='left')
    input = {k: v.to(m.args.device) for k, v in input.items()}
    generated_seqs, scores = m.inference_decoding(input['input_ids'], input['attention_mask'], label['input_ids'].shape[1], m.tokenizer, use_hf_decoding=True)
    print(generated_seqs)
    print(tokenizer.batch_decode(generated_seqs, skip_special_tokens=True))
    print('-' * 100)
    generated_seqs, scores = m.inference_decoding(input['input_ids'], input['attention_mask'], label['input_ids'].shape[1], m.tokenizer, use_hf_decoding=False)
    print(generated_seqs)
    print(tokenizer.batch_decode(generated_seqs, skip_special_tokens=True))
