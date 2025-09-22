from abc import ABC, abstractmethod
import math
import numpy as np
from PIL.Image import Image, fromarray
import torch as th
import torch.nn as nn
from transformers import CLIPTokenizer, CLIPImageProcessor

from types import SimpleNamespace
import typing as t


# NOTE: All attention masks here follow the hugging face convention of 1s for tokens, 0s for pads
# This differs from pytorch's convention (but I use HF tokenizers, so I made this call).
# When feeding into pytorch transformer models, use 1 - att_mask

class Processor(nn.Module, ABC):
    def __init__(self, args: SimpleNamespace):
        """
        :param args: args namespace to hold model parameters.
        """
        super().__init__()
        self.args = args
        self.LayerNorm = nn.LayerNorm(args.d_model, eps=args.layer_norm_eps)
        self.dropout = nn.Dropout(args.dropout_prob)

    @abstractmethod
    def forward(self, modality: t.Union[str, np.array, Image, t.Any], att_mask: t.Union[np.array, None]) -> \
                t.Tuple[th.Tensor, th.Tensor]:
        """
        Takes in the modality you want to process. Type and format of input will vary based on modality. For example,
        a text processor could take in a string whereas an image processor could take in a PIL.Image.
        Must return input embeddings and an attention mask to feed into a transformer.
        NOTE: Attention mask follows pytorch's format, not Hugging faces format. i.e. 0->unmasked, 1->masked
        modality: Input modality
        att_mask: Attention mask on modality. Some modality processors don't require this as they will generate it
                  themselves. In this case, pass in None
        Returns: Fully formed input tokens for a transformer (including all position/modality embeddings)
                 Attention mask for the input tokens. Both should be th.tensors on the correct device
        """
        pass

    def get_embedding_weights(self) -> th.Tensor:
        raise ValueError('Currently not implemented')

    def setup_position_embeddings(self, max_pos_emb, type='sincos'):
        self.max_pos_emb = max_pos_emb
        # if self.args.randomize_pos_embs:
        #     self.max_pos_emb *= 2
        if self.args.emb_type == 'sincos':
            position = th.arange(self.max_pos_emb).unsqueeze(1)
            div_term = th.exp(th.arange(0, self.args.d_model, 2) * (-math.log(10000.0) / self.args.d_model))
            pe = th.zeros(self.max_pos_emb, self.args.d_model)
            pe[:, 0::2] = th.sin(position * div_term)
            pe[:, 1::2] = th.cos(position * div_term)
            self.register_buffer('position_embeddings', pe)
        elif self.args.emb_type == 'learned':
            self.position_embeddings = nn.Embedding(self.max_pos_emb, self.args.d_model)
            position_ids = th.arange(start=0, end=self.max_pos_emb, step=1)
            self.register_buffer('position_ids', position_ids)
        else:
            raise NotImplementedError(f'Embedding type {self.args.emb_type} has not been implemented')
        # register buffer (these are constant tokens and NOT token embeddings)

    def get_position_ids(self, seq_len, position_ids=None):
        if position_ids is None:
            if self.args.randomize_pos_embs and self.training:
                # Based on: https://aclanthology.org/2023.acl-short.161.pdf
                position_ids = np.random.choice(np.arange(self.max_pos_emb), size=seq_len, replace=False)
                position_ids.sort()
            else:
                position_ids = np.arange(seq_len)
        else:
            position_ids = position_ids

        if not isinstance(position_ids, th.Tensor):
            position_ids = th.tensor(position_ids, device=self.args.device, dtype=int)
        else:
            position_ids = position_ids.to(self.args.device)
        return position_ids

    def get_position_embeddings(self, seq_len, position_ids=None):
        if position_ids is None:
            position_ids = self.get_position_ids(seq_len)

        if self.args.emb_type == 'sincos':
            return self.position_embeddings[position_ids]
        elif self.args.emb_type == 'learned':
            return self.position_embeddings(position_ids)
        else:
            raise NotImplementedError(f'Embedding type {self.args.emb_type} has not been implemented')

class TextProcessor(Processor):
    """
    Processes string text into input embeddings. Uses a pretrained tokenizer from huggingface.
    Attention mask is created by tokenizer.
    Can be used for generation as well
    """
    def __init__(self, tokenizer, args: SimpleNamespace):
        super().__init__(args)
        self.word_embeddings = nn.Embedding(len(tokenizer), args.d_model, padding_idx=tokenizer.pad_token_id)
        self.setup_position_embeddings(tokenizer.model_max_length)
        self.to(self.args.device)

    def forward(self, token_ids: th.Tensor, att_mask: None, position_ids=None) -> t.Tuple[th.Tensor, th.Tensor]:
        input_embeds = self.word_embeddings(token_ids)
        batch_size, seq_len, _ = input_embeds.shape
        position_embeddings = self.get_position_embeddings(seq_len, position_ids=position_ids).expand(batch_size, seq_len, -1)

        # Scale input embeddings by sqrt of d_model. Unclear why, but seems to be standard practice
        # https://datascience.stackexchange.com/questions/87906/transformer-model-why-are-word-embeddings-scaled-before-adding-positional-encod/87909#87909
        embeddings = (input_embeds * math.sqrt(self.args.d_model)) + position_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings, att_mask

    def get_embedding_weights(self) -> th.Tensor:
        return self.word_embeddings.weight

    def decode(self, token_ids: th.Tensor) -> t.Union[th.Tensor, str]:
        """
        If pretokenized, return token_ids, otherwise decode using tokenizer
        """
        if self.pretokenized:
            raise ValueError('Tokens were pretokenized using a tokenizer defined elsewhere')
        return self.tokenizer.batch_decode(token_ids)



MODALITY_PROCESSORS = {
    'text': TextProcessor,
}
