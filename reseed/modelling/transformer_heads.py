import torch as th
import torch.nn as nn
import numpy as np

class ProjectionHead(nn.Module):
    def __init__(self, args, input_dim=None, output_dim=None):
        super(ProjectionHead, self).__init__()
        input_dim = input_dim if input_dim else args.d_model
        output_dim = output_dim if output_dim else args.d_proj
        self.head = nn.Sequential(
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, hidden_states):
        return self.head(hidden_states)

class TransformHead(nn.Module):
    def __init__(self, args, input_dim=None):
        super(TransformHead, self).__init__()
        input_dim = input_dim if input_dim else args.d_model
        self.head = nn.Sequential(
            nn.Linear(input_dim, args.d_model),
            nn.LayerNorm(args.d_model, eps=args.layer_norm_eps),
            nn.ReLU(),
        )

    def forward(self, hidden_states):
        return self.head(hidden_states)
    
class LatentStateHead(nn.Module):
    def __init__(self, args, input_dim=None, output_dim=None):
        super(LatentStateHead, self).__init__()
        input_dim = input_dim if input_dim else args.d_model
        output_dim = output_dim if output_dim else args.d_proj
        self.head = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim, eps=args.layer_norm_eps),
            nn.ReLU(),
        )

    def forward(self, hidden_states):
        return self.head(hidden_states)

class LinearReconstructionHead(nn.Module):
    def __init__(self, args, out_dim=None, act_fn=nn.Tanh, out_scale=1):
        super(LinearReconstructionHead, self).__init__()
        assert out_dim is not None
        self.transform_head = TransformHead(args)
        self.decoder = nn.Sequential(nn.Linear(args.d_model, out_dim),
                                     act_fn())
        self.out_scale = out_scale

    def forward(self, hidden_states):
        hidden_states = self.transform_head(hidden_states)
        hidden_states = self.decoder(hidden_states) * self.out_scale
        return hidden_states

class TokenReconstructionHead(nn.Module):
    def __init__(self, args, embedding_weights, input_dim=None, **kwargs):
        super(TokenReconstructionHead, self).__init__()
        input_dim = input_dim if input_dim else args.d_model
        self.transform_head = TransformHead(args, input_dim=input_dim)
        self.decoder = nn.Linear(embedding_weights.size(1),
                                 embedding_weights.size(0),
                                 bias=False)
        self.decoder.weight = embedding_weights
        self.bias = nn.Parameter(th.zeros(embedding_weights.size(0)))

    def forward(self, hidden_states):
        hidden_states = self.transform_head(hidden_states)
        hidden_states = self.decoder(hidden_states) + self.bias
        return hidden_states

class StateReconstructionHead(nn.Module):
    def __init__(self, args, arity_groups, input_dim=None):
        super(StateReconstructionHead, self).__init__()
        input_dim = input_dim if input_dim else args.d_model
        self.transform_head = TransformHead(args, input_dim=input_dim)
        self.channel_dims = [group_size * arity for (group_size, arity) in arity_groups]
        self.decoder = nn.Linear(input_dim, sum(self.channel_dims))

    def forward(self, hidden_states):
        hidden_states = self.transform_head(hidden_states)
        logits = self.decoder(hidden_states)
        logits = th.split(logits, self.channel_dims, dim=-1)
        return logits

class ClassificationHead(nn.Module):
    def __init__(self, args, num_classes, input_dim=None):
        super(ClassificationHead, self).__init__()
        input_dim = input_dim if input_dim else args.d_model
        self.head = nn.Sequential(
            TransformHead(args, input_dim=input_dim),
            nn.Linear(args.d_model, num_classes)
        )

    def forward(self, hidden_states):
        return self.head(hidden_states)
