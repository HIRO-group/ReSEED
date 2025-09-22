import numpy as np
import torch as th
import torch.nn as nn
import typing as t
from pathlib import Path
from torch.distributions import Normal, kl_divergence

class StateAutoEncoder(nn.Module):
    def __init__(self, arity_groups, args):
        super(StateAutoEncoder, self).__init__()
        self.base_dir = args.base_dir
        self.args = args
        self.variational = self.args.variational 
        
        input_size = sum([group_size for (group_size, _) in arity_groups])
        self.channel_dims = [group_size * arity for (group_size, arity) in arity_groups]

        inner_dim = self.args.d_proj
        output_size = sum(self.channel_dims)
            
        # Store the latent dimension
        self.latent_dim = inner_dim
        # For variational autoencoder: separate base and distribution heads
        self.encoding_mlp = nn.Sequential(
            nn.Linear(input_size, self.args.d_model),
            nn.LayerNorm(self.args.d_model, eps=args.layer_norm_eps),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(self.args.d_model, self.args.d_model),
            nn.LayerNorm(self.args.d_model, eps=args.layer_norm_eps),
            nn.ReLU(),
            nn.Dropout(p=0.1),
        )

        if self.variational:
            # Separate heads for mean and log variance
            self.mu_head = nn.Sequential(
                nn.Linear(self.args.d_model, inner_dim),
                nn.LayerNorm(inner_dim, eps=args.layer_norm_eps),
            )
            
            self.logvar_head = nn.Sequential(
                nn.Linear(self.args.d_model, inner_dim),
                nn.LayerNorm(inner_dim, eps=args.layer_norm_eps),
            )
        else:
            # For standard autoencoder: direct encoding to latent space
            self.encoding_layer = nn.Sequential(
                nn.Linear(self.args.d_model, inner_dim),
                nn.LayerNorm(inner_dim, eps=args.layer_norm_eps),
                nn.ReLU(),
            )

        self.decoding_mlp = nn.Sequential(
            nn.Linear(inner_dim, self.args.d_model),
            nn.LayerNorm(self.args.d_model, eps=args.layer_norm_eps),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(self.args.d_model, self.args.d_model),
            nn.LayerNorm(self.args.d_model, eps=args.layer_norm_eps),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(self.args.d_model, output_size)
        )
        
    def encode(self, state):
        batch_size = state.shape[0]
        state = state.reshape(batch_size, -1).float()

        base_encoding = self.encoding_mlp(state)
        if self.variational:
            # Variational encoding path
            mu, logvar = self.mu_head(base_encoding), self.logvar_head(base_encoding)
            latent_dist = Normal(mu, th.exp(0.5 * logvar))
            return latent_dist
        else:
            # Standard encoding path
            latent_state = self.encoding_layer(base_encoding).unsqueeze(1)
            return latent_state

    def decode(self, latent_state):
        decoded_state = self.decoding_mlp(latent_state)
        logits = th.split(decoded_state, self.channel_dims, dim=-1)
        return logits

    def forward(self, trajectory: t.Tuple, attention_masks: t.Tuple, decode: bool = False) -> t.Dict[str, t.Any]:
        """
        :param trajectory: tuple where first item are trajectory states and second element are actions
        :param attention_mask: tuple where first item are the state's attention mask and second element are the action's
        :param decode: whether to decode the latent state
        :return: Dictionary with latent state, reconstruction (if decode=True), and KL divergence (if variational)
        """
        states, actions = trajectory
        state_att_mask, action_att_mask = attention_masks
        states = states[state_att_mask.squeeze() == 1]
        return_embs = {}
        
        if self.variational:
            # Variational path
            latent_dist = self.encode(states)
            
            kl_div = kl_divergence(latent_dist, Normal(th.zeros_like(latent_dist.mean), th.ones_like(latent_dist.stddev)))

            return_embs['latent_state_dist'] = latent_dist
            return_embs['latent_state_embs'] = latent_dist.rsample() if self.training else latent_dist.mean
            return_embs['kl_div'] = kl_div.mean()
        else:
            # Standard path
            latent_state = self.encode(states)
            return_embs['latent_state_embs'] = latent_state
            
        if decode:
            return_embs['state_reconst'] = self.decode(return_embs['latent_state_embs'])
            
        return return_embs
    
    def orthogonality_loss(self, z):
        """Encourage different dimensions of the latent space to be uncorrelated."""
        batch_size = z.shape[0]
        z = z - z.mean(dim=0)  # Center the latent representations
        cov_matrix = (z.T @ z) / batch_size  # Compute covariance
        identity = th.eye(cov_matrix.shape[0], device=z.device)
        loss = th.norm(cov_matrix - identity, p='fro')  # Frobenius norm
        return loss
    
    def save(self, name, tag):
        Path(self.base_dir / 'models').mkdir(parents=True, exist_ok=True)
        print(f'Saving model to: {self.base_dir} / models / {name}_{tag}_ae')
        th.save(self.state_dict(), self.base_dir / 'models' / f'{name}_{tag}_ae')

    def load(self, name, tag):
        tag = tag.strip('hf_')
        print(f'Loading model from: {self.base_dir} / models / {name}_{tag}_ae')
        self.load_state_dict(th.load(self.base_dir / 'models' / f'{name}_{tag}_ae', map_location=self.args.device), strict=False)

