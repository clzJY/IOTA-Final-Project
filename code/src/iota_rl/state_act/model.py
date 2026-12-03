"""Small state-conditioned ACT CVAE; no image encoder or action refiner.

ACT's training-time posterior sees the demonstrated future. Deployment uses
the zero prior latent and only current simulator state. Padding is masked in
both the posterior and reconstruction objective.
"""
from __future__ import annotations
import torch
from torch import nn


class StateACT(nn.Module):
    def __init__(self, state_dim=74, action_dim=14, horizon=32, hidden=256,
                 latent=32, encoder_layers=2, decoder_layers=4):
        super().__init__()
        self.config = dict(state_dim=state_dim, action_dim=action_dim, horizon=horizon,
                           hidden=hidden, latent=latent, encoder_layers=encoder_layers,
                           decoder_layers=decoder_layers)
        self.horizon, self.latent = horizon, latent
        self.state_proj = nn.Linear(state_dim, hidden)
        self.action_proj = nn.Linear(action_dim, hidden)
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        self.posterior_pos = nn.Parameter(torch.randn(1, horizon+2, hidden)*.02)
        enc = nn.TransformerEncoderLayer(hidden, 8, hidden*4, dropout=0., batch_first=True)
        self.posterior = nn.TransformerEncoder(enc, encoder_layers, norm=nn.LayerNorm(hidden),
                                              enable_nested_tensor=False)
        self.latent_stats = nn.Linear(hidden, 2*latent)
        self.latent_proj = nn.Linear(latent, hidden)
        self.memory_pos = nn.Parameter(torch.randn(1, 2, hidden)*.02)
        self.memory_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hidden, 8, hidden*4, dropout=0., batch_first=True),
            encoder_layers, norm=nn.LayerNorm(hidden), enable_nested_tensor=False)
        self.query = nn.Parameter(torch.randn(1, horizon, hidden)*.02)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(hidden, 8, hidden*4, dropout=0., batch_first=True),
            decoder_layers, norm=nn.LayerNorm(hidden))
        self.action_head = nn.Linear(hidden, action_dim)
        for name, dim in [('state_mean', state_dim), ('state_scale', state_dim),
                          ('action_mean', action_dim), ('action_scale', action_dim)]:
            self.register_buffer(name, torch.ones(dim) if 'scale' in name else torch.zeros(dim))

    def set_normalization(self, states, actions):
        with torch.no_grad():
            self.state_mean.copy_(states.mean(0))
            self.state_scale.copy_(states.std(0, unbiased=False).clamp_min(.01))
            self.action_mean.copy_(actions.mean(0))
            self.action_scale.copy_(actions.std(0, unbiased=False).clamp_min(.01))

    def normalize_state(self, state):
        return (state-self.state_mean)/self.state_scale

    def normalize_action(self, action):
        return (action-self.action_mean)/self.action_scale

    def forward(self, state, actions=None, valid=None, sample_latent=True):
        batch = len(state)
        token = self.state_proj(self.normalize_state(state))
        kl = token.new_zeros(())
        if actions is None:
            z = token.new_zeros(batch, self.latent)
        else:
            if valid is None:
                valid = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)
            action_token = self.action_proj(self.normalize_action(actions))
            src = torch.cat((self.cls.expand(batch, -1, -1), token[:, None], action_token), 1)
            padding = torch.cat((torch.zeros(batch, 2, dtype=torch.bool, device=state.device), ~valid), 1)
            posterior = self.posterior(src+self.posterior_pos, src_key_padding_mask=padding)[:, 0]
            mu, logvar = self.latent_stats(posterior).chunk(2, -1)
            # Guard numerical overflow without changing the deployment prior.
            logvar = logvar.clamp(-20, 10)
            kl = (-.5*(1+logvar-mu.square()-logvar.exp())).sum(-1).mean()
            z = mu+(logvar*.5).exp()*torch.randn_like(mu) if sample_latent else mu
        memory = torch.stack((token, self.latent_proj(z)), 1)+self.memory_pos
        memory = self.memory_encoder(memory)
        normalized = self.action_head(self.decoder(self.query.expand(batch, -1, -1), memory))
        return normalized, kl

    def loss(self, state, action, valid):
        predicted, kl = self(state, action, valid)
        error = (predicted-self.normalize_action(action)).abs().mean(-1)
        reconstruction = (error*valid).sum()/valid.sum().clamp_min(1)
        return reconstruction+10*kl, reconstruction.detach(), kl.detach()

    @torch.no_grad()
    def predict(self, state):
        normalized, _ = self(state)
        return normalized*self.action_scale+self.action_mean


def restore(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = StateACT(**checkpoint['config']).to(device)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    return model, checkpoint
