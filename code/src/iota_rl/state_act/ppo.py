"""DEHP-style categorical PPO and state-only 201-atom value critic.

Actual executed duration discounts reward/TD/GAE. No call cost, action error,
imitation objective, Q-learning, or generator updates are used by this learner.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn


class LengthHead(nn.Module):
    def __init__(self, base):
        super().__init__()
        d = base.config['state_dim']; h = base.horizon; ad = base.config['action_dim']
        self.register_buffer('state_mean', base.state_mean.detach().clone())
        self.register_buffer('state_scale', base.state_scale.detach().clone())
        def mlp(size, output):
            return nn.Sequential(nn.Linear(size, 256), nn.LayerNorm(256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(),
                                 nn.Linear(256, output))
        self.actor = mlp(d+h*ad, h)
        self.critic = mlp(d, 201)
        self.register_buffer('atoms', torch.linspace(0, 1, 201))
        # Exact uniform initial categorical policy; features still receive
        # gradients as soon as the output weights move away from zero.
        nn.init.zeros_(self.actor[-1].weight); nn.init.zeros_(self.actor[-1].bias)

    def normalized(self, state):
        return (state-self.state_mean)/self.state_scale

    def value(self, state):
        return (self.critic(self.normalized(state)).softmax(-1)*self.atoms).sum(-1)

    def forward(self, state, normalized_chunk):
        state = self.normalized(state)
        logits = self.actor(torch.cat((state, normalized_chunk.flatten(1)), -1))
        values = (self.critic(state).softmax(-1)*self.atoms).sum(-1)
        return logits, values


def advantages(episodes, gamma, lam):
    rows = []
    for ep in episodes:
        transitions = ep['transitions']
        if not transitions or not transitions[-1]['done']: raise ValueError('incomplete task episode')
        advantage = 0.; next_value = 0.
        ret = 0.
        for row in reversed(transitions):
            assert 1 <= row['k'] <= row['h']
            continuation = 0. if row['done'] else 1.
            delta = row['reward']+gamma**row['k']*next_value*continuation-row['value']
            advantage = delta+(gamma*lam)**row['k']*advantage*continuation
            ret = row['reward']+gamma**row['k']*ret*continuation
            rows.append({**row, 'advantage':advantage, 'target':row['value']+advantage,
                         'mc_return':ret})
            next_value = row['value']
    return rows


def two_hot(target):
    scaled = target.clamp(0, 1)*200
    lo = scaled.floor().long().clamp(0, 200); hi = (lo+1).clamp_max(200)
    alpha = scaled-lo
    out = target.new_zeros(len(target), 201)
    out.scatter_add_(1, lo[:, None], (1-alpha)[:, None])
    out.scatter_add_(1, hi[:, None], alpha[:, None])
    return out


def update(head, base, actor_optimizer, critic_optimizer, episodes, generator,
           gamma=.9947, lam=.99, epochs=5, minibatch=2048, critic_only=False):
    rows = advantages(episodes, gamma, lam)
    device = next(head.parameters()).device
    def tensor(key): return torch.as_tensor(np.array([r[key] for r in rows]), dtype=torch.float32, device=device)
    state, chunk = tensor('state'), tensor('chunk')
    chunk = base.normalize_action(chunk)
    old = tensor('log_prob'); adv = tensor('advantage')
    target = tensor('target'); action = tensor('h').long()-1
    if critic_only: target = tensor('mc_return')
    if not all(torch.isfinite(x).all() for x in [state, chunk, old, adv, target]):
        raise RuntimeError('nonfinite PPO input')
    adv = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-8)
    stats = []; updates = 0
    for _ in range(epochs):
        order = torch.randperm(len(rows), generator=generator, device=device)
        for ids in order.split(minibatch):
            critic_optimizer.zero_grad(set_to_none=True)
            value_logits = head.critic(head.normalized(state[ids]))
            value_loss = -(two_hot(target[ids])*value_logits.log_softmax(-1)).sum(-1).mean()
            value_loss.backward()
            norm = nn.utils.clip_grad_norm_(head.critic.parameters(), 1.)
            if not torch.isfinite(norm): raise RuntimeError('nonfinite critic gradient')
            critic_optimizer.step()
            actor_loss = ratio = None
            if not critic_only:
                actor_optimizer.zero_grad(set_to_none=True)
                logits, _ = head(state[ids], chunk[ids])
                logp = logits.log_softmax(-1).gather(1, action[ids, None]).squeeze(-1)
                ratio = (logp-old[ids]).exp()
                actor_loss = -torch.minimum(ratio*adv[ids], ratio.clamp(.95, 1.05)*adv[ids]).mean()
                actor_loss.backward()
                norm = nn.utils.clip_grad_norm_(head.actor.parameters(), 1.)
                if not torch.isfinite(norm): raise RuntimeError('nonfinite actor gradient')
                actor_optimizer.step(); updates += 1
            stats.append((float(value_loss), float(actor_loss) if actor_loss is not None else 0.))
    with torch.no_grad():
        logits, value = head(state, chunk); probability = logits.softmax(-1)
        mean = probability.mean(0).clamp_min(1e-12)
        state_dependence = (probability*(probability.clamp_min(1e-12).log()-mean.log())).sum(-1).mean()
        mc = tensor('mc_return'); variance = mc.var(unbiased=False)
        ev = 1-(mc-value).var(unbiased=False)/variance if variance>1e-10 else value.new_tensor(float('nan'))
        hidden = head.normalized(state)
        expected_h = probability @ torch.arange(1, probability.shape[1]+1, device=device, dtype=state.dtype)
    return dict(boundaries=len(rows), actor_updates=updates,
        value_loss=float(np.mean([x[0] for x in stats])), actor_loss=float(np.mean([x[1] for x in stats])),
        value_std=float(value.std(unbiased=False)), explained_variance=float(ev),
        state_conditioned_KL=float(state_dependence),
        expected_h_std=float(expected_h.std(unbiased=False)),
        expected_h_min=float(expected_h.min()), expected_h_max=float(expected_h.max()),
        categorical_entropy=float(-(probability*probability.clamp_min(1e-12).log()).sum(-1).mean()),
        state_feature_RMS=float(hidden.square().mean().sqrt()),
        target_clipped_fraction=float(((target<0)|(target>1)).float().mean()),
        mean_requested_h=float(tensor('h').mean()), success=sum(e['success'] for e in episodes))
