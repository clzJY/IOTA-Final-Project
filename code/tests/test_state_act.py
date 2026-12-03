"""Duration returns, padding isolation and frozen-generator optimizer contracts."""
import unittest
import numpy as np
try:
    import torch
except ImportError:
    raise unittest.SkipTest('state ACT acceptance requires the isolated PyTorch runtime')
from iota_rl.state_act.model import StateACT
from iota_rl.state_act.ppo import LengthHead, advantages, two_hot, update


class StateACTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_duration_gae_matches_sparse_control_return(self):
        gamma = .9947
        ep = dict(transitions=[dict(k=3, h=3, reward=0., done=False, value=.2),
                               dict(k=2, h=8, reward=gamma, done=True, value=.3)])
        rows = advantages([ep], gamma, 1.)
        self.assertAlmostEqual(rows[0]['target'], gamma)
        self.assertAlmostEqual(rows[1]['target'], gamma**4)
        self.assertAlmostEqual(rows[1]['mc_return'], gamma**4)

    def test_short_terminal_zero_bootstrap(self):
        ep = dict(transitions=[dict(k=1, h=32, reward=1., done=True, value=.4)])
        result = advantages([ep], .9947, .99)[0]
        self.assertAlmostEqual(result['advantage'], .6)

    def test_two_hot_endpoints_mass_and_mean(self):
        x = torch.tensor([-1., 0., .1234, .5, 1., 2.])
        y = two_hot(x)
        self.assertTrue(torch.allclose(y.sum(-1), torch.ones_like(x)))
        self.assertTrue(torch.allclose(y @ torch.linspace(0, 1, 201), x.clamp(0, 1)))

    def test_future_padding_cannot_change_posterior(self):
        torch.manual_seed(2)
        model = StateACT(hidden=64, encoder_layers=1, decoder_layers=1).eval()
        state = torch.randn(2, 74); action = torch.randn(2, 32, 14)
        valid = torch.arange(32)[None, :].expand(2, -1) < 5
        changed = action.clone(); changed[:, 5:] = 1e5
        with torch.no_grad():
            a, _ = model(state, action, valid, sample_latent=False)
            b, _ = model(state, changed, valid, sample_latent=False)
            p = model.predict(state); q = model.predict(state)
        self.assertTrue(torch.allclose(a, b, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.equal(p, q))

    def test_uniform_head_and_frozen_generator_during_ppo(self):
        torch.manual_seed(7)
        base = StateACT(hidden=64, encoder_layers=1, decoder_layers=1).eval()
        head = LengthHead(base)
        states = torch.randn(10, 74)
        with torch.no_grad(): chunk = base.predict(states)
        logits, _ = head(states, base.normalize_action(chunk))
        self.assertTrue(torch.equal(logits, torch.zeros_like(logits)))
        episodes = []
        for i in range(10):
            episodes.append(dict(success=bool(i%2), transitions=[dict(state=states[i].numpy(),
                chunk=chunk[i].numpy(), h=i+1, k=i+1, reward=float(i%2)*.9947**i,
                done=True, value=.5, log_prob=-np.log(32))]))
        before = {k:v.clone() for k,v in base.state_dict().items()}
        ao = torch.optim.Adam(head.actor.parameters(), lr=1e-4)
        co = torch.optim.Adam(head.critic.parameters(), lr=1e-3)
        metrics = update(head, base, ao, co, episodes, torch.Generator().manual_seed(12), epochs=2)
        self.assertEqual(metrics['actor_updates'], 2)
        self.assertTrue(all(torch.equal(v, before[k]) for k,v in base.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in base.parameters()))


if __name__ == '__main__': unittest.main()
