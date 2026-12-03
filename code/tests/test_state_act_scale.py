import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
try:
    import torch
except ImportError:
    raise unittest.SkipTest('requires isolated PyTorch runtime')
from iota_rl.state_act.scale import conditions, validate_parent, pack_rollouts, BASE_SHA, maximum_difference


class ScaleContractTests(unittest.TestCase):
    def test_reset_streams_do_not_overlap_training_development_or_each_other(self):
        sets=[set(value for i in range(200,2000)for value in conditions(seed,i))for seed in [11,23,37]]
        for i,s in enumerate(sets):
            self.assertEqual(len(s),115200)
            self.assertFalse(s & set(range(100000,800100)))
            for t in sets[i+1:]:self.assertFalse(s&t)
        with self.assertRaises(ValueError):conditions(11,199)
        with self.assertRaises(ValueError):conditions(11,2000)

    def parent(self):
        return dict(iteration=199,actor_optimizer={'state':{0:{'step':torch.tensor(1000)}}},
            lineage=dict(base_sha256=BASE_SHA,algorithm='categorical SMDP-PPO',gamma=.9947,
            lam=.99,clip=.05,epochs=5,actor_lr=1e-4,critic_lr=1e-3,minibatch=2048,
            state_dimension=74,horizon=32,sparse_binary_only=True,frozen_base=True,seed=11,
            episodes_per_iteration=64,iterations=200,no_final200=True,length_train_seed_range=[400000,499999]))

    def test_wrong_parent_recipe_is_rejected(self):
        cp=self.parent();validate_parent(cp,11)
        for key,value in [('gamma',.99),('seed',23),('frozen_base',False),('iterations',2000)]:
            changed=copy.deepcopy(cp);changed['lineage'][key]=value
            with self.assertRaises(ValueError):validate_parent(changed,11)
        cp['actor_optimizer']['state'][0]['step']=torch.tensor(0)
        with self.assertRaises(ValueError):validate_parent(cp,11)

    def test_lossless_trace_preserves_early_terminal_and_rng(self):
        state=np.arange(74,dtype=np.float32);chunk=np.ones((32,14),np.float32)
        row=dict(state=state,chunk=chunk,h=32,k=2,reward=.9947,done=True,log_prob=-3.,value=.2)
        episode=dict(seed=1000000,controls=2,success=True,max_stage=4,pose=[0.]*14,transitions=[row])
        rng=torch.Generator().manual_seed(7).get_state()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.npz';pack_rollouts(path,[episode],rng)
            with np.load(path,allow_pickle=False)as d:
                self.assertTrue(np.array_equal(d['state'][0],state))
                self.assertTrue(np.array_equal(d['chunk'][0],chunk))
                self.assertEqual(d['offsets'].tolist(),[0,1]);self.assertEqual(d['k'].tolist(),[2])
                self.assertTrue(np.array_equal(d['update_rng'],rng.numpy()))

    def test_optimizer_comparison_checks_moments_not_just_parameters(self):
        a={'state':{0:{'exp_avg':torch.tensor([1.,2.]),'step':torch.tensor(1000.)}}}
        b=copy.deepcopy(a);self.assertEqual(maximum_difference(a,b),0.)
        b['state'][0]['exp_avg'][1]=2.5;self.assertEqual(maximum_difference(a,b),.5)


if __name__=='__main__':unittest.main()
