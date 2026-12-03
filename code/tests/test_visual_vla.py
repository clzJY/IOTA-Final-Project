import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from iota_rl.insertion_pi05.estimated import sensor_worker,EstimatedNativePool
from iota_rl.insertion_pi05.horizon import visual_conditions,cached_statistics
from iota_rl.visual_state.data import ROBOT_INDEX,OBJECT_INDEX,sha256

class FakeEstimator(torch.nn.Module):
    def __init__(self):super().__init__();self.anchor=torch.nn.Parameter(torch.zeros(1));self.calls=[]
    def predict(self,x):
        self.calls.append(len(x));out=torch.zeros((len(x),26),device=x.device);out[:,3]=1;out[:,10]=1
        out[:,0]=x[:,-1,0,0,0,0].float()/255.;return out

def packet(step=0):
    return dict(robot48=np.arange(48,dtype=np.float32),pose_images=np.full((2,2,4,4,3),step,np.uint8),
                frame_steps=np.array([max(0,step-1),step]),controls=step)

class VisualVLATests(unittest.TestCase):
    def test_sensor_history_tracks_control_steps_not_chunk_length(self):
        class Env:
            def __init__(self,*_):self.env=self;self.physics=self;self.steps=0;self.success=False;self.ts=type('TS',(),{'observation':{'qpos':np.arange(14)}})()
            @property
            def state(self):return np.arange(74,dtype=np.float32)+self.steps
            def render(self,**kw):return np.full((224,224,3),self.steps,np.uint8)
            def step(self,a):self.steps+=1;return self.state,0.,False,0
            def close(self):pass
        class Pipe:
            def __init__(self):self.commands=iter([('reset',1),('chunk',np.zeros((50,14)),50,.9947),('chunk',np.zeros((50,14)),1,.9947),('close',)]);self.sent=[]
            def recv(self):return next(self.commands)
            def send(self,x):self.sent.append(x)
            def close(self):pass
        pipe=Pipe()
        with patch('iota_rl.insertion_pi05.estimated.Insertion',Env):sensor_worker(pipe,'unused')
        self.assertEqual(len(pipe.sent),3)
        for p,expected in zip(pipe.sent,[[0,0],[49,50],[50,51]]):
            self.assertEqual(p['frame_steps'].tolist(),expected)
            self.assertFalse({'oracle_state','env_state','pose','object_state'}&set(p))
            np.testing.assert_array_equal(p['robot48'],np.arange(74)[ROBOT_INDEX]+p['controls'])
            np.testing.assert_array_equal(p['images']['top'],p['pose_images'][-1,0])

    def test_batched_estimates_match_serial_and_cache_boundary(self):
        def pool(batch):
            p=object.__new__(EstimatedNativePool);p.estimator=FakeEstimator();p.perception_seconds=0.;p.batch_estimation=batch;return p
        batch=pool(True);serial=pool(False);a=[packet(i)for i in [0,2,3]];b=copy.deepcopy(a)
        batch.prepare_observations(a);serial.prepare_observations(b)
        self.assertEqual(batch.estimator.calls,[3]);self.assertEqual(serial.estimator.calls,[1,1,1])
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x['estimated_state'],y['estimated_state'])
            np.testing.assert_array_equal(x['estimated_state'][ROBOT_INDEX],np.arange(48))
            self.assertNotIn('pose_images',x)
        batch.prepare_observations(a);self.assertEqual(batch.estimator.calls,[3])

    def test_truth_and_noncausal_frames_rejected(self):
        p=object.__new__(EstimatedNativePool);p.estimator=FakeEstimator();p.perception_seconds=0.;p.batch_estimation=True
        for x in [{**packet(),'oracle_state':np.zeros(74)},{**packet(4),'frame_steps':np.array([0,4])},{**packet(4),'frame_steps':np.array([3,5])}]:
            with self.assertRaises(ValueError):p.prepare_observations([x])
        self.assertEqual(p.estimator.calls,[])

    def test_training_conditions_match_oracle_seed11_and_others_disjoint(self):
        self.assertEqual(visual_conditions(0,11)[0],3300000)
        self.assertEqual(visual_conditions(199,11)[-1],3312799)
        self.assertEqual(visual_conditions(200,11)[0],4100000)
        self.assertEqual(visual_conditions(1999,11)[-1],4215199)
        a={x for i in range(2000)for x in visual_conditions(i,23)};b={x for i in range(2000)for x in visual_conditions(i,37)}
        self.assertEqual(len(a),128000);self.assertFalse(a&b)
        with self.assertRaises(ValueError):visual_conditions(2000,11)

    def test_cached_normalizers_require_training_and_manifest_binding(self):
        with tempfile.TemporaryDirectory()as tmp:
            path=Path(tmp)/'statistics.npz';np.savez(path,state_mean=np.zeros(74),state_scale=np.ones(74),action_mean=np.zeros(14),action_scale=np.ones(14))
            meta=dict(dataset_sha256='dataset',statistics_sha256=sha256(path),training_only=True);path.with_suffix('.json').write_text(json.dumps(meta))
            self.assertEqual(cached_statistics(path,'dataset')['state'][0].shape,(74,))
            with self.assertRaises(ValueError):cached_statistics(path,'wrong')
            meta['training_only']=False;path.with_suffix('.json').write_text(json.dumps(meta))
            with self.assertRaises(ValueError):cached_statistics(path,'dataset')

if __name__=='__main__':unittest.main()
