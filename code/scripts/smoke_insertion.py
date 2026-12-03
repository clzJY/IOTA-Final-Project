"""Weight-free CPU smoke: real MuJoCo physics + ACT + categorical horizon head."""
from pathlib import Path
import numpy as np
import torch
from iota_rl.state_act.environment import Insertion
from iota_rl.state_act.model import StateACT
from iota_rl.state_act.ppo import LengthHead

torch.set_num_threads(2)
torch.manual_seed(11)
model=StateACT(hidden=64,encoder_layers=1,decoder_layers=1).eval()
head=LengthHead(model).eval()
env=Insertion(Path(__file__).resolve().parents[1]/'vendor/act_state_env',500000)
try:
    state=torch.from_numpy(env.state.copy())[None]
    with torch.no_grad():
        chunk=model.predict(state)
    assert chunk.shape==(1,32,14) and torch.isfinite(chunk).all()
    # Exercise the same policy head contract as the real collector.
    with torch.no_grad():
        logits,value=head(state,model.normalize_action(chunk))
        assert torch.allclose(logits.softmax(-1),torch.full_like(logits,1/32))
        h=int(torch.multinomial(logits.softmax(-1),1,generator=torch.Generator().manual_seed(123)).item()+1)
    assert 1<=h<=32 and torch.isfinite(value).all()
    for action in chunk[0,:8].numpy():
        state,reward,done,stage=env.step(action)
        assert state.shape==(74,) and np.isfinite(state).all()
        if done:break
    print('PASS: real MuJoCo reset/controls, finite state74, ACT chunk32x14 and uniform-initialized horizon head on CPU; no checkpoint/task-success claim.')
finally:
    env.close()
