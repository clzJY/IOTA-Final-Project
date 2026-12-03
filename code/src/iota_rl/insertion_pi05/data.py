"""ALOHA-sim14 -> native pi0.5 input, fixed language and train-only stats."""
import numpy as np
from iota_rl.visual_state.data import Episodes, PROMPT

MODEL_CAMERAS = ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')


def encode_state(state):
    from openpi.policies.aloha_policy import _joint_flip_mask, _gripper_to_angular
    result = np.asarray(state).copy()*_joint_flip_mask()
    result[..., [6, 13]] = _gripper_to_angular(result[..., [6, 13]])
    return result.astype(np.float32)


def encode_actions(actions):
    from openpi.policies.aloha_policy import _joint_flip_mask, _gripper_from_angular_inv
    result = np.asarray(actions).copy()*_joint_flip_mask()
    result[..., [6, 13]] = _gripper_from_angular_inv(result[..., [6, 13]])
    return result.astype(np.float32)


class InsertionDataset:
    def __init__(self, root, split='train', normalization=None, preload=True):
        self.data = Episodes(root, split, ['top', 'left_wrist', 'right_wrist'],
                             preload=preload, require_success=True)
        states = encode_state(self.data.robot); actions = encode_actions(self.data.actions)
        self.statistics = normalization or {
            'state':np.quantile(states.reshape(-1, 14), [.01, .99], axis=0).astype(np.float32).tolist(),
            'action':np.quantile(actions.reshape(-1, 14), [.01, .99], axis=0).astype(np.float32).tolist()}
        self.encoded_states = states; self.encoded_actions = actions

    def normalize(self, value, kind):
        lo, hi = np.asarray(self.statistics[kind], np.float32)
        value = (np.asarray(value)-lo)/(hi-lo+1e-6)*2-1
        return np.pad(value, [(0, 0)]*(value.ndim-1)+[(0, 18)]).astype(np.float32)

    def decode(self, predicted):
        from openpi.policies.aloha_policy import AlohaOutputs
        lo, hi = np.asarray(self.statistics['action'], np.float32)
        encoded = (np.asarray(predicted)[..., :14]+1)/2*(hi-lo+1e-6)+lo
        return AlohaOutputs(adapt_to_pi=True)({'actions':encoded})['actions']

    def sensor_observation(self, robot, images, tokenizer):
        from openpi.models.model import Observation
        state = self.normalize(encode_state(robot), 'state')
        token, mask = tokenizer.tokenize(PROMPT, state)
        if int(mask.sum()) >= 200: raise ValueError('fixed prompt/proprio token truncation')
        return Observation.from_dict(dict(image={k:np.asarray(images[c])[None] for k,c in
            zip(MODEL_CAMERAS, ['top', 'left_wrist', 'right_wrist'])},
            image_mask={k:np.ones(1, bool) for k in MODEL_CAMERAS}, state=state[None],
            tokenized_prompt=token[None], tokenized_prompt_mask=mask[None]))

    def batch(self, tokenizer, seed, step, size, devices, accumulation, microbatch):
        import jax
        from openpi.models.model import Observation
        episodes, starts = self.data.sample(seed, step, size)
        state = self.normalize(self.encoded_states[episodes, starts], 'state')
        action = np.stack([self.encoded_actions[e, np.minimum(np.arange(t, t+50), 399)]
                           for e,t in zip(episodes, starts)])
        action = self.normalize(action, 'action')
        rgb = np.stack([self.data.rgb(e, t) for e,t in zip(episodes, starts)])
        tokens, masks = zip(*(tokenizer.tokenize(PROMPT, s) for s in state))
        if max(np.asarray(masks).sum(-1)) >= 200: raise ValueError('token truncation')
        obs = Observation.from_dict(dict(image={k:rgb[:, i] for i,k in enumerate(MODEL_CAMERAS)},
            image_mask={k:np.ones(size, bool) for k in MODEL_CAMERAS}, state=state,
            tokenized_prompt=np.array(tokens, np.int32), tokenized_prompt_mask=np.array(masks, bool)))
        shape = (devices, accumulation, microbatch)
        if np.prod(shape) != size: raise ValueError('global batch')
        return jax.tree.map(lambda x:x.reshape((*shape, *x.shape[1:])), obs), action.reshape((*shape, 50, 32))
