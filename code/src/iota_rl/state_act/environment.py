"""Use official ACT physics, actions and success test without camera rendering."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
import numpy as np

TASK = 'sim_insertion_scripted'
CONTROL_BUDGET = 400
STATE_DIM = 74  # current qpos30, qvel28, actuator command16


def load_vendor(path):
    path = str(Path(path).resolve())
    if 'sim_env' in sys.modules:
        assert str(Path(sys.modules['sim_env'].__file__).parent.resolve()) == path
    sys.path.insert(0, path)
    sim = importlib.import_module('sim_env')
    ee = importlib.import_module('ee_sim_env')
    # Only replace observation construction. Physics, reset, controls and reward
    # are unchanged. These globals are isolated in each simulator process.
    def observation(task, physics):
        obs = dict(qpos=task.get_qpos(physics), qvel=task.get_qvel(physics),
                   env_state=task.get_env_state(physics), images={})
        if isinstance(task, ee.BimanualViperXEETask):
            obs.update(mocap_pose_left=np.r_[physics.data.mocap_pos[0], physics.data.mocap_quat[0]].copy(),
                       mocap_pose_right=np.r_[physics.data.mocap_pos[1], physics.data.mocap_quat[1]].copy(),
                       gripper_ctrl=physics.data.ctrl.copy())
        return obs
    sim.BimanualViperXTask.get_observation = observation
    ee.BimanualViperXEETask.get_observation = observation
    return sim, ee


def current_state(env):
    p = env.physics
    state = np.r_[p.data.qpos.copy(), p.data.qvel.copy(), p.data.ctrl.copy()].astype(np.float32)
    if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
        raise RuntimeError(f'invalid current state {state.shape}')
    return state


class Insertion:
    def __init__(self, vendor, seed, pose=None):
        sim, _ = load_vendor(vendor)
        np.random.seed(int(seed))
        if pose is None:
            from utils import sample_insertion_pose
            pose = np.concatenate(sample_insertion_pose())
        sim.BOX_POSE[0] = np.array(pose).copy()
        self.env = sim.make_sim_env(TASK)
        self.ts = self.env.reset()
        self.pose = self.ts.observation['env_state'].copy()
        self.steps = 0
        self.success = False

    @property
    def state(self):
        return current_state(self.env)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (14,) or not np.isfinite(action).all():
            raise RuntimeError('nonfinite or malformed robot action')
        if self.success or self.steps >= CONTROL_BUDGET:
            raise RuntimeError('step after finite-task terminal')
        self.ts = self.env.step(action)
        self.steps += 1
        self.success = bool(self.ts.reward == 4)
        terminal = self.success or self.steps >= CONTROL_BUDGET
        # Budget is part of the finite task, not an infrastructure failure.
        return self.state, float(self.success), terminal, int(self.ts.reward)

    def close(self):
        self.env.close()


def scripted_demonstration(vendor, seed):
    sim, ee = load_vendor(vendor)
    from scripted_policy import InsertionPolicy
    from constants import PUPPET_GRIPPER_POSITION_NORMALIZE_FN as normalize_gripper
    np.random.seed(int(seed))
    env = ee.make_ee_sim_env(TASK)
    ts = env.reset()
    pose = ts.observation['env_state'].copy()
    policy = InsertionPolicy(inject_noise=False)
    trajectory = []
    for _ in range(CONTROL_BUDGET):
        q = ts.observation['qpos'].copy()
        ctrl = ts.observation['gripper_ctrl']
        q[6], q[13] = normalize_gripper(ctrl[0]), normalize_gripper(ctrl[2])
        trajectory.append(q)
        ts = env.step(policy(ts))
    env.close()
    # Joint replay is essential: save states reached by the actual joint
    # control environment, not the different mocap/EE environment.
    sim.BOX_POSE[0] = pose.copy()
    env = sim.make_sim_env(TASK)
    env.reset()
    states, rewards = [], []
    for action in trajectory:
        states.append(current_state(env))
        ts = env.step(action)
        rewards.append(int(ts.reward))
    env.close()
    return dict(state=np.array(states), action=np.array(trajectory, np.float32),
                stage=np.array(rewards, np.int8), pose=pose.astype(np.float64), seed=np.int64(seed))
