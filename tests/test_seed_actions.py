import gymnasium as gym
import numpy as np
import torch
from omegaconf import OmegaConf

import envs
from envs.wrappers.timeout import Timeout


class FakeEnv(gym.Env):
	observation_space = gym.spaces.Box(-np.inf, np.inf, (5,), np.float32)

	def __init__(self):
		self.action_space = gym.spaces.Box(-1., 1., (1,), np.float64) # a new space per env, as in dmcontrol.py


def rand_acts(monkeypatch, **overrides):
	monkeypatch.setattr(envs, 'make_dm_control_env', lambda cfg: Timeout(FakeEnv(), max_episode_steps=500))
	for name in ('maniskill', 'metaworld', 'myosuite', 'mujoco'):
		monkeypatch.setattr(envs, f'make_{name}_env', envs.missing_dependencies)
	cfg = OmegaConf.create({**dict(task='fake', obs='state', multitask=False, seed=1, seed_actions=False), **overrides})
	env = envs.make_env(cfg)
	return torch.stack([env.rand_act() for _ in range(20)])


def test_seeded_actions_repeat_and_depend_on_seed(monkeypatch):
	a = rand_acts(monkeypatch, seed_actions=True)
	assert torch.equal(a, rand_acts(monkeypatch, seed_actions=True))
	assert not torch.equal(a, rand_acts(monkeypatch, seed_actions=True, seed=2))


def test_default_is_unseeded(monkeypatch):
	assert OmegaConf.load(envs.__path__[0] + '/../config.yaml').seed_actions is False
	assert not torch.equal(rand_acts(monkeypatch), rand_acts(monkeypatch))
