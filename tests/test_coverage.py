import numpy as np
import torch
from helpers import make_agent, make_cfg

from common.coverage import Coverage, cartpole_state, measure_sigma0_keep_rng
from envs import make_env


def cartpole_cfg(**overrides):
	return make_cfg(**{**dict(task='cartpole-swingup-sparse', obs_shape={'state': [5]}, action_dim=1,
		ens_size=3, seed=1, steps=200, coverage_bins=4), **overrides})


def obs_at(x, theta):
	return torch.tensor([x, np.cos(theta), np.sin(theta), 0.5, -0.5], dtype=torch.float32)


def filled(cfg):
	cov = Coverage(cfg, num_replay=40, probes_per_bin=3)
	for _ in range(100):
		cov.add(obs_at(-1.7, -3.0), torch.zeros(1)) # one heavily visited bin
	for _ in range(3):
		cov.add(obs_at(1.7, 3.0), torch.ones(1)) # one rarely visited bin
	return cov


def test_counts_and_bins():
	cov = filled(cartpole_cfg())
	assert cov.counts[0] == 100 and cov.counts[15] == 3 and cov.counts.sum() == 103


def test_probe_covers_every_bin_and_lands_in_it():
	cov = filled(cartpole_cfg())
	obs, action, bins = cov.probe_states()
	assert obs.shape == (16*3, 5) and action.shape == (16*3, 1)
	np.testing.assert_array_equal(cov.bin_index(obs), bins)


def test_replay_sample_is_balanced():
	cov = filled(cartpole_cfg())
	visits = cov.counts[cov.bin[cov.replay_sample()]]
	assert (visits == 100).sum() == 20 and (visits == 3).sum() == 3


def test_metrics_and_training_rng_untouched():
	cfg = cartpole_cfg()
	agent, cov = make_agent(cfg), filled(cfg)
	before = torch.get_rng_state()
	m = cov.metrics(agent)
	assert torch.equal(before, torch.get_rng_state())
	assert m['coverage'] == 2/16 and m['num_bins/0'] == 14
	for key in ('replay_sigma/1-9', 'replay_sigma/100-999', 'probe_sigma/0', 'probe_sigma/1-9'):
		assert m[key] > 0


def test_ens1_logs_coverage_only():
	cfg = cartpole_cfg(ens_size=1)
	m = filled(cfg).metrics(None)
	assert m['coverage'] == 2/16 and not any('sigma' in k for k in m)


def test_sigma0_measurement_restores_rng():
	cfg = cartpole_cfg()
	agent = make_agent(cfg)

	class Buffer:
		def sample(self):
			obs = torch.randn(cfg.horizon+1, 8, 5)
			return obs, torch.rand(cfg.horizon, 8, 1), None, None, None

	before = torch.get_rng_state()
	assert measure_sigma0_keep_rng(agent, Buffer()) > 0
	assert torch.equal(before, torch.get_rng_state()) and torch.isfinite(agent.sigma0)


def test_simulator_state_equals_state_observation():
	env = make_env(cartpole_cfg(seed_actions=False))
	obs = env.reset()
	for _ in range(20):
		assert torch.equal(cartpole_state(env), obs)
		obs, *_ = env.step(env.rand_act())


def test_rgb_logs_visits_only():
	m = filled(cartpole_cfg(obs='rgb')).metrics(None)
	assert m['coverage'] == 2/16 and m['num_bins/1-9'] == 1 and not any('sigma' in k for k in m)
