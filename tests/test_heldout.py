import torch

from common.heldout import heldout_metrics
from helpers import ACT, OBS, make_agent, make_cfg


def episode(T=50):
	action = torch.rand(T+1, ACT)
	action[0] = float('nan') # as in OnlineTrainer.to_td
	return {'obs': torch.randn(T+1, OBS), 'action': action}


def test_error_uses_the_action_that_led_to_the_next_observation():
	agent, ep = make_agent(make_cfg(ens_size=3)), episode()
	m, out = agent.model, heldout_metrics(agent, ep)
	errors, sigmas = [], []
	for t in range(50):
		z, z_next = m.encode(ep['obs'][t:t+1], None), m.encode(ep['obs'][t+1:t+2], None)
		errors.append((m.next(z, ep['action'][t+1:t+2], None) - z_next).pow(2).mean().sqrt())
		sigmas.append(m.sigma(z, ep['action'][t+1:t+2], None).mean())
	torch.testing.assert_close(out['heldout_error'], torch.stack(errors).mean())
	torch.testing.assert_close(out['heldout_sigma'], torch.stack(sigmas).mean())


def test_correlation_is_one_when_sigma_orders_the_errors():
	agent, ep = make_agent(make_cfg(ens_size=2)), episode()
	m, T = agent.model, 50
	size = torch.rand(T, 1)
	target = m.encode(ep['obs'], None)[1:]
	split = torch.tensor([1., -1.]).view(2, 1, 1)
	m.next_all = lambda z, a, task: target + size + split * size**3 # error = size, sigma = size^3
	assert heldout_metrics(agent, ep)['heldout_corr'] > 0.999
	m.next_all = lambda z, a, task: target + size + split * (1 - size)
	assert heldout_metrics(agent, ep)['heldout_corr'] < -0.999


def test_pixels_leave_the_rng_untouched():
	agent = make_agent(make_cfg(ens_size=3, obs='rgb', obs_shape={'rgb': [9, 64, 64]}, num_channels=4, latent_dim=64))
	ep = {**episode(5), 'obs': torch.randint(0, 256, (6, 9, 64, 64), dtype=torch.uint8)}
	before = torch.get_rng_state()
	assert heldout_metrics(agent, ep)['heldout_error'] > 0
	assert torch.equal(before, torch.get_rng_state())


def test_single_head_logs_error_only():
	assert heldout_metrics(make_agent(make_cfg(ens_size=1)), episode()).keys() == {'heldout_error'}
