import math
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from helpers import B, make_agent, make_cfg

# pi_loss and pi_grad_norm of one TDMPC2.update_pi, recorded before entropy_mode was added (torch 2.7.1,
# tensordict 0.8.3, CPU). Q is zero-initialised, so both come from the entropy term alone.
STOCK = {
	1: dict(pi_loss=0.00013624551, pi_grad_norm=0.00201494),
	6: dict(pi_loss=0.00456380332, pi_grad_norm=0.03381644),
}


def random_latents(cfg, generator):
	"""Points on the SimNorm simplex, shaped like the latent rollout."""
	z = torch.randn(cfg.horizon + 1, B, cfg.latent_dim // cfg.simnorm_dim, cfg.simnorm_dim, generator=generator)
	return torch.softmax(z, -1).flatten(-2)


def first_release_log_pi(out, eps, low, dif):
	"""Policy log-probability of the first release (b67b21c): math.gaussian_logprob and math.squash."""
	mu, log_std = out.chunk(2, dim=-1)
	log_std = low + 0.5 * dif * (torch.tanh(log_std) + 1)
	residual = (-0.5 * eps.pow(2) - log_std).sum(-1, keepdim=True)
	log_pi = (residual - 0.5 * math.log(2 * math.pi)) * eps.size(-1)
	pi = torch.tanh(mu + eps * log_std.exp())
	return log_pi - torch.log(torch.relu(1 - pi.pow(2)) + 1e-6).sum(-1, keepdim=True)


@pytest.mark.parametrize('action_dim', [1, 6])
def test_squashed_gradient_matches_first_release(action_dim, monkeypatch):
	m = make_agent(make_cfg(action_dim=action_dim, entropy_mode='squashed')).model
	m._pi = nn.Identity() # the input of pi() is then the policy output itself
	g = torch.Generator().manual_seed(0)
	out = (2 * torch.randn(64, 2 * action_dim, generator=g, dtype=torch.float64)).requires_grad_()
	eps = torch.randn(64, action_dim, generator=g, dtype=torch.float64)
	monkeypatch.setattr(torch, 'randn_like', lambda x: eps)

	def grad(mode):
		m.cfg.entropy_mode = mode
		_, info = m.pi(out, None)
		return torch.autograd.grad(-info['scaled_entropy'].sum(), out)[0]

	ref = torch.autograd.grad(first_release_log_pi(out, eps, m.log_std_min, m.log_std_dif).sum(), out)[0]
	torch.testing.assert_close(grad('squashed'), ref)
	assert not torch.allclose(grad('upstream'), ref)


@pytest.mark.parametrize('action_dim', [1, 6])
def test_upstream_loss_unchanged(action_dim):
	cfg = make_cfg(action_dim=action_dim) # no entropy_mode: the default
	agent = make_agent(cfg)
	zs = random_latents(cfg, torch.Generator().manual_seed(1))
	torch.manual_seed(7)
	info = agent.update_pi(zs, None)
	for k, v in STOCK[action_dim].items():
		assert info[k].item() == pytest.approx(v, rel=1e-5), k


def test_config_default_is_upstream():
	path = Path(__file__).parent.parent / 'tdmpc2' / 'config.yaml'
	assert OmegaConf.load(path).entropy_mode == 'upstream'


@pytest.mark.parametrize('mode', ['upstream', 'squashed'])
def test_saturation_with_constant_q(mode):
	# Q is zero-initialised and never trained here, so only the entropy term moves the policy.
	# action_dim=1 as in cartpole. The first release scales only the Gaussian term by action_dim, so in
	# larger action spaces squashed saturates too (pi_sat about 0.5 at 4, 0.7 at 6): no such bound there.
	cfg = make_cfg(action_dim=1, entropy_mode=mode)
	agent = make_agent(cfg)
	g = torch.Generator().manual_seed(2)
	torch.manual_seed(3)
	sat = [agent.update_pi(random_latents(cfg, g), None)['pi_sat'].item() for _ in range(500)]
	sat = sum(sat[-50:]) / 50
	assert sat > 0.5 if mode == 'upstream' else sat < 0.2, sat
