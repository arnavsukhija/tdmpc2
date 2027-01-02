import pytest
import torch

from common.latent import latent_metrics
from helpers import make_agent, make_batch, make_cfg


class FakeBuffer:
	def __init__(self, cfg):
		self.cfg = cfg

	def sample(self):
		torch.rand(5) # the real buffer draws from the global generator
		return *make_batch(self.cfg), None


def agent_with_latents(z, **overrides):
	"""An agent that encodes the batch to the given z [H+1, B, D]."""
	agent = make_agent(make_cfg(**{**dict(ens_size=2), **overrides}))
	agent.model.encode = lambda obs, task: z
	return agent, FakeBuffer(agent.cfg)


def test_collapsed_latent():
	agent, buffer = agent_with_latents(torch.full((4, 16, 32), 0.125))
	m = latent_metrics(agent, buffer)
	assert m['std'] == 0 and m['eff_dim'] == 0
	assert all(torch.isfinite(torch.tensor(v)) for v in m.values())


@pytest.mark.parametrize('k', [1, 4])
@pytest.mark.parametrize('scale', [1., 1e-4])
def test_eff_dim_counts_directions_and_ignores_scale(k, scale):
	# 48 = H*B samples; k orthogonal zero-mean columns of equal variance
	basis = torch.linalg.qr(torch.cat([torch.ones(48, 1), torch.randn(48, k)], 1).double())[0][:, 1:]
	z = torch.zeros(4, 16, 32)
	z[:3] = (scale * basis @ torch.linalg.qr(torch.randn(32, k).double())[0].T).float().view(3, 16, 32)
	m = latent_metrics(*agent_with_latents(z))
	assert m['eff_dim'] == pytest.approx(k, rel=1e-3)
	assert m['std'] == pytest.approx(z[:3].flatten(0, 1).std(0, unbiased=False).mean().item(), rel=1e-3)


def test_error_and_sigma_are_relative_to_std():
	z = torch.randn(4, 16, 32)
	agent, buffer = agent_with_latents(z)
	split = torch.tensor([1., -1.]).view(2, 1, 1, 1)
	agent.model.next_all = lambda z_, a, task: z[1:] + 0.3 + split * 0.2 # mean off by 0.3, heads 0.2 from the mean
	m = latent_metrics(agent, buffer)
	assert m['error'] == pytest.approx(0.3, rel=1e-4) and m['sigma'] == pytest.approx(0.2, rel=1e-4)
	assert m['error_rel'] == pytest.approx(0.3 / m['std'], rel=1e-4)
	assert m['sigma_rel'] == pytest.approx(0.2 / m['std'], rel=1e-4)


def test_single_head_logs_no_sigma():
	assert not any('sigma' in k for k in latent_metrics(*agent_with_latents(torch.randn(4, 16, 32), ens_size=1)))
