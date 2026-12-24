import pytest
import torch
import torch.nn.functional as F

from helpers import make_agent, make_batch, make_cfg

# Recorded from main (stock TDMPC2._update) on this exact cfg/seed/batch, two consecutive updates, on CPU with the
# versions pinned in docker/environment.yaml (torch 2.7.1, tensordict 0.8.3). Other versions give other numbers:
# re-record from main before suspecting the model.
STOCK = [
	dict(consistency_loss=0.01597725, reward_loss=1.77597141, value_loss=1.77597141, total_loss=0.67473924, pi_loss=0.00110235),
	dict(consistency_loss=0.01355241, reward_loss=1.76941168, value_loss=1.76999378, total_loss=0.62498879, pi_loss=0.00098391),
]
STOCK_PARAMS = 50906


def test_ens1_matches_stock():
	cfg = make_cfg(ens_size=1)
	agent, batch = make_agent(cfg), make_batch(cfg)
	# some versions also count the meta-device template that Ensemble keeps (as for _Qs); 0 with the pinned ones
	template = sum(p.numel() for p in agent.model._dynamics.module.parameters())
	assert agent.model.total_params - template == STOCK_PARAMS
	for ref in STOCK:
		info = agent._update(*batch)
		for k, v in ref.items():
			assert info[k].item() == pytest.approx(v, rel=1e-5, abs=1e-7), k


def test_default_is_ens1():
	cfg = make_cfg()
	assert cfg.get('ens_size', 1) == 1
	assert len(make_agent(cfg).model._dynamics) == 1


@pytest.mark.parametrize('M', [2, 5])
def test_next_all_shape_and_mean(M):
	cfg = make_cfg(ens_size=M)
	m = make_agent(cfg).model
	z, a = torch.randn(16, cfg.latent_dim), torch.rand(16, 3)
	zs = m.next_all(z, a, None)
	assert zs.shape == (M, 16, cfg.latent_dim)
	assert (zs[0] - zs[1]).abs().max() > 0 # heads are initialised differently
	torch.testing.assert_close(m.next(z, a, None), zs.mean(0))
	# mean of SimNorm outputs stays on the simplex: each group of simnorm_dim sums to 1
	torch.testing.assert_close(m.next(z, a, None).view(16, -1, cfg.simnorm_dim).sum(-1), torch.ones(16, cfg.latent_dim // cfg.simnorm_dim))


def test_ens_consistency_is_mean_of_head_mses_on_mean_rollout():
	cfg = make_cfg(ens_size=3)
	agent, batch = make_agent(cfg), make_batch(cfg)
	obs, action, *_ = batch
	m = agent.model
	with torch.no_grad():
		next_z = m.encode(obs[1:], None)
		z, ref = m.encode(obs[0], None), 0
		for t in range(cfg.horizon):
			zs = m.next_all(z, action[t], None)
			ref = ref + sum(F.mse_loss(h, next_z[t]) for h in zs) / 3 * cfg.rho**t
			z = zs.mean(0)
		ref = ref / cfg.horizon
	info = agent._update(*batch)
	assert info['consistency_loss'].item() == pytest.approx(ref.item(), rel=1e-5)


def test_all_heads_receive_gradient():
	cfg = make_cfg(ens_size=3)
	agent, batch = make_agent(cfg), make_batch(cfg)
	before = agent.model._dynamics.params.data.clone()
	agent._update(*batch)
	after = agent.model._dynamics.params.data
	for k in before.keys(True, True):
		d = (after[k] - before[k]).flatten(1).abs().amax(1)
		assert (d > 0).all(), k
