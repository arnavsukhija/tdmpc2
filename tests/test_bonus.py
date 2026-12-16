import pytest
import torch

from helpers import make_agent, make_batch, make_cfg


def test_sigma_formula_and_shape():
	cfg = make_cfg(ens_size=4)
	m = make_agent(cfg).model
	z, a = torch.randn(16, cfg.latent_dim), torch.rand(16, 3)
	s = m.sigma(z, a, None)
	assert s.shape == (16, 1)
	zs = m.next_all(z, a, None)  # [M, B, D]
	ref = ((zs - zs.mean(0)) ** 2).mean(dim=(0, 2)).sqrt()
	torch.testing.assert_close(s.squeeze(-1), ref)
	assert (s > 0).all()


def test_sigma_zero_for_single_head():
	m = make_agent(make_cfg(ens_size=1)).model
	assert (m.sigma(torch.randn(8, 32), torch.rand(8, 3), None) == 0).all()


def test_bonus_off_until_sigma0_measured():
	# sigma0 = inf -> bonus is exactly 0, so lam > 0 equals lam = 0 (pretraining updates are bonus-free)
	batch = make_batch(make_cfg())
	infos = []
	for lam in (0.0, 5.0):
		agent = make_agent(make_cfg(ens_size=3, lam=lam))
		infos.append(agent.update_batch(*batch))
	for k in ('consistency_loss', 'reward_loss', 'value_loss', 'total_loss'):
		assert infos[0][k].item() == pytest.approx(infos[1][k].item(), rel=1e-6), k
	assert infos[1]['bonus'].item() == 0


def test_bonus_enters_td_target_only():
	cfg = make_cfg(ens_size=3, lam=5.0)
	batch = make_batch(cfg)
	obs, action, reward, _ = batch
	agent = make_agent(cfg)
	agent.sigma0.fill_(0.01)
	seen = {}
	orig = agent._td_target
	agent._td_target = lambda next_z, r, *args: (seen.setdefault('reward', r.clone()), orig(next_z, r, *args))[1]
	with torch.no_grad():
		sigma = agent.model.sigma(agent.model.encode(obs[:-1], None), action, None)
	info = agent.update_batch(*batch)
	assert sigma.shape == reward.shape
	torch.testing.assert_close(seen['reward'], reward + 5.0 * sigma / 0.01)  # added (+), at (z_t, a_t)
	assert info['bonus'].item() == pytest.approx((5.0 * sigma / 0.01).mean().item(), rel=1e-5)
	# the reward head and the consistency loss never see the bonus
	ref = make_agent(make_cfg(ens_size=3, lam=0.0)).update_batch(*batch)
	for k in ('reward_loss', 'consistency_loss'):
		assert info[k].item() == pytest.approx(ref[k].item(), rel=1e-6), k


def test_measure_sigma0_once_with_floor():
	cfg = make_cfg(ens_size=3, lam=1.0)
	agent = make_agent(cfg)
	obs, action, *_ = make_batch(cfg)

	class Buf:
		def sample(self):
			return obs, action, None, None, None

	s0 = agent.measure_sigma0(Buf(), num_batches=3)
	z = agent.model.encode(obs[:-1], None)
	assert s0 == pytest.approx(agent.model.sigma(z, action, None).mean().item(), rel=1e-5)
	assert agent.sigma0.item() == pytest.approx(s0)

	agent1 = make_agent(make_cfg(ens_size=1))  # no disagreement -> floored, not 0
	assert agent1.measure_sigma0(Buf(), num_batches=1) == pytest.approx(1e-8)


def test_sigma_logged_for_ensemble_without_bonus():
	# lam=0, ens_size>1: the disagreement diagnostics are logged, the bonus ones are not
	cfg = make_cfg(ens_size=3, lam=0.0)
	info = make_agent(cfg).update_batch(*make_batch(cfg))
	assert info['sigma'] > 0 and info['sigma_rand'] > 0
	assert 'bonus' not in info
	# and a single head logs nothing extra (stock behaviour)
	cfg1 = make_cfg()
	assert 'sigma' not in make_agent(cfg1).update_batch(*make_batch(cfg1))
