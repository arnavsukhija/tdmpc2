import pytest
import torch

from common.bonus_norm import BonusNorm
from helpers import make_agent, make_batch, make_cfg


def _norm(mode, **kw):
	return BonusNorm(make_cfg(bonus_norm=mode, **kw))


def test_ema_first_update_then_decay():
	n = _norm('peak', bonus_ema=0.9)
	n.update(torch.full((4,), 2.0))
	assert n.ema.item() == pytest.approx(2.0)  # initialised at the first batch mean, not 0
	n.update(torch.full((4,), 1.0))
	assert n.ema.item() == pytest.approx(0.9 * 2.0 + 0.1 * 1.0)


def test_peak_is_monotone_and_starts_at_start():
	n = _norm('peak', bonus_ema=0.5)
	n.update(torch.full((4,), 10.0))  # before start(): not recorded
	assert n.peak.item() == 0
	for _ in range(20):
		n.update(torch.full((4,), 1.0))  # EMA decays toward 1
	d = n.start()
	assert d.item() == pytest.approx(n.ema.item()) and d.item() < 1.01
	seen = [n.peak.item()]
	for x in (3.0, 3.0, 0.1, 0.1, 0.1, 5.0, 0.0):
		n.update(torch.full((4,), x))
		seen.append(n.peak.item())
	assert all(b >= a for a, b in zip(seen, seen[1:]))
	n.update(torch.zeros(4))
	assert n.denominator().item() == pytest.approx(max(seen))  # falls in sigma do not lower the denominator


def test_std_denominator_matches_sample_std():
	n = _norm('std', bonus_ema=0.0)  # decay 0: the stats are those of the last batch
	x = torch.randn(256).abs()
	n.update(x)
	n.start()
	assert n.denominator().item() == pytest.approx(x.std(unbiased=False).item(), rel=1e-4)


def test_floor_for_collapsed_sigma():
	n = _norm('peak')
	n.update(torch.zeros(4))
	assert n.start().item() == pytest.approx(1e-8)


def test_sigma0_mode_has_no_normalizer_and_is_unchanged():
	assert make_agent(make_cfg(ens_size=3, lam=1.0)).bonus_norm is None


@pytest.mark.parametrize('mode', ['peak', 'std'])
def test_bonus_off_until_started_then_follows_normalizer(mode):
	cfg = make_cfg(ens_size=3, lam=2.0, bonus_norm=mode)
	batch = make_batch(cfg)
	agent = make_agent(cfg)
	info = agent.update_batch(*batch)
	assert info['bonus'].item() == 0 and torch.isinf(agent.sigma0)  # pretraining: bonus-free
	assert 'sigma_ema' in info and 'sigma_peak' in info
	agent.measure_sigma0(None)  # no buffer needed for peak/std
	info = agent.update_batch(*batch)
	assert torch.isfinite(agent.sigma0)
	assert agent.sigma0.item() == pytest.approx(agent.bonus_norm.denominator().item())
	obs, action, *_ = batch
	with torch.no_grad():
		sigma = agent.model.sigma(agent.model.encode(obs[:-1], None), action, None)
	# the bonus uses the current encoder/ensemble sigma over the normalizer used in this update
	assert info['bonus'].item() == pytest.approx((2.0 * sigma / agent.sigma0).mean().item(), rel=0.2)


def test_peak_bonus_mean_at_most_lam_at_start():
	cfg = make_cfg(ens_size=3, lam=1.0, bonus_norm='peak')
	agent = make_agent(cfg)
	batch = make_batch(cfg)
	agent.update_batch(*batch)
	agent.measure_sigma0(None)
	info = agent.update_batch(*batch)
	assert info['bonus'].item() <= 1.0 + 1e-3  # batch-mean sigma <= peak (peak includes this batch)


def test_checkpoint_roundtrip(tmp_path):
	cfg = make_cfg(ens_size=3, lam=1.0, bonus_norm='peak')
	a = make_agent(cfg)
	batch = make_batch(cfg)
	for _ in range(3):
		a.update_batch(*batch)
	a.measure_sigma0(None)
	a.update_batch(*batch)
	state = {'model': a.model.state_dict(), 'sigma0': a.sigma0, 'bonus_norm': a.bonus_norm.state_dict()}
	b = make_agent(cfg)
	b.load(state)
	assert b.bonus_norm.active and b.sigma0.item() == pytest.approx(a.sigma0.item())
	assert b.bonus_norm.peak.item() == pytest.approx(a.bonus_norm.peak.item())
