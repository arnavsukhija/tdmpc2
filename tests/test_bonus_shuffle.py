"""bonus_shuffle keeps the size of the epistemic bonus but not which state/action it belongs to."""
import torch

from helpers import make_agent, make_batch, make_cfg
from test_sign import _plan, _planner


def planner(shuffle, lam=1.0):
	agent = _planner(lam)
	agent.cfg.bonus_shuffle = shuffle
	return agent


def values(agent, bonus=True):
	"""Values of 256 random candidates; reward and Q are zero, so they are the discounted sums of the bonus."""
	g = torch.Generator().manual_seed(0)
	actions = torch.rand(3, 256, 3, generator=g) * 2 - 1
	z = torch.randn(1, 32, generator=g).repeat(256, 1)
	torch.manual_seed(1)
	return agent._estimate_value(z, actions, None, bonus=bonus).squeeze(1)


def test_planner_keeps_bonus_sums_but_not_their_owner():
	real, shuffled = values(planner(False)), values(planner(True))
	assert not torch.allclose(real, shuffled)
	# equal sorted values also mean one permutation for the whole horizon (one per step would change the sums)
	torch.testing.assert_close(real.sort().values, shuffled.sort().values)
	assert torch.corrcoef(torch.stack([real, shuffled]))[0, 1].abs() < 0.3


def test_planner_draws_a_new_permutation_per_call():
	agent = planner(True)
	z, actions = torch.zeros(256, 32), torch.rand(3, 256, 3)
	assert not torch.allclose(agent._estimate_value(z, actions, None), agent._estimate_value(z, actions, None))


def test_eval_plan_ignores_shuffle():
	assert torch.equal(_plan(planner(True), eval_mode=True), _plan(planner(False), eval_mode=True))


def test_td_bonus_is_permuted_over_the_batch_and_logs_are_not(monkeypatch):
	cfg = make_cfg(ens_size=5, lam=0.1, bonus_norm='peak', bonus_ema=0.99, bonus_peak_halflife=0)
	batch, seen, info = make_batch(cfg), {}, {}
	for shuffle in (False, True):
		cfg.bonus_shuffle = shuffle
		agent = make_agent(cfg)
		agent.bonus_norm.update(torch.ones(1))
		agent.sigma0.copy_(agent.bonus_norm.start())
		def fake_update(*args, sigma=None, **kwargs):
			seen[shuffle] = sigma
			return {}
		monkeypatch.setattr(agent, '_update', fake_update)
		torch.manual_seed(3)
		info[shuffle] = agent.update_batch(*batch)
	real, shuffled = seen[False], seen[True]
	assert real.shape == shuffled.shape and not torch.equal(real, shuffled)
	torch.testing.assert_close(real.sort(1).values, shuffled.sort(1).values) # each step keeps its own values
	assert info[False].keys() == info[True].keys()
	for k in info[False]: # sigma, sigma_rand, sigma0, sigma_ema, ...
		torch.testing.assert_close(info[False][k], info[True][k], msg=k)


def test_no_effect_without_bonus():
	cfg, out = make_cfg(ens_size=5, lam=0), []
	for shuffle in (False, True):
		cfg.bonus_shuffle = shuffle
		agent = make_agent(cfg)
		torch.manual_seed(5)
		info = agent.update_batch(*make_batch(cfg))
		action = agent.act(torch.randn(7), t0=True)
		out.append((info['total_loss'], action, torch.get_rng_state()))
	assert all(torch.equal(a, b) for a, b in zip(*out))
