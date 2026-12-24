"""The epistemic bonus is ADDED to the reward (optimism): the planner must prefer high-sigma actions."""
import torch

from helpers import make_agent, make_cfg


def _planner(lam):
	cfg = make_cfg(ens_size=2, lam=lam, num_samples=256, num_elites=32, num_pi_trajs=8, iterations=4)
	agent = make_agent(cfg)
	m = agent.model
	# reward head outputs zero, Q is zero (zero-initialised last layer) -> value comes from the bonus alone
	torch.nn.init.zeros_(m._reward[-1].weight)
	torch.nn.init.zeros_(m._reward[-1].bias)
	agent.sigma0.fill_(1.0)

	# Hand-built dynamics: two heads agree except for a split that grows with relu(a[0]),
	# so sigma(z, a) = relu(a[0]) exactly; actions with a[0] <= 0 have sigma = 0.
	def next_all(z, a, task):
		base = z.expand(2, *z.shape).clone()
		split = torch.stack([torch.ones(()), -torch.ones(())]).view(2, *[1] * z.ndim)
		return base + split * a[..., :1].clamp(min=0)
	m.next_all = next_all
	return agent


def _plan(agent, eval_mode=False):
	# train-mode planning (the bonus is dropped in eval_mode)
	torch.manual_seed(0)
	obs = torch.randn(7)
	return agent.act(obs, t0=True, eval_mode=eval_mode)


def test_sigma_of_hand_built_case():
	m = _planner(1.0).model
	z, a = torch.randn(5, 32), torch.zeros(5, 3)
	a[:, 0] = torch.tensor([-1., 0., .25, .5, 1.])
	assert torch.allclose(m.sigma(z, a, None).squeeze(-1), a[:, 0].clamp(min=0))


def test_optimism_picks_high_sigma_action():
	a = _plan(_planner(lam=1.0))
	assert a[0] > 0.5, a


def test_pessimism_would_avoid_it():
	# sanity check that the test can fail: flipping the sign of lam flips the choice
	a = _plan(_planner(lam=-1.0))
	assert a[0] < 0.0, a


def test_eval_mode_plans_without_bonus():
	# eval measures task performance: with lam=1 the eval plan must equal the lam=0 plan (same seed)
	a_lam = _plan(_planner(lam=1.0), eval_mode=True)
	a_zero = _plan(_planner(lam=0.0), eval_mode=True)
	assert torch.equal(a_lam, a_zero)
	# and the bonus is really on in train mode, so the test is not vacuous
	assert _plan(_planner(lam=1.0))[0] > 0.5
