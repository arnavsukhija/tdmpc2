import numpy as np
import pytest
from omegaconf import OmegaConf

dmcontrol = pytest.importorskip('envs.dmcontrol')


def _rollout(action_cost, actions):
	cfg = OmegaConf.create(dict(task='cartpole-swingup-sparse', obs='state', seed=1, action_cost=action_cost))
	env = dmcontrol.make_env(cfg)
	env.reset()
	out = []
	for a in actions:
		_, r, _, info = env.step(np.array(a, dtype=np.float32))
		out.append((r, info['action_cost']))
	return out


def test_action_cost_subtracts_quadratic_penalty_per_sim_step():
	actions = [[0.5], [-1.0], [0.0], [0.3]]
	base = _rollout(0., actions)
	pen = _rollout(0.1, actions)
	for (r0, c0), (r1, c1), a in zip(base, pen, actions):
		assert c0 == 0
		assert c1 == pytest.approx(2 * 0.1 * a[0] ** 2)
		assert r1 == pytest.approx(r0 - c1)  # same seed: same dynamics and task reward
