from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

dmcontrol = pytest.importorskip('envs.dmcontrol')

CARTPOLE = 'cartpole-swingup-sparse' # 1-D action
FINGER = 'finger-spin' # 2-D action
# Norms differ from 0.5, where 2*K*|a|^2 == K*||a|| and the two forms could not be told apart.
ACTIONS = {
	CARTPOLE: [[0.8], [-1.0], [0.0], [0.3]],
	FINGER: [[0.6, -0.8], [1.0, 1.0], [0.0, 0.0], [-0.3, 0.1]],
}
COSTS = {
	'sq': lambda k, a: 2 * k * float(np.sum(np.square(a))),
	'l2': lambda k, a: k * float(np.linalg.norm(a)),
}


def _make_env(task, **overrides):
	return dmcontrol.make_env(OmegaConf.create(dict(task=task, obs='state', seed=1, **overrides)))


def _rollout(env, actions):
	out = [(env.reset(), None, None)]
	for a in actions:
		obs, r, _, info = env.step(np.array(a, dtype=np.float32))
		out.append((obs, r, info))
	return out


@pytest.mark.parametrize('task', [CARTPOLE, FINGER])
@pytest.mark.parametrize('form', ['sq', 'l2'])
def test_action_cost_form(task, form):
	actions = ACTIONS[task]
	base = _rollout(_make_env(task), actions)[1:]
	pen = _rollout(_make_env(task, action_cost=0.1, action_cost_form=form), actions)[1:]
	for (o0, r0, _), (o1, r1, info), a in zip(base, pen, actions):
		cost = COSTS[form](0.1, np.array(a, dtype=np.float32))
		assert info['action_cost'] == pytest.approx(cost)
		assert info['task_reward'] == r0
		assert r1 == pytest.approx(r0 - cost)
		np.testing.assert_array_equal(o1, o0) # the cost does not change the dynamics


def test_l2_matches_multimex_value():
	"""multimex: reward - K * np.linalg.norm(action), once per agent step. ||(0.6, -0.8)|| = 1 (L1 norm would be 1.4)."""
	info = _rollout(_make_env(FINGER, action_cost=0.4, action_cost_form='l2'), [[0.6, -0.8]])[1][2]
	assert info['action_cost'] == pytest.approx(0.4)


def test_default_form_is_sq():
	info = _rollout(_make_env(FINGER, action_cost=0.1), [[0.6, -0.8]])[1][2]
	assert info['action_cost'] == pytest.approx(2 * 0.1 * 1.0)


def test_unknown_form_rejected():
	with pytest.raises(AssertionError):
		_make_env(CARTPOLE, action_cost=0.1, action_cost_form='l1')


@pytest.mark.parametrize('task', [CARTPOLE, FINGER])
@pytest.mark.parametrize('form', ['sq', 'l2'])
def test_zero_cost_is_stock(task, form):
	actions = ACTIONS[task]
	stock = _rollout(_make_env(task), actions) # no action_cost keys at all
	zero = _rollout(_make_env(task, action_cost=0, action_cost_form=form), actions)
	for (o0, r0, i0), (o1, r1, i1) in zip(stock, zero):
		np.testing.assert_array_equal(o1, o0)
		assert r1 == r0
		assert i1 == i0
		if i1 is not None:
			assert 'action_cost' not in i1 and 'task_reward' not in i1


@pytest.mark.parametrize('action_cost', [0, 0.4])
def test_eval_logs_net_cost_and_task_return(action_cost):
	from trainer.online_trainer import OnlineTrainer

	class Env: # two steps: task reward 1 each, cost K each
		def reset(self):
			self.t = 0
			return None

		def step(self, action):
			self.t += 1
			info = defaultdict(float)
			if action_cost:
				info['action_cost'], info['task_reward'] = action_cost, 1.
			return None, torch.tensor(1. - action_cost), self.t == 2, info

	trainer = OnlineTrainer.__new__(OnlineTrainer)
	trainer.cfg = OmegaConf.create(dict(eval_episodes=2, save_video=False, action_cost=action_cost))
	trainer.env = Env()
	trainer.agent = SimpleNamespace(act=lambda obs, **kw: None)
	metrics = trainer.eval()
	assert metrics['episode_reward'] == pytest.approx(2 * (1 - action_cost))
	if action_cost:
		assert metrics['episode_action_cost'] == pytest.approx(2 * action_cost)
		assert metrics['episode_task_reward'] == pytest.approx(2.)
	else: # stock logs the same keys as before
		assert set(metrics) == {'episode_reward', 'episode_success', 'episode_length'}
