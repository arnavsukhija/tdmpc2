"""The diagnostics only log: a training run with them on must be identical to one with them off."""
import pytest
import torch

from common.buffer import Buffer
from helpers import make_agent, make_cfg
from trainer.online_trainer import OnlineTrainer


class FakeEnv:
	"""Episodes of 10 random observations."""
	def __init__(self, cfg):
		self.g, self.shape, self.t = torch.Generator().manual_seed(0), list(cfg.obs_shape[cfg.obs]), 0
		self.pixels = cfg.obs == 'rgb'

	def _obs(self):
		if self.pixels:
			return torch.randint(0, 256, self.shape, generator=self.g, dtype=torch.uint8)
		return torch.randn(self.shape, generator=self.g)

	def rand_act(self):
		return torch.rand(3, generator=self.g) * 2 - 1

	def reset(self):
		self.t = 0
		return self._obs()

	def step(self, action):
		self.t += 1
		return self._obs(), action.sum(), self.t == 10, {'success': 0., 'terminated': torch.tensor(0.)}


class FakeLogger:
	def __init__(self):
		self.train, self.latent = [], []

	def log(self, d, category):
		if category == 'train':
			self.train.append(dict(d))

	def log_latent(self, d):
		self.latent.append(d)

	def finish(self, agent):
		pass


def train(monkeypatch, **overrides):
	"""The real OnlineTrainer and Buffer on CPU. Returns the losses of every update, the final weights and the logger."""
	monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (0, 0)) # replay storage on CPU
	monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'cpu')
	cfg = make_cfg(**{**dict(ens_size=3, lam=0.1, bonus_norm='peak', steps=45, seed_steps=20, buffer_size=1000, eval_freq=1000,
		eval_episodes=0, save_video=False, save_freq=0, coverage_every=0, heldout_diag=False, latent_diag_every=0), **overrides})
	agent, buffer, logger, losses = make_agent(cfg), Buffer(cfg), FakeLogger(), []
	buffer._device = torch.device('cpu')
	update = agent.update
	def recorded_update(buffer):
		info = update(buffer)
		losses.append({k: v.clone() for k, v in info.items()})
		return info
	agent.update = recorded_update
	torch.manual_seed(1)
	OnlineTrainer(cfg=cfg, env=FakeEnv(cfg), agent=agent, buffer=buffer, logger=logger).train()
	return losses, agent.model.state_dict(), logger


@pytest.mark.filterwarnings('ignore:Mean of empty slice') # no eval episodes
@pytest.mark.parametrize('pixels', [False, True])
def test_training_is_identical_with_diagnostics_on(monkeypatch, pixels):
	kw = dict(obs='rgb', obs_shape={'rgb': [9, 64, 64]}, num_channels=4, latent_dim=64, batch_size=8) if pixels else {}
	losses, weights, off = train(monkeypatch, **kw)
	losses_on, weights_on, on = train(monkeypatch, heldout_diag=True, latent_diag_every=5, **kw)
	assert len(losses) == len(losses_on) == 20 + 25
	for a, b in zip(losses, losses_on):
		assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
	for k, v in weights.items():
		if isinstance(v, torch.Tensor):
			assert torch.equal(v, weights_on[k]), k
	assert off.latent == [] and [d['step'] for d in on.latent] == [20, 25, 30, 35, 40, 45] # first one after pretraining
	assert all(d['std'] > 0 and d['eff_dim'] > 1 for d in on.latent)
	assert 'heldout_corr' in on.train[-1] and 'heldout_corr' not in off.train[-1]
