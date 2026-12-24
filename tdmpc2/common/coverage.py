"""
Diagnostic: how much of state space is visited, and does sigma fall as a region gets visited? Cartpole only.

Bins are over (cart position, pole angle), both read from the simulator state
[x, cos(theta), sin(theta), x_dot, theta_dot], which is also the observation when obs=state. A bin's visit
count is the number of transitions so far that started in it. With obs=rgb only the visits are measured: sigma
would need the images of the logged and the never-visited states.
Keeps its own transition log and random generator, so it never touches the replay buffer or training RNG.
"""
import numpy as np
import pandas as pd
import torch

X_LIMIT = 1.8 # cart slider range is [-X_LIMIT, X_LIMIT]
# Buckets of bins by visit count: (name, lowest count, highest count)
BUCKETS = (('0', 0, 0), ('1-9', 1, 9), ('10-99', 10, 99), ('100-999', 100, 999),
		   ('1k-10k', 1000, 9999), ('10k+', 10000, np.inf))


def cartpole_state(env):
	"""The simulator state [5], equal to the observation when obs=state."""
	physics = env.unwrapped.physics
	return torch.from_numpy(np.concatenate([physics.bounded_position(), physics.velocity()]).astype(np.float32))


class Coverage:
	def __init__(self, cfg, num_replay=4096, probes_per_bin=10):
		assert cfg.task.startswith('cartpole-'), 'coverage_every needs a cartpole task'
		self.cfg = cfg
		self.bins = cfg.coverage_bins
		self.num_replay = num_replay
		self.probes_per_bin = probes_per_bin
		self.rng = np.random.default_rng(cfg.seed)
		self.counts = np.zeros(self.bins**2, dtype=np.int64)
		capacity = cfg.steps + 1
		self.obs = np.zeros((capacity, 5), dtype=np.float32)
		self.action = np.zeros((capacity, cfg.action_dim), dtype=np.float32)
		self.bin = np.zeros(capacity, dtype=np.int64)
		self.size = 0
		self.rows = []

	def bin_index(self, obs):
		"""Bin of each observation, shape [N]."""
		theta = np.arctan2(obs[:, 2], obs[:, 1])
		i = np.clip(((obs[:, 0] + X_LIMIT) / (2*X_LIMIT) * self.bins).astype(np.int64), 0, self.bins-1)
		j = np.clip(((theta + np.pi) / (2*np.pi) * self.bins).astype(np.int64), 0, self.bins-1)
		return i*self.bins + j

	def add(self, obs, action):
		"""Record the transition that starts in simulator state `obs` with `action`."""
		n = self.size
		self.obs[n] = obs.numpy()
		self.action[n] = action.numpy()
		self.bin[n] = self.bin_index(self.obs[n:n+1])[0]
		self.counts[self.bin[n]] += 1
		self.size = n + 1

	def probe_states(self):
		"""
		Every bin centre, each combined with the same draws of (velocity, action) from visited transitions,
		so bins differ only in (x, theta). Includes never-visited bins.
		Returns obs [N,5], action [N,A] and the bin of each row [N].
		"""
		centres = (np.arange(self.bins) + 0.5) / self.bins
		x = np.repeat(centres * 2*X_LIMIT - X_LIMIT, self.bins)
		theta = np.tile(centres * 2*np.pi - np.pi, self.bins)
		k = self.probes_per_bin
		draw = self.rng.integers(self.size, size=k)
		pos = np.stack([x, np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)
		obs = np.concatenate([np.repeat(pos, k, axis=0), np.tile(self.obs[draw, 3:], (self.bins**2, 1))], axis=1)
		action = np.tile(self.action[draw], (self.bins**2, 1))
		return obs, action, np.repeat(np.arange(self.bins**2), k)

	def replay_sample(self):
		"""Indices of about num_replay logged transitions, split evenly over the non-empty buckets."""
		visits = self.counts[self.bin[:self.size]]
		groups = [np.flatnonzero((visits >= lo) & (visits <= hi)) for _, lo, hi in BUCKETS]
		groups = [g for g in groups if len(g)]
		share = self.num_replay // len(groups)
		return np.concatenate([self.rng.choice(g, min(share, len(g)), replace=False) for g in groups])

	@torch.no_grad()
	def _sigma(self, agent, obs, action):
		z = agent.model.encode(torch.from_numpy(obs).to(agent.device), None)
		return agent.model.sigma(z, torch.from_numpy(action).to(agent.device), None)[:, 0].cpu().numpy()

	def metrics(self, agent):
		"""
		coverage: share of bins visited. For ens_size > 1 and obs=state also sigma0 and, per visit-count bucket, the median
		sigma of logged transitions (replay_sigma) and of the probe states (probe_sigma).
		"""
		out = {'coverage': float((self.counts > 0).mean())}
		if self.cfg.ens_size > 1 and self.cfg.obs == 'state':
			out['sigma0'] = agent.sigma0.item()
			idx = self.replay_sample()
			probe_obs, probe_action, probe_bin = self.probe_states()
			for prefix, obs, action, bins in (
					('replay', self.obs[idx], self.action[idx], self.bin[idx]),
					('probe', probe_obs, probe_action, probe_bin)):
				sigma = self._sigma(agent, obs, action)
				visits = self.counts[bins]
				for name, lo, hi in BUCKETS:
					mask = (visits >= lo) & (visits <= hi)
					if mask.any():
						out[f'{prefix}_sigma/{name}'] = float(np.median(sigma[mask]))
		for name, lo, hi in BUCKETS:
			out[f'num_bins/{name}'] = int(((self.counts >= lo) & (self.counts <= hi)).sum())
		return out

	def save_csv(self, row, fp):
		self.rows.append(row)
		pd.DataFrame(self.rows).to_csv(fp, index=None)


def measure_sigma0_keep_rng(agent, buffer):
	"""measure_sigma0 for diagnostics at lam=0: restores the RNG state, so training is as without it."""
	devices = [agent.device] if agent.device.type == 'cuda' else []
	with torch.random.fork_rng(devices=devices):
		return agent.measure_sigma0(buffer)
