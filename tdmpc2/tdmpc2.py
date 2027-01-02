import torch
import torch.nn.functional as F

from common import math
from common.bonus_norm import BonusNorm
from common.scale import RunningScale
from common.world_model import WorldModel
from common.layers import api_model_conversion


class TDMPC2(torch.nn.Module):
	"""
	TD-MPC2 agent. Implements training + inference.
	Can be used for both single-task and multi-task experiments,
	and supports both state and pixel observations.
	"""

	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		self.device = torch.device('cuda:0')
		self.model = WorldModel(cfg).to(self.device)
		self.optim = torch.optim.Adam([
			{'params': self.model._encoder.parameters(), 'lr': self.cfg.lr*self.cfg.enc_lr_scale},
			{'params': self.model._dynamics.parameters()},
			{'params': self.model._reward.parameters()},
			{'params': self.model._termination.parameters() if self.cfg.episodic else []},
			{'params': self.model._Qs.parameters()},
			{'params': self.model._task_emb.parameters() if self.cfg.multitask else []
			 }
		], lr=self.cfg.lr, capturable=True)
		self.pi_optim = torch.optim.Adam(self.model._pi.parameters(), lr=self.cfg.lr, eps=1e-5, capturable=True)
		self.model.eval()
		self.scale = RunningScale(cfg)
		self.cfg.iterations += 2*int(cfg.action_dim >= 20) # Heuristic for large action spaces
		self.discount = torch.tensor(
			[self._get_discount(ep_len) for ep_len in cfg.episode_lengths], device='cuda:0'
		) if self.cfg.multitask else self._get_discount(cfg.episode_length)
		print('Episode length:', cfg.episode_length)
		print('Discount factor:', self.discount)
		self._prev_mean = torch.nn.Buffer(torch.zeros(self.cfg.horizon, self.cfg.action_dim, device=self.device))
		assert self.cfg.lam == 0 or self.cfg.ens_size > 1, 'lam != 0 needs ens_size > 1 (sigma is 0 for one head)'
		# Normalizer of the epistemic bonus (the denominator in lam * sigma / sigma0). bonus_norm=sigma0: measured once
		# after the seed-step pretraining (measure_sigma0). peak/std: follows a running statistic (BonusNorm).
		# inf until measure_sigma0, so the bonus is exactly 0 during pretraining.
		self.sigma0 = torch.nn.Buffer(torch.full((), float('inf'), device=self.device))
		self.bonus_norm = BonusNorm(cfg, self.device) if cfg.get('bonus_norm', 'sigma0') != 'sigma0' else None
		if cfg.compile:
			print('Compiling update function with torch.compile...')
			self._update = torch.compile(self._update, mode=cfg.get('compile_mode', 'reduce-overhead'))

	@property
	def plan(self):
		_plan_val = getattr(self, "_plan_val", None)
		if _plan_val is not None:
			return _plan_val
		if self.cfg.compile:
			plan = torch.compile(self._plan, mode=self.cfg.get('compile_mode', 'reduce-overhead'))
		else:
			plan = self._plan
		self._plan_val = plan
		return self._plan_val

	def _get_discount(self, episode_length):
		"""
		Returns discount factor for a given episode length.
		Simple heuristic that scales discount linearly with episode length.
		Default values should work well for most tasks, but can be changed as needed.

		Args:
			episode_length (int): Length of the episode. Assumes episodes are of fixed length.

		Returns:
			float: Discount factor for the task.
		"""
		frac = episode_length/self.cfg.discount_denom
		return min(max((frac-1)/(frac), self.cfg.discount_min), self.cfg.discount_max)

	def save(self, fp):
		"""
		Save state dict of the agent to filepath.

		Args:
			fp (str): Filepath to save state dict to.
		"""
		state = {"model": self.model.state_dict(), "sigma0": self.sigma0}
		if self.bonus_norm is not None:
			state["bonus_norm"] = self.bonus_norm.state_dict()
		torch.save(state, fp)

	def load(self, fp):
		"""
		Load a saved state dict from filepath (or dictionary) into current agent.

		Args:
			fp (str or dict): Filepath or state dict to load.
		"""
		if isinstance(fp, dict):
			state_dict = fp
		else:
			state_dict = torch.load(fp, map_location=torch.get_default_device(), weights_only=False)
		if "sigma0" in state_dict: # bonus normalizer; absent in stock checkpoints
			self.sigma0.copy_(state_dict["sigma0"])
			if self.bonus_norm is not None and "bonus_norm" in state_dict:
				self.bonus_norm.load_state_dict(state_dict["bonus_norm"])
				self.bonus_norm.active = bool(torch.isfinite(self.sigma0))
		state_dict = state_dict["model"] if "model" in state_dict else state_dict
		state_dict = api_model_conversion(self.model.state_dict(), state_dict)
		self.model.load_state_dict(state_dict)
		return

	@torch.no_grad()
	def act(self, obs, t0=False, eval_mode=False, task=None):
		"""
		Select an action by planning in the latent space of the world model.

		Args:
			obs (torch.Tensor): Observation from the environment.
			t0 (bool): Whether this is the first observation in the episode.
			eval_mode (bool): Whether to use the mean of the action distribution.
			task (int): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: Action to take in the environment.
		"""
		obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
		if task is not None:
			task = torch.tensor([task], device=self.device)
		if self.cfg.mpc:
			return self.plan(obs, t0=t0, eval_mode=eval_mode, task=task).cpu()
		z = self.model.encode(obs, task)
		action, info = self.model.pi(z, task)
		if eval_mode:
			action = info["mean"]
		return action[0].cpu()

	@torch.no_grad()
	def measure_sigma0(self, buffer, num_batches=10):
		"""
		Measure the bonus normalizer sigma0 ONCE: mean sigma over replay batches with the current
		ensemble, floored at 1e-8. Call right after the seed-step pretraining updates, never again.
		"""
		if self.bonus_norm is not None: # peak/std: no sampling, the running statistic already exists
			self.sigma0.copy_(self.bonus_norm.start())
			return self.sigma0.item()
		sigmas = []
		for _ in range(num_batches):
			obs, action, *_ = buffer.sample()
			sigmas.append(self.model.sigma(self.model.encode(obs[:-1], None), action, None).mean())
		sigma0 = torch.stack(sigmas).mean().clamp(min=1e-8)
		self.sigma0.copy_(sigma0)
		return sigma0.item()

	@torch.no_grad()
	def _estimate_value(self, z, actions, task, bonus=True):
		"""Estimate value of a trajectory starting at latent state z and executing given actions.
		bonus=False drops the per-step epistemic bonus (used in eval). Q and the policy prior were still trained
		with the bonus, so eval stays optimistic through the terminal value; that keeps Q comparable across lam."""
		use_bonus = self.cfg.lam != 0 and bonus # hoisted: OmegaConf lookups are slow in the horizon loop
		# control: one permutation for the whole horizon, so the summed bonuses keep their values and only change owner
		perm = torch.rand(self.cfg.num_samples, device=z.device).argsort() if use_bonus and self.cfg.get('bonus_shuffle', False) else None
		G, discount = 0, 1
		termination = torch.zeros(self.cfg.num_samples, 1, dtype=torch.float32, device=z.device)
		for t in range(self.cfg.horizon):
			reward = math.two_hot_inv(self.model.reward(z, actions[t], task), self.cfg)
			if use_bonus:
				# optimism: add the bonus at (z_t, a_t), before z is advanced; one ensemble forward for both
				z_all = self.model.next_all(z, actions[t], task)
				sigma = self.model.ens_sigma(z_all)
				if perm is not None:
					sigma = sigma[perm]
				reward = reward + self.cfg.lam * sigma / self.sigma0
				z = z_all.mean(0)
			else:
				z = self.model.next(z, actions[t], task)
			G = G + discount * (1-termination) * reward
			discount_update = self.discount[torch.tensor(task)] if self.cfg.multitask else self.discount
			discount = discount * discount_update
			if self.cfg.episodic:
				termination = torch.clip(termination + (self.model.termination(z, task) > 0.5).float(), max=1.)
		action, _ = self.model.pi(z, task)
		return G + discount * (1-termination) * self.model.Q(z, action, task, return_type='avg')

	@torch.no_grad()
	def _plan(self, obs, t0=False, eval_mode=False, task=None):
		"""
		Plan a sequence of actions using the learned world model.

		Args:
			z (torch.Tensor): Latent state from which to plan.
			t0 (bool): Whether this is the first observation in the episode.
			eval_mode (bool): Whether to use the mean of the action distribution.
			task (Torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: Action to take in the environment.
		"""
		# Sample policy trajectories
		z = self.model.encode(obs, task)
		if self.cfg.num_pi_trajs > 0:
			pi_actions = torch.empty(self.cfg.horizon, self.cfg.num_pi_trajs, self.cfg.action_dim, device=self.device)
			_z = z.repeat(self.cfg.num_pi_trajs, 1)
			for t in range(self.cfg.horizon-1):
				pi_actions[t], _ = self.model.pi(_z, task)
				_z = self.model.next(_z, pi_actions[t], task)
			pi_actions[-1], _ = self.model.pi(_z, task)

		# Initialize state and parameters
		z = z.repeat(self.cfg.num_samples, 1)
		mean = torch.zeros(self.cfg.horizon, self.cfg.action_dim, device=self.device)
		std = torch.full((self.cfg.horizon, self.cfg.action_dim), self.cfg.max_std, dtype=torch.float, device=self.device)
		if not t0:
			mean[:-1] = self._prev_mean[1:]
		actions = torch.empty(self.cfg.horizon, self.cfg.num_samples, self.cfg.action_dim, device=self.device)
		if self.cfg.num_pi_trajs > 0:
			actions[:, :self.cfg.num_pi_trajs] = pi_actions

		# Iterate MPPI
		for _ in range(self.cfg.iterations):

			# Sample actions
			r = torch.randn(self.cfg.horizon, self.cfg.num_samples-self.cfg.num_pi_trajs, self.cfg.action_dim, device=std.device)
			actions_sample = mean.unsqueeze(1) + std.unsqueeze(1) * r
			actions_sample = actions_sample.clamp(-1, 1)
			actions[:, self.cfg.num_pi_trajs:] = actions_sample
			if self.cfg.multitask:
				actions = actions * self.model._action_masks[task]

			# Compute elite actions
			value = self._estimate_value(z, actions, task, bonus=not eval_mode).nan_to_num(0)
			elite_idxs = torch.topk(value.squeeze(1), self.cfg.num_elites, dim=0).indices
			elite_value, elite_actions = value[elite_idxs], actions[:, elite_idxs]

			# Update parameters
			max_value = elite_value.max(0).values
			score = torch.exp(self.cfg.temperature*(elite_value - max_value))
			score = score / score.sum(0)
			mean = (score.unsqueeze(0) * elite_actions).sum(dim=1) / (score.sum(0) + 1e-9)
			std = ((score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1) / (score.sum(0) + 1e-9)).sqrt()
			std = std.clamp(self.cfg.min_std, self.cfg.max_std)
			if self.cfg.multitask:
				mean = mean * self.model._action_masks[task]
				std = std * self.model._action_masks[task]

		# Select action
		rand_idx = math.gumbel_softmax_sample(score.squeeze(1))
		actions = torch.index_select(elite_actions, 1, rand_idx).squeeze(1)
		a, std = actions[0], std[0]
		if not eval_mode:
			a = a + std * torch.randn(self.cfg.action_dim, device=std.device)
		self._prev_mean.copy_(mean)
		return a.clamp(-1, 1)

	def update_pi(self, zs, task):
		"""
		Update policy using a sequence of latent states.

		Args:
			zs (torch.Tensor): Sequence of latent states.
			task (torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			float: Loss of the policy update.
		"""
		action, info = self.model.pi(zs, task)
		qs = self.model.Q(zs, action, task, return_type='avg', detach=True)
		self.scale.update(qs[0])
		qs = self.scale(qs)

		# Loss is a weighted sum of Q-values
		rho = torch.pow(self.cfg.rho, torch.arange(len(qs), device=self.device))
		pi_loss = (-(self.cfg.entropy_coef * info["scaled_entropy"] + qs).mean(dim=(1,2)) * rho).mean()
		pi_loss.backward()
		pi_grad_norm = torch.nn.utils.clip_grad_norm_(self.model._pi.parameters(), self.cfg.grad_clip_norm)
		self.pi_optim.step()
		self.pi_optim.zero_grad(set_to_none=True)

		info = {
			"pi_loss": pi_loss,
			"pi_grad_norm": pi_grad_norm,
			"pi_entropy": info["entropy"],
			"pi_scaled_entropy": info["scaled_entropy"],
			"pi_scale": self.scale.value,
			"pi_sat": (action.detach().abs() > 0.95).float().mean(),
		}
		return info

	@torch.no_grad()
	def _td_target(self, next_z, reward, terminated, task):
		"""
		Compute the TD-target from a reward and the observation at the following time step.

		Args:
			next_z (torch.Tensor): Latent state at the following time step.
			reward (torch.Tensor): Reward at the current time step.
			terminated (torch.Tensor): Termination signal at the current time step.
			task (torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: TD-target.
		"""
		action, _ = self.model.pi(next_z, task)
		discount = self.discount[task].unsqueeze(-1) if self.cfg.multitask else self.discount
		return reward + discount * (1-terminated) * self.model.Q(next_z, action, task, return_type='min', target=True)

	def _update(self, obs, action, reward, terminated, task=None, sigma=None):
		# sigma [H,B,1] (None unless lam != 0) is computed OUTSIDE this compiled function, in update_batch:
		# ensemble calls under no_grad next to the grad ones multiplied dynamo recompiles and made updates ~10x slower.
		# Compute targets
		with torch.no_grad():
			next_z = self.model.encode(obs[1:], task)
			td_reward = reward
			if sigma is not None:
				bonus = self.cfg.lam * sigma / self.sigma0
				td_reward = reward + bonus # the reward head is still trained on the raw reward
			td_targets = self._td_target(next_z, td_reward, terminated, task)

		# Prepare for update
		self.model.train()

		# Latent rollout
		zs = torch.empty(self.cfg.horizon+1, self.cfg.batch_size, self.cfg.latent_dim, device=self.device)
		z = self.model.encode(obs[0], task)
		zs[0] = z
		consistency_loss = 0
		for t, (_action, _next_z) in enumerate(zip(action.unbind(0), next_z.unbind(0))):
			z_all = self.model.next_all(z, _action, task) # [M, B, D], one forward pass
			z = z_all.mean(0) # rollout continues on the ensemble mean
			consistency_loss = consistency_loss + F.mse_loss(z_all, _next_z.expand_as(z_all)) * self.cfg.rho**t # mean of per-head MSEs
			zs[t+1] = z

		# Predictions
		_zs = zs[:-1]
		qs = self.model.Q(_zs, action, task, return_type='all')
		reward_preds = self.model.reward(_zs, action, task)
		if self.cfg.episodic:
			termination_pred = self.model.termination(zs[1:], task, unnormalized=True)

		# Compute losses
		reward_loss, value_loss = 0, 0
		for t, (rew_pred_unbind, rew_unbind, td_targets_unbind, qs_unbind) in enumerate(zip(reward_preds.unbind(0), reward.unbind(0), td_targets.unbind(0), qs.unbind(1))):
			reward_loss = reward_loss + math.soft_ce(rew_pred_unbind, rew_unbind, self.cfg).mean() * self.cfg.rho**t
			for _, qs_unbind_unbind in enumerate(qs_unbind.unbind(0)):
				value_loss = value_loss + math.soft_ce(qs_unbind_unbind, td_targets_unbind, self.cfg).mean() * self.cfg.rho**t

		consistency_loss = consistency_loss / self.cfg.horizon
		reward_loss = reward_loss / self.cfg.horizon
		if self.cfg.episodic:
			termination_loss = F.binary_cross_entropy_with_logits(termination_pred, terminated)
		else:
			termination_loss = 0.
		value_loss = value_loss / (self.cfg.horizon * self.cfg.num_q)
		total_loss = (
			self.cfg.consistency_coef * consistency_loss +
			self.cfg.reward_coef * reward_loss +
			self.cfg.termination_coef * termination_loss +
			self.cfg.value_coef * value_loss
		)

		# Update model
		total_loss.backward()
		grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
		self.optim.step()
		self.optim.zero_grad(set_to_none=True)

		# Update policy
		pi_info = self.update_pi(zs.detach(), task)

		# Update target Q-functions
		self.model.soft_update_target_Q()

		# Return training statistics
		self.model.eval()
		info = {
			"consistency_loss": consistency_loss,
			"reward_loss": reward_loss,
			"value_loss": value_loss,
			"termination_loss": termination_loss,
			"total_loss": total_loss,
			"grad_norm": grad_norm,
		}
		if self.cfg.episodic:
			info.update(math.termination_statistics(torch.sigmoid(termination_pred[-1]), terminated[-1]))
		info.update(pi_info)
		if sigma is not None:
			info.update({"bonus": bonus.mean(), "bonus_max": bonus.max()})
		return {k: v.detach().mean() if isinstance(v, torch.Tensor) else torch.tensor(v) \
			for k, v in info.items()}

	def update(self, buffer):
		"""
		Main update function. Corresponds to one iteration of model learning.

		Args:
			buffer (common.buffer.Buffer): Replay buffer.

		Returns:
			dict: Dictionary of training statistics.
		"""
		obs, action, reward, terminated, task = buffer.sample()
		return self.update_batch(obs, action, reward, terminated, task)

	def update_batch(self, obs, action, reward, terminated, task=None):
		"""One update on a given batch. For ens_size > 1 the epistemic uncertainty is computed here, eagerly."""
		kwargs, extra = {}, {}
		if task is not None:
			kwargs["task"] = task
		if self.cfg.ens_size > 1 and (self.cfg.lam != 0 or self.cfg.get('ens_diag', True)):
			# sigma is recomputed with the current ensemble at every update, never stored. Logged for any
			# ens_size > 1 (also lam=0) to check that disagreement is higher off the data than on it.
			with torch.no_grad():
				z_buf = self.model.encode(obs[:-1], task)
				sigma = self.model.sigma(z_buf, action, task)
				sigma_rand = self.model.sigma(z_buf, torch.rand_like(action) * 2 - 1, task) # same states, random actions
			extra = {"sigma": sigma.mean(), "sigma_rand": sigma_rand.mean()}
			if self.bonus_norm is not None:
				self.bonus_norm.update(sigma) # before _update, so under peak the batch-mean bonus is <= lam
				if self.bonus_norm.active:
					self.sigma0.copy_(self.bonus_norm.denominator())
					# live denominator; sigma_rel near 0 under peak = bonus muted (converged, or stuck after a spike)
					extra.update(sigma0=self.sigma0.clone(), sigma_rel=self.bonus_norm.ema / self.sigma0)
				extra.update(sigma_ema=self.bonus_norm.ema.clone(), sigma_peak=self.bonus_norm.peak.clone())
			if self.cfg.lam != 0:
				if self.cfg.get('bonus_shuffle', False): # only the bonus is shuffled; logs and bonus_norm use the real sigma
					sigma = sigma[:, torch.randperm(sigma.shape[1], device=sigma.device)]
				kwargs["sigma"] = sigma
		torch.compiler.cudagraph_mark_step_begin()
		info = self._update(obs, action, reward, terminated, **kwargs)
		info.update(extra)
		return info
