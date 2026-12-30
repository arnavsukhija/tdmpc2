from time import time

import numpy as np
import torch
from tensordict.tensordict import TensorDict
from common.coverage import Coverage, measure_sigma0_keep_rng
from trainer.base import Trainer


class OnlineTrainer(Trainer):
	"""Trainer class for single-task online TD-MPC2 training."""

	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self._step = 0
		self._ep_idx = 0
		self._start_time = time()
		self._coverage = Coverage(self.cfg) if self.cfg.coverage_every else None

	def common_metrics(self):
		"""Return a dictionary of current metrics."""
		elapsed_time = time() - self._start_time
		return dict(
			step=self._step,
			episode=self._ep_idx,
			elapsed_time=elapsed_time,
			steps_per_second=self._step / elapsed_time
		)

	def eval(self):
		"""Evaluate a TD-MPC2 agent."""
		ep_rewards, ep_successes, ep_lengths, ep_costs, ep_task_rewards = [], [], [], [], []
		for i in range(self.cfg.eval_episodes):
			obs, done, ep_reward, t, ep_cost, ep_task_reward = self.env.reset(), False, 0, 0, 0., 0.
			if self.cfg.save_video:
				self.logger.video.init(self.env, enabled=(i==0))
			while not done:
				torch.compiler.cudagraph_mark_step_begin()
				action = self.agent.act(obs, t0=t==0, eval_mode=True)
				obs, reward, done, info = self.env.step(action)
				ep_reward += reward
				ep_cost += info['action_cost'] # both 0 unless action_cost > 0 (DMControl)
				ep_task_reward += info['task_reward']
				t += 1
				if self.cfg.save_video:
					self.logger.video.record(self.env)
			ep_rewards.append(ep_reward)
			ep_successes.append(info['success'])
			ep_lengths.append(t)
			ep_costs.append(ep_cost)
			ep_task_rewards.append(ep_task_reward)
			if self.cfg.save_video:
				self.logger.video.save(self._step)
		return dict(
			episode_reward=np.nanmean(ep_rewards),
			episode_success=np.nanmean(ep_successes),
			episode_length= np.nanmean(ep_lengths),
			**(dict(episode_action_cost=np.nanmean(ep_costs), episode_task_reward=np.nanmean(ep_task_rewards))
				if self.cfg.get('action_cost', 0) else {}),
		)

	def to_td(self, obs, action=None, reward=None, terminated=None):
		"""Creates a TensorDict for a new episode."""
		if isinstance(obs, dict):
			obs = TensorDict(obs, batch_size=(), device='cpu')
		else:
			obs = obs.unsqueeze(0).cpu()
		if action is None:
			action = torch.full_like(self.env.rand_act(), float('nan'))
		if reward is None:
			reward = torch.tensor(float('nan'))
		if terminated is None:
			terminated = torch.tensor(float('nan'))
		td = TensorDict(
			obs=obs,
			action=action.unsqueeze(0),
			reward=reward.unsqueeze(0),
			terminated=terminated.unsqueeze(0),
		batch_size=(1,))
		return td

	def train(self):
		"""Train a TD-MPC2 agent."""
		train_metrics, done, eval_next = {}, True, False
		ep_cost, ep_task_reward, first_reward_step = 0., 0., None # logged only if action_cost > 0
		import socket
		print(f'host={socket.gethostname()} gpu={torch.cuda.get_device_name()} torch={torch.__version__} compile={self.cfg.compile} mode={self.cfg.get("compile_mode", "reduce-overhead")}')
		while self._step <= self.cfg.steps:
			# Evaluate agent periodically
			if self._step % self.cfg.eval_freq == 0:
				eval_next = True

			# Save a model checkpoint periodically (off by default)
			if self.cfg.save_freq and self._step > 0 and self._step % self.cfg.save_freq == 0:
				self.logger.save_checkpoint(self.agent, self._step)

			# Reset environment
			if done:
				if eval_next:
					eval_metrics = self.eval()
					eval_metrics.update(self.common_metrics())
					self.logger.log(eval_metrics, 'eval')
					eval_next = False

				if self._step > 0:
					if info['terminated'] and not self.cfg.episodic:
						raise ValueError('Termination detected but you are not in episodic mode. ' \
						'Set `episodic=true` to enable support for terminations.')
					train_metrics.update(
						episode_reward=torch.tensor([td['reward'] for td in self._tds[1:]]).sum(),
						episode_success=info['success'],
						episode_length=len(self._tds),
						episode_terminated=info['terminated'])
					if self.cfg.get('action_cost', 0): # episode_reward above is net of the cost
						train_metrics.update(episode_action_cost=ep_cost, episode_task_reward=ep_task_reward)
						if first_reward_step is not None:
							train_metrics.update(first_reward_step=first_reward_step)
					train_metrics.update(self.common_metrics())
					self.logger.log(train_metrics, 'train')
					self._ep_idx = self.buffer.add(torch.cat(self._tds))

				obs = self.env.reset()
				self._tds = [self.to_td(obs)]
				ep_cost, ep_task_reward = 0., 0.

			# Collect experience
			if self._step > self.cfg.seed_steps:
				action = self.agent.act(obs, t0=len(self._tds)==1)
			else:
				action = self.env.rand_act()
			if self._coverage:
				self._coverage.add(obs, action)
			obs, reward, done, info = self.env.step(action)
			ep_cost += info['action_cost']
			ep_task_reward += info['task_reward']
			if first_reward_step is None and info['task_reward'] > 0:
				first_reward_step = self._step
			self._tds.append(self.to_td(obs, action, reward, info['terminated']))

			# Update agent
			if self._step >= self.cfg.seed_steps:
				if self._step == self.cfg.seed_steps:
					num_updates = self.cfg.seed_steps
					print('Pretraining agent on seed data...')
				else:
					num_updates = 1
				t_upd = time()
				for i in range(num_updates):
					_train_metrics = self.agent.update(self.buffer)
					if num_updates > 1 and (i + 1) % 250 == 0: # pretraining rate, to tell slow from stuck
						torch.cuda.synchronize()
						print(f'pretrain update {i + 1}/{num_updates}  {(time() - t_upd) / (i + 1) * 1e3:.0f} ms/update avg', flush=True)
				if self._step == self.cfg.seed_steps and self.cfg.lam != 0: # gated: sampling consumes RNG
					sigma0 = self.agent.measure_sigma0(self.buffer)
					print(f'sigma0 = {sigma0:.3e}')
					train_metrics.update(sigma0=sigma0) # logged with the next train entry
				elif self._step == self.cfg.seed_steps and self._coverage and self.cfg.ens_size > 1:
					print(f'sigma0 = {measure_sigma0_keep_rng(self.agent, self.buffer):.3e}')
				train_metrics.update(_train_metrics)
				if self.cfg.lam != 0 and not getattr(self, '_sigma0_checked', False): # once: isfinite on a CUDA tensor syncs
					self._sigma0_checked = True
					if not torch.isfinite(self.agent.sigma0):
						raise RuntimeError('lam != 0 but sigma0 was never measured (resumed from a checkpoint without sigma0?); the bonus would be silently 0')

			if self._coverage and self._step > self.cfg.seed_steps and self._step % self.cfg.coverage_every == 0:
				row = dict(step=self._step, **self._coverage.metrics(self.agent))
				self._coverage.save_csv(row, self.cfg.work_dir / 'coverage.csv')
				self.logger.log_coverage(row)

			self._step += 1

		self.logger.finish(self.agent)
