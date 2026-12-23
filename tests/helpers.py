"""Helpers to run the real TDMPC2._update on CPU with a tiny config (TDMPC2.__init__ asserts CUDA)."""
import torch
from omegaconf import OmegaConf
from torch import nn

from common import math as tmath
from common.bonus_norm import BonusNorm
from common.scale import RunningScale
from common.world_model import WorldModel
from tdmpc2 import TDMPC2

B, OBS, ACT = 16, 7, 3


def make_cfg(**overrides):
	cfg = OmegaConf.create(dict(
		multitask=False, episodic=False, obs='state', obs_shape={'state': [OBS]}, action_dim=ACT,
		task_dim=0, latent_dim=32, mlp_dim=64, enc_dim=64, num_enc_layers=2, simnorm_dim=8,
		num_q=3, num_bins=21, vmin=-10, vmax=10, dropout=0.01, horizon=3, rho=0.5, batch_size=B,
		lr=3e-4, enc_lr_scale=0.3, grad_clip_norm=20, tau=0.01, log_std_min=-10, log_std_max=2,
		entropy_coef=1e-4, consistency_coef=20, reward_coef=0.1, value_coef=0.1, termination_coef=1,
		discount_denom=5, discount_min=0.95, discount_max=0.995, episode_length=100, compile=False,
		iterations=6, lam=0.0, ens_size=1,
		mpc=True, num_samples=64, num_elites=8, num_pi_trajs=4, min_std=0.05, max_std=2, temperature=0.5,
	))
	cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
	return OmegaConf.merge(cfg, overrides)


def make_agent(cfg, seed=0):
	"""A TDMPC2 on CPU, built without __init__ (which needs CUDA) but with the same optimizer groups."""
	torch.manual_seed(seed)
	agent = TDMPC2.__new__(TDMPC2)
	nn.Module.__init__(agent)
	agent.cfg = cfg
	agent.device = torch.device('cpu')
	agent.model = WorldModel(cfg)
	m = agent.model
	agent.optim = torch.optim.Adam([
		{'params': m._encoder.parameters(), 'lr': cfg.lr * cfg.enc_lr_scale},
		{'params': m._dynamics.parameters()},
		{'params': m._reward.parameters()},
		{'params': m._Qs.parameters()},
	], lr=cfg.lr)
	agent.pi_optim = torch.optim.Adam(m._pi.parameters(), lr=cfg.lr, eps=1e-5)
	m.eval()
	agent.scale = RunningScale.__new__(RunningScale)
	nn.Module.__init__(agent.scale)
	agent.scale.cfg = cfg
	agent.scale.value = nn.Buffer(torch.ones(1))
	agent.scale._percentiles = nn.Buffer(torch.tensor([5., 95.]))
	agent.discount = agent._get_discount(cfg.episode_length)
	agent._prev_mean = nn.Buffer(torch.zeros(cfg.horizon, cfg.action_dim))
	agent.sigma0 = nn.Buffer(torch.full((), float('inf')))
	agent.bonus_norm = BonusNorm(cfg) if cfg.get('bonus_norm', 'sigma0') != 'sigma0' else None
	return agent


def make_batch(cfg, seed=123):
	g = torch.Generator().manual_seed(seed)
	obs = torch.randn(cfg.horizon + 1, B, OBS, generator=g)
	action = torch.rand(cfg.horizon, B, ACT, generator=g) * 2 - 1
	reward = torch.randn(cfg.horizon, B, 1, generator=g)
	terminated = torch.zeros(cfg.horizon, B, 1)
	return obs, action, reward, terminated
