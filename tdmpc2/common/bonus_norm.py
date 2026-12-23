import torch
from torch import nn


class BonusNorm(nn.Module):
	"""
	Running normalizer of the epistemic bonus for bonus_norm in {peak, std} (bonus = lam * sigma / denominator()).

	Tracks an EMA (bonus_ema) of the per-batch mean of sigma and of sigma^2, from the first update on.
	- peak: denominator = largest EMA mean seen since start(), so the bonus can fall as disagreement falls
	  (dividing by a moving mean would cancel it). The EMA lags sudden jumps, so the denominator is at least the
	  current batch mean: the batch-mean bonus never exceeds lam. A single noisy batch does not raise the peak.
	  bonus_peak_halflife > 0 lets the peak decay (halving every that many updates, never below the EMA), so a
	  temporary spike cannot mute the bonus for good; 0 = never decays.
	- std: denominator = running std of sigma, no mean subtraction. Ablation only: mean / std does not change when
	  sigma shrinks everywhere, so the bonus never fades, and lam is not comparable with peak or sigma0.
	All state is on device and updated without host syncs.
	"""

	def __init__(self, cfg, device=None):
		super().__init__()
		self.mode, self.decay = cfg.bonus_norm, cfg.get('bonus_ema', 0.99)
		assert self.mode in ('peak', 'std'), self.mode
		halflife = cfg.get('bonus_peak_halflife', 0)
		self.peak_decay = 0.5 ** (1 / halflife) if halflife > 0 else 1.
		self.ema = nn.Buffer(torch.zeros((), device=device))
		self.sq = nn.Buffer(torch.zeros((), device=device))
		self.peak = nn.Buffer(torch.zeros((), device=device))
		self.last = nn.Buffer(torch.zeros((), device=device)) # mean sigma of the current batch
		self.n = nn.Buffer(torch.zeros((), dtype=torch.long, device=device))
		self.active = False  # python flag: the bonus is on (set by start(), restored in agent.load)

	@torch.no_grad()
	def update(self, sigma):
		"""sigma: per-sample disagreement of one batch."""
		m, s = sigma.mean(), (sigma ** 2).mean()
		first = self.n == 0
		self.ema.copy_(torch.where(first, m, self.decay * self.ema + (1 - self.decay) * m))
		self.sq.copy_(torch.where(first, s, self.decay * self.sq + (1 - self.decay) * s))
		self.last.copy_(m)
		self.n.add_(1)
		if self.active:
			self.peak.copy_(torch.maximum(self.peak_decay * self.peak, self.ema))

	@torch.no_grad()
	def start(self):
		"""Switch the bonus on (after the seed-step pretraining): the peak starts at the current EMA."""
		self.active = True
		self.peak.copy_(self.ema)
		return self.denominator()

	def denominator(self):
		if self.mode == 'peak':
			return torch.maximum(self.peak, self.last).clamp(min=1e-8)
		return (self.sq - self.ema ** 2).clamp(min=0).sqrt().clamp(min=1e-8)
