import torch
from torch import nn


class BonusNorm(nn.Module):
	"""
	Running normalizer of the epistemic bonus for bonus_norm in {peak, std} (bonus = lam * sigma / denominator()).

	Tracks an EMA (bonus_ema) of the per-batch mean of sigma and of sigma^2, from the first update on.
	- peak: denominator = largest EMA mean seen since start(), so the bonus can fall as disagreement falls
	  (dividing by a moving mean would cancel it).
	- std: denominator = running std of sigma, no mean subtraction.
	All state is on device and updated without host syncs.
	"""

	def __init__(self, cfg, device=None):
		super().__init__()
		self.mode, self.decay = cfg.bonus_norm, cfg.get('bonus_ema', 0.99)
		assert self.mode in ('peak', 'std'), self.mode
		self.ema = nn.Buffer(torch.zeros((), device=device))
		self.sq = nn.Buffer(torch.zeros((), device=device))
		self.peak = nn.Buffer(torch.zeros((), device=device))
		self.n = nn.Buffer(torch.zeros((), dtype=torch.long, device=device))
		self.active = False  # python flag: the bonus is on (set by start(), restored in agent.load)

	@torch.no_grad()
	def update(self, sigma):
		"""sigma: per-sample disagreement of one batch."""
		m, s = sigma.mean(), (sigma ** 2).mean()
		first = self.n == 0
		self.ema.copy_(torch.where(first, m, self.decay * self.ema + (1 - self.decay) * m))
		self.sq.copy_(torch.where(first, s, self.decay * self.sq + (1 - self.decay) * s))
		self.n.add_(1)
		if self.active:
			self.peak.copy_(torch.maximum(self.peak, self.ema))

	@torch.no_grad()
	def start(self):
		"""Switch the bonus on (after the seed-step pretraining): the peak starts at the current EMA."""
		self.active = True
		self.peak.copy_(self.ema)
		return self.denominator()

	def denominator(self):
		if self.mode == 'peak':
			return self.peak.clamp(min=1e-8)
		return (self.sq - self.ema ** 2).clamp(min=0).sqrt().clamp(min=1e-8)
