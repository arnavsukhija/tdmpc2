"""
Diagnostic: is the latent in use, or has it collapsed to (almost) the same point for every observation? sigma and the
prediction error live in latent space, so both shrink with it; dividing by the latent std removes that scale.
"""
import torch


@torch.no_grad()
def latent_metrics(agent, buffer):
	"""
	Measured on one replay batch of N = horizon*batch_size encoded observations.
	std: std of each latent dimension over the batch, averaged over dimensions.
	eff_dim: participation ratio (sum of eigenvalues)^2 / (sum of squared eigenvalues) of the latent covariance: k if the
	variance is spread evenly over k directions. It ignores scale, so read it together with std (0 if std is 0).
	error: one-step prediction error, the mean RMS difference between the ensemble mean and the encoded next observation
	(as heldout_error, but on data the model is trained on). error_rel = error / std.
	For ens_size > 1 also sigma (mean) and sigma_rel = sigma / std.
	With pixels, the encoder's random shifts are part of both std and error.
	Restores the RNG state (sampling and random shifts), so training is as without it.
	"""
	devices = [agent.device] if agent.device.type == 'cuda' else []
	with torch.random.fork_rng(devices=devices):
		obs, action, *_ = buffer.sample()
		z = agent.model.encode(obs, None)
	z_all = agent.model.next_all(z[:-1], action, None)
	x = z[:-1].flatten(0, 1).double()
	x = x - x.mean(0)
	std = x.pow(2).mean(0).sqrt().mean()
	cov = x.T @ x / len(x)
	tiny = torch.finfo(torch.double).tiny
	error = (z_all.mean(0) - z[1:]).pow(2).mean(-1).sqrt().mean()
	out = {'std': std, 'eff_dim': cov.trace()**2 / cov.pow(2).sum().clamp(min=tiny),
		'error': error, 'error_rel': error / std.clamp(min=1e-12)}
	if len(z_all) > 1:
		sigma = agent.model.ens_sigma(z_all).mean()
		out.update(sigma=sigma, sigma_rel=sigma / std.clamp(min=1e-12))
	return {k: v.item() for k, v in out.items()}
