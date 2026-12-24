"""
Diagnostic: is sigma large where the dynamics model is wrong? Measured on the episode that just ended, before it
enters the replay buffer, so the model has not been trained on it.
"""
import torch


def _rank(x):
	return x.argsort().argsort().float()


@torch.no_grad()
def heldout_metrics(agent, episode):
	"""
	One-step prediction error in latent space on a finished episode (trainer format: each row holds an observation
	and the action that led to it, so the first action is NaN).
	heldout_error: mean over steps of the RMS difference between the ensemble mean and the encoded next observation
	(same units as sigma). For ens_size > 1 also heldout_sigma (mean) and heldout_corr, their Spearman correlation.
	Restores the RNG state (the pixel encoder applies random shifts), so training is as without it.
	"""
	devices = [agent.device] if agent.device.type == 'cuda' else []
	with torch.random.fork_rng(devices=devices):
		z = agent.model.encode(episode['obs'].to(agent.device), None)
		z_all = agent.model.next_all(z[:-1], episode['action'][1:].to(agent.device), None)
	error = (z_all.mean(0) - z[1:]).pow(2).mean(-1).sqrt()
	out = {'heldout_error': error.mean()}
	if len(z_all) > 1:
		sigma = agent.model.ens_sigma(z_all).squeeze(-1)
		out['heldout_sigma'] = sigma.mean()
		out['heldout_corr'] = torch.corrcoef(torch.stack([_rank(sigma), _rank(error)]))[0, 1]
	return out
