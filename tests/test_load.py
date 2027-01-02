import pytest
import torch

from common.layers import _dynamics_to_ensemble
from helpers import ACT, make_agent, make_cfg


def stock_state_dict(model):
	"""The state dict stock TD-MPC2 would save for a model with ens_size=1: one plain dynamics MLP."""
	prefix = '_dynamics.params.'
	out = {}
	for k, v in model.state_dict().items():
		if not k.startswith(prefix):
			out[k] = v
		elif '__' not in k: # drop the TensorDict metadata and the head dimension
			out['_dynamics.' + k[len(prefix):]] = v[0]
	return out


def old_api_state_dict(model):
	"""As stock_state_dict, with the Q-function keys of the published (pre torch.compile) checkpoints."""
	names = ['weight', 'bias', 'ln.weight', 'ln.bias']
	out = {}
	for k, v in stock_state_dict(model).items():
		for new, old in (('_Qs.params.', '_Qs.params.'), ('_target_Qs_params.', '_target_Qs.params.')):
			if k.startswith(new) and '__' not in k:
				layer, name = k[len(new):].split('.', 1)
				out[f'{old}{4*int(layer) + names.index(name)}'] = v
		if 'Qs' not in k and not k.startswith('log_std'):
			out[k] = v
	return out


@pytest.mark.parametrize('convert', [lambda m: m.state_dict(), stock_state_dict, old_api_state_dict])
def test_load_checkpoint_formats(convert):
	cfg = make_cfg(ens_size=1)
	saved, agent = make_agent(cfg, seed=0).model, make_agent(cfg, seed=1)
	# give Q non-zero weights in the output layer (zero at init), so a missed key would show
	with torch.no_grad():
		for p in saved._Qs.params.values(True, True):
			p.add_(0.01)
		saved.soft_update_target_Q()
	z, a = torch.rand(16, cfg.latent_dim), torch.rand(16, ACT)
	assert not torch.equal(agent.model.next(z, a, None), saved.next(z, a, None))
	agent.load({'model': convert(saved)})
	torch.testing.assert_close(agent.model.next(z, a, None), saved.next(z, a, None), rtol=0, atol=0)
	for target in (False, True):
		torch.testing.assert_close(agent.model.Q(z, a, None, return_type='all', target=target),
								   saved.Q(z, a, None, return_type='all', target=target), rtol=0, atol=0)


def test_single_model_into_ensemble_raises():
	ckpt = stock_state_dict(make_agent(make_cfg(ens_size=1)).model)
	with pytest.raises(ValueError, match='ens_size=5'):
		make_agent(make_cfg(ens_size=5)).load({'model': ckpt})


def test_ensemble_checkpoint_of_newer_tensordict_is_not_converted():
	# newer torch/tensordict versions save extra _dynamics.module.* keys and no TensorDict metadata
	state = make_agent(make_cfg(ens_size=5)).model.state_dict()
	ckpt = {k: v for k, v in state.items() if '__' not in k}
	ckpt['_dynamics.module.0.weight'] = torch.empty(0)
	assert _dynamics_to_ensemble(ckpt, ckpt) is ckpt
