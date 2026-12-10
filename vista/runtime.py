"""Environment and policy factories, and the hook that lets PufferLib's trainer find them."""
import importlib
import sys
import types
from . import policies

ENVIRONMENTS = {'phase1': 'OrbitalEyesSandbox', 'phase2': 'OrbitalEyes'}


def components(phase):
    """Environment class and native binding of a phase (Phase III runs on the phase2 simulator)."""
    module = importlib.import_module(f'vista.envs.{phase}.environment')
    binding = importlib.import_module(f'vista.envs.{phase}.binding')
    return getattr(module, ENVIRONMENTS[phase]), binding


def env_creator(name):
    return components(name.split('_')[0])[0]


def register():
    """Expose this package to PufferLib as pufferlib.environments.vista for the current process."""
    plugin = types.ModuleType('pufferlib.environments.vista')
    plugin.env_creator = env_creator
    plugin.torch = types.SimpleNamespace(**{name: getattr(policies, name) for name in dir(policies)
                                            if name.startswith('OrbitalEyes')})
    sys.modules[plugin.__name__] = plugin


def make_policy(cfg, env, checkpoint=None, device='cpu'):
    """The policy of a config, with the weights of a checkpoint if given."""
    import torch
    register()
    module = sys.modules['pufferlib.environments.vista'].torch
    policy = getattr(module, cfg['policy_name'])(env, **cfg['policy'])
    if cfg['rnn_name']:
        policy = getattr(module, cfg['rnn_name'])(env, policy, **cfg['rnn'])
    if checkpoint:
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        policy.load_state_dict({k.removeprefix('module.'): v for k, v in weights.items()}, strict=True)
    return policy.to(device)
