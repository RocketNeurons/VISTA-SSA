"""Smoke test, under two minutes on one CPU core: every preset and ablation builds its environment and policy, the
policy runs on a real observation, and the scheduler runs a short episode.

    python tests/smoke.py
"""
import glob
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vista.config import load, phase_of            # noqa: E402
from vista.evaluate import evaluate                 # noqa: E402
from vista.runtime import components, make_policy   # noqa: E402

configs = sorted(glob.glob(str(ROOT / 'configs' / 'phase*.ini')) + glob.glob(str(ROOT / 'configs' / 'ablations' / '*.ini')))
for path in configs:
    cfg = load(path, ['env.num_rso=240'] if 'phase1' not in path else [])
    env_cls, _ = components(phase_of(cfg))
    env = env_cls(**{**cfg['env'], 'num_envs': 1})
    obs, _ = env.reset(seed=0)
    policy = make_policy(cfg, env).eval()
    with torch.no_grad():
        logits, value = policy.forward_eval(torch.as_tensor(obs), {'lstm_h': None, 'lstm_c': None})
    assert logits.shape == (obs.shape[0], env.single_action_space.n) and torch.isfinite(value).all(), path
    env.close()
    with tempfile.TemporaryDirectory() as out:
        rows = evaluate(cfg, method='sched', steps=10, output=out)
    print(f'ok  {Path(path).relative_to(ROOT)}  mean U after 10 steps {rows[0]["mean_u_km"]:.3f} km')
print(f'{len(configs)} configs passed')
