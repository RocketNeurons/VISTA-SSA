"""Phase III: what every sensor does at every step, and its summary for figure fig_phase3 (b) and the cooperation
numbers of the paper.

    python tools/record_p3.py record OUT.npz CONFIG N_RSO SEED EPISODES (--checkpoint FILE | --classical sched|rollout)
    python tools/record_p3.py summary RECORD_DIR      (files <method>-<objects>[-s<seed>].npz -> results/*.csv)

`record` runs the loop of vista/evaluate.py (same seeds and random numbers, so the episodes are those of the paper's
evaluation) and stores one entry per (episode, step, sensor): target (catalogue index of the chosen object), detected,
attempt (the boresight reached the estimate), feasible (candidates the sensor could observe), range_km, elev_deg and
az_deg of the estimate from the site, u_km (the object's position uncertainty), age_s, pd (detection probability shown
to the methods), miss (miss memory), t_acq_s (time to acquire) and slot (rank in the shortlist), and per episode the
seed, the final catalogue mean uncertainty and the simulator's attempt and miss counters.

`summary` writes
  results/allocation_p3.csv    objects, method, model_seed, seed (episode), sensor, type: steps (radars: the whole
                               episode; telescopes: the steps with an observable candidate), measured, missed
                               (boresight on the estimate, no detection), slewing (boresight not yet on it), t_acq_s
  results/cooperation_p3.csv   objects, method, model_seed, seed: pairs of sensors with an observable candidate summed
                               over the steps, pairs_different (pointed at different objects), effective_coverage (exp
                               of the entropy of the measurements over the objects, divided by their number),
                               objects_measured (share of the catalogue measured at least once), measurements
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('episode', 'step', 'sensor', 'target', 'detected', 'attempt', 'feasible', 'range_km', 'elev_deg', 'az_deg',
          'u_km', 'age_s', 'pd', 'miss', 't_acq_s', 'slot')
SMALL = dict(episode=np.int16, step=np.int16, sensor=np.int8, target=np.int32, detected=np.int8, attempt=np.int8,
             slot=np.int16)


def record(a):
    import torch
    from vista import classical, planner
    from vista.config import load, phase_of
    from vista.evaluate import candidate_ids, teammate_activity
    from vista.runtime import components, make_policy

    cfg = load(a.config, [f'env.num_rso={a.n_rso}'])
    phase = phase_of(cfg)
    env_cls, binding = components(phase)
    kw = dict(cfg['env'])
    horizon = int(cfg['eval_steps'])
    kw.update(num_envs=1, max_steps=horizon + 1, report_interval=horizon + 1)
    env = env_cls(**kw)
    torch.set_num_threads(1)
    n, k = int(kw['num_agents']), int(kw['rso_top_k'])
    policy = make_policy(cfg, env, a.checkpoint, 'cpu').eval() if a.checkpoint else None
    opt = cfg.get('classical', {})
    ckw = {**kw, **{f'classical_{key}': v for key, v in opt.items()}}
    sched = (classical.scheduler_from(ckw, phase, opt) if a.classical == 'sched' else
             planner.rollout_from(ckw, binding, opt, phase) if a.classical == 'rollout' else None)
    start = 12 + 7 * (n - 1)   # ego token and teammate tokens come before the candidates
    u, age = (np.empty((1, int(kw['num_rso'])), np.float32) for _ in range(2))
    cat, sat, stats = np.empty((n, 69), np.float32), np.empty((n, 12), np.float32), np.zeros((1, 2), np.float32)
    rows = {key: [] for key in FIELDS}
    eps = {key: [] for key in ('seed', 'mean_u_end', 'attempts', 'misses')}
    pole = np.array([0.0, 0.0, 1.0])
    for ep in range(a.episodes):
        ep_seed = a.seed + ep
        torch.manual_seed(ep_seed)
        obs, _ = env.reset(seed=ep_seed)
        if sched is not None:
            sched.reset()
        state = {'lstm_h': None, 'lstm_c': None}
        for step in range(horizon):
            if policy is not None:
                with torch.no_grad():
                    logits, _ = policy.forward_eval(torch.as_tensor(obs), state)
                    action = torch.distributions.Categorical(logits=logits).sample().numpy()
            else:
                ids = candidate_ids(binding, env, phase, n, k)
                extra = env if a.classical == 'rollout' else teammate_activity(binding, env, n)
                action = sched.act(obs, ids, env.single_action_space.n, extra)
            action = np.asarray(action, np.int32)
            tokens = obs[:, start:start + k * 19].reshape(n, k, 19)
            slot = np.clip(action, 0, k - 1)
            chosen = tokens[np.arange(n), slot]
            site = obs[:, :3].astype(np.float64) * kw['obs_dist_norm']
            rel = chosen[:, :3].astype(np.float64) * kw['obs_dist_norm']
            rng = np.linalg.norm(rel, axis=1)
            up = site / np.linalg.norm(site, axis=1, keepdims=True)
            east = np.cross(pole, up)
            east /= np.linalg.norm(east, axis=1, keepdims=True)
            north = np.cross(up, east)
            los = rel / np.maximum(rng, 1e-9)[:, None]
            feasible = tokens[:, :, 12].sum(1)
            obs, _, _, _, _ = env.step(action)
            targets, observed = teammate_activity(binding, env, n)
            binding.vec_catalogue(env.c_envs, np.ascontiguousarray(targets, np.int32), cat, sat)
            d = cat[:, :3].astype(np.float64) - sat[:, :3]
            on_target = (d * sat[:, 6:9]).sum(1) / np.maximum(np.linalg.norm(d, axis=1), 1e-9) >= np.cos(sat[:, 9])
            values = dict(episode=[ep] * n, step=[step] * n, sensor=range(n), target=targets, detected=observed,
                          attempt=on_target & (targets >= 0), feasible=feasible, range_km=rng,
                          elev_deg=np.degrees(np.arcsin(np.clip((los * up).sum(1), -1, 1))),
                          az_deg=np.degrees(np.arctan2((los * east).sum(1), (los * north).sum(1))) % 360.0,
                          u_km=np.expm1(chosen[:, 6:9]).sum(1) * kw['obs_u_norm'],
                          age_s=np.expm1(chosen[:, 10]) * kw['obs_age_norm'], pd=chosen[:, 13], miss=chosen[:, 16],
                          t_acq_s=np.arctanh(np.minimum(chosen[:, 17], 0.999999)) * 60.0, slot=slot)
            for key in FIELDS:
                rows[key].extend(values[key])
        binding.vec_rso_state(env.c_envs, u, age)
        binding.vec_pointing_stats(env.c_envs, stats)
        for key, v in zip(eps, (ep_seed, float(u.mean()), float(stats[0, 0]), float(stats[0, 1]))):
            eps[key].append(v)
        print(f'episode {ep} seed {ep_seed}: mean U {u.mean():.6f} km, attempts {stats[0, 0]:.0f}, misses '
              f'{stats[0, 1]:.0f}', flush=True)
    env.close()
    np.savez_compressed(a.out, **{key: np.asarray(v, SMALL.get(key, np.float32)) for key, v in rows.items()},
                        **{'ep_' + key: np.asarray(v) for key, v in eps.items()})


def summary(a):
    alloc, coop = [], []
    for path in sorted(Path(a.records).glob('*.npz')):
        method, objects, *rest = path.stem.split('-')
        tags = dict(objects=int(objects), method=method, model_seed=int(rest[0][1:]) if rest else 0)
        d = np.load(path)
        f = pd.DataFrame({key: d[key] for key in FIELDS})
        f['seed'] = d['ep_seed'][f.episode]
        f['type'] = np.where(f.sensor >= 2, 'radar', 'telescope')   # sites 0 and 1 are the telescopes
        f['missed'] = (f.attempt == 1) & (f.detected == 0)
        f['slewing'] = (f.attempt == 0) & (f.detected == 0)
        g = f[(f.type == 'radar') | (f.feasible > 0)].groupby(['seed', 'sensor', 'type'])
        alloc.append(pd.DataFrame({'steps': g.size(), 'measured': g.detected.sum(), 'missed': g.missed.sum(),
                                   'slewing': g.slewing.sum(), 't_acq_s': g.t_acq_s.mean()}).reset_index()
                     .assign(**tags))
        for seed, e in f.groupby('seed'):
            pairs = different = 0
            for _, t in e[e.feasible > 0].groupby('step').target:
                m = len(t)
                pairs += m * (m - 1) // 2
                different += m * (m - 1) // 2 - int((t.value_counts() * (t.value_counts() - 1) // 2).sum())
            c = np.bincount(e.target[e.detected == 1], minlength=tags['objects'])
            p = c[c > 0] / c.sum()
            coop.append(dict(**tags, seed=int(seed), pairs=pairs, pairs_different=different,
                             effective_coverage=float(np.exp(-(p * np.log(p)).sum()) / len(c)),
                             objects_measured=float((c > 0).mean()), measurements=int(c.sum())))
    key = ['objects', 'method', 'model_seed', 'seed']
    out = ROOT / 'results'
    pd.concat(alloc)[key + ['sensor', 'type', 'steps', 'measured', 'missed', 'slewing', 't_acq_s']].sort_values(
        key + ['sensor']).to_csv(out / 'allocation_p3.csv', index=False, float_format='%.4g')
    pd.DataFrame(coop).sort_values(key).to_csv(out / 'cooperation_p3.csv', index=False, float_format='%.5g')
    print('wrote', out / 'allocation_p3.csv', out / 'cooperation_p3.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('record')
    p.add_argument('out'); p.add_argument('config'); p.add_argument('n_rso', type=int)
    p.add_argument('seed', type=int); p.add_argument('episodes', type=int)
    p.add_argument('--checkpoint'); p.add_argument('--classical', choices=('sched', 'rollout'))
    p = sub.add_parser('summary')
    p.add_argument('records')
    args = parser.parse_args()
    {'record': record, 'summary': summary}[args.command](args)
