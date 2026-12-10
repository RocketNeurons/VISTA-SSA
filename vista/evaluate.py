"""Evaluation of a trained policy or a classical method, with CSV outputs.

Writes to the output folder: trajectory.csv (catalogue uncertainty every 30 steps), final_rso.csv (each object at
the end), episodes.csv (one row per episode) and manifest.json (configuration, checkpoint hash, timing); with
rso_every, rso_trajectory.csv (the uncertainty of every object every rso_every steps); with record_every, record.npz
(VISTA's encoder summary, recurrent state, ego-to-candidate attention of every head and the candidate tokens).
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from . import classical, planner
from .config import phase_of
from .runtime import components, make_policy


class TeammatePerturbation:
    """Degrades the teammate tokens a policy sees; the environment and the shared catalogue are unchanged.

    delay: tokens observed `delay` steps earlier. drop: each token is lost with probability `drop` per step and the
    last received copy is kept. zero: no teammate information at all.
    """

    EGO, TOKEN = 12, 7   # sizes of the ego token and of one teammate token

    def __init__(self, num_agents, delay=0, drop=0.0, zero=False, seed=0):
        self.active = num_agents > 1 and (delay > 0 or drop > 0 or zero)
        self.sl = slice(self.EGO, self.EGO + self.TOKEN * (num_agents - 1))
        self.shape = (num_agents, num_agents - 1, self.TOKEN)
        self.delay, self.drop, self.zero = int(delay), float(drop), bool(zero)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.history, self.held = [], None

    def __call__(self, obs):
        if not self.active:
            return obs
        out = obs.copy()
        if self.zero:
            out[:, self.sl] = 0.0
            return out
        self.history.append(obs[:, self.sl].reshape(self.shape).copy())
        if len(self.history) > self.delay + 1:
            self.history.pop(0)
        seen = self.history[0]   # the oldest kept: `delay` steps ago, or the first step
        if self.drop > 0:
            if self.held is None:
                self.held = seen.copy()
            keep = self.rng.random(self.shape[:2]) >= self.drop
            self.held[keep] = seen[keep]
            seen = self.held
        out[:, self.sl] = seen.reshape(obs.shape[0], -1)
        return out


def candidate_ids(binding, env, phase, n, k):
    """Catalogue index of the object behind each candidate slot (Phase I candidates keep fixed slots)."""
    if phase == 'phase1':
        return np.tile(np.arange(k), (n, 1))
    ids = np.empty((1, n, k), np.int32)
    binding.vec_candidate_ids(env.c_envs, ids)
    return ids[0]


def teammate_activity(binding, env, n):
    """Target and detection flag of every sensor at the previous step (the broadcasts the scheduler may use)."""
    if n == 1 or not hasattr(binding, 'vec_agent_activity'):
        return None
    targets, observed = np.empty((1, n), np.int32), np.empty((1, n), np.uint8)
    binding.vec_agent_activity(env.c_envs, targets, observed)
    return targets[0], observed[0]


def record(rec, policy, seen, state, ep, step, mean_u, n, k):
    """One sample per sensor: the encoder summary entering the LSTM, the LSTM state after the step, the attention
    of the ego token to every candidate in each head of the first layer, and the raw candidate tokens."""
    inner = policy.policy
    pre = inner.encode_observations(seen)           # pure function of the observation; also refreshes _tokens
    t = inner._tokens
    _, w = inner.transformer.layers[0].self_attn(t, t, t, need_weights=True, average_attn_weights=False)
    first = 1 + (n - 1 if inner.use_teammates else 0)
    start = 12 + 7 * (n - 1)
    tokens = seen[:, start:start + k * 19].reshape(n, k, 19)
    for a in range(n):
        rec['episode'].append(ep); rec['step'].append(step); rec['agent'].append(a); rec['mean_u'].append(mean_u)
        rec['pre'].append(pre[a].cpu().numpy()); rec['post'].append(state['lstm_h'][a].cpu().numpy())
        rec['attention'].append(w[a, :, 0, first:first + k].cpu().numpy())
        rec['tokens'].append(tokens[a].cpu().numpy())


def evaluate(cfg, *, checkpoint=None, method=None, episodes=1, steps=None, render=False, output='runs/eval',
             seed=42, device='cpu', deterministic=False, teammate_delay=0, teammate_drop=0.0, teammate_zero=False,
             snapshot_every=0, rso_every=0, record_every=0, render_every=1, frames=None):
    """Run `episodes` episodes from seeds seed, seed+1, ... with a policy checkpoint or a classical method
    ('sched' or 'rollout'). snapshot_every > 0 also stores the episode state every that many steps, the
    starting states of Phase II training. rso_every (a multiple of 30) stores every object's uncertainty.
    record_every > 0 records VISTA's internal states every that many steps (representation diagnostics).
    render draws one step in render_every; frames is a folder that receives every drawn frame as a PNG."""
    if episodes < 1 or (steps is not None and steps < 1):
        raise ValueError('episodes and steps must be positive')
    if rso_every % 30:
        raise ValueError('rso_every must be a multiple of 30 steps')
    if (checkpoint is None) == (method is None):
        raise ValueError('give either a checkpoint or a classical method')
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty; choose a fresh output folder')
    out.mkdir(parents=True, exist_ok=True)
    if frames:
        Path(frames).mkdir(parents=True, exist_ok=True)
        os.environ['VISTA_FRAMES'] = str(Path(frames).resolve())   # read by the window when it opens (envs/render.h)
        render = True
    phase = phase_of(cfg)
    env_cls, binding = components(phase)
    kw = dict(cfg['env'])
    horizon = int(steps if steps is not None else cfg['eval_steps'])
    # one step longer than the episode, so the final state is read before the environment resets itself
    kw.update(num_envs=1, max_steps=horizon + 1, report_interval=horizon + 1)
    env = env_cls(**kw)
    torch.set_num_threads(1)
    n, k = int(kw['num_agents']), int(kw['rso_top_k'])

    policy = None
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        policy = make_policy(cfg, env, checkpoint, device).eval()
    perturb = TeammatePerturbation(n, teammate_delay, teammate_drop, teammate_zero)
    if perturb.active and policy is None:
        raise ValueError('teammate perturbation applies to learned policies only')
    ckw = {**kw, **{f'classical_{key}': v for key, v in cfg.get('classical', {}).items()}}
    opt = cfg.get('classical', {})
    if method == 'sched':
        sched = classical.scheduler_from(ckw, phase, opt)
    elif method == 'rollout':
        sched = planner.rollout_from(ckw, binding, opt, phase)
    elif method is not None:
        raise ValueError(f'unknown classical method {method!r}; use sched or rollout')

    u = np.empty((1, int(kw['num_rso'])), np.float32)
    age = np.empty_like(u)
    snaps = None
    if snapshot_every:
        per_ep = (horizon + snapshot_every - 1) // snapshot_every
        snaps = np.lib.format.open_memmap(out / 'snapshots.npy', mode='w+', dtype=np.uint8,
                                          shape=(episodes * per_ep, binding.vec_snapshot_size(env.c_envs)))
    per_rso = None
    if rso_every:
        rso_file = (out / 'rso_trajectory.csv').open('w', newline='')
        per_rso = csv.writer(rso_file)
        per_rso.writerow(['episode', 'seed', 'step', 'rso', 'u_km'])
    rec = None
    if record_every:
        if policy is None or not hasattr(getattr(policy, 'policy', policy), 'transformer'):
            raise ValueError('record_every needs a VISTA policy with attention')
        rec = {key: [] for key in ('episode', 'step', 'agent', 'mean_u', 'pre', 'post', 'attention', 'tokens')}
    rows, decide_s, decisions, changed = [], 0.0, 0, 0
    started = time.perf_counter()
    try:
        with (out / 'trajectory.csv').open('w', newline='') as f, (out / 'final_rso.csv').open('w', newline='') as g:
            trajectory, final = csv.writer(f), csv.writer(g)
            trajectory.writerow(['episode', 'seed', 'step', 'time_s', 'mean_u_km', 'max_u_km', 'p99_u_km'])
            final.writerow(['episode', 'seed', 'rso', 'u_km', 'age_s'])
            for ep in range(episodes):
                ep_seed = seed + ep
                torch.manual_seed(ep_seed)
                obs, _ = env.reset(seed=ep_seed)
                if method:
                    sched.reset()
                if perturb.active:
                    perturb.rng = np.random.default_rng(ep_seed + 7919)
                    perturb.reset()
                state = {'lstm_h': None, 'lstm_c': None}
                for step in range(horizon + 1):
                    if step % 30 == 0 or step == horizon:
                        binding.vec_rso_state(env.c_envs, u, age)
                        trajectory.writerow([ep, ep_seed, step, step * kw['dt'], float(u.mean()),
                                             float(u.max()), float(np.percentile(u, 99))])
                        if per_rso is not None and (step % rso_every == 0 or step == horizon):
                            per_rso.writerows([ep, ep_seed, step, r, float(u[0, r])] for r in range(u.shape[1]))
                    if step == horizon:
                        break
                    if snaps is not None and step % snapshot_every == 0:
                        binding.vec_snapshot_save(env.c_envs, 0, snaps[ep * per_ep + step // snapshot_every])
                    if policy is not None:
                        with torch.no_grad():
                            seen = torch.as_tensor(perturb(obs), device=device)
                            logits, _ = policy.forward_eval(seen, state)
                            chosen = (logits.argmax(-1) if deterministic
                                      else torch.distributions.Categorical(logits=logits).sample())
                            action = chosen.cpu().numpy().astype(np.int32)
                            if rec is not None and step % record_every == 0:
                                record(rec, policy, seen, state, ep, step, float(u.mean()), n, k)
                    else:
                        t0 = time.perf_counter()
                        ids = candidate_ids(binding, env, phase, n, k)
                        if method == 'rollout':
                            action = sched.act(obs, ids, env.single_action_space.n, env)
                            changed += int(sched.last.get('chosen', 0) != 0) if hasattr(sched, 'last') else 0
                        else:
                            action = sched.act(obs, ids, env.single_action_space.n, teammate_activity(binding, env, n))
                        decide_s += time.perf_counter() - t0
                        decisions += 1
                    obs, _, _, _, _ = env.step(action)
                    if render and step % render_every == 0:
                        env.render()
                for rso in range(u.shape[1]):
                    final.writerow([ep, ep_seed, rso, float(u[0, rso]), float(age[0, rso])])
                row = {'episode': ep, 'seed': ep_seed, 'mean_u_km': float(u.mean()),
                       'max_u_km': float(u.max()), 'p99_u_km': float(np.percentile(u, 99))}
                if phase == 'phase2':
                    stats = np.zeros((1, 2), np.float32)
                    binding.vec_pointing_stats(env.c_envs, stats)
                    row.update(pointing_attempts=float(stats[0, 0]), pointing_misses=float(stats[0, 1]))
                rows.append(row)
                print(f'Episode {ep + 1}/{episodes}: mean U={u.mean():.6f} km; max U={u.max():.6f} km', flush=True)
    finally:
        env.close()
        if per_rso is not None:
            rso_file.close()
    with (out / 'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if snaps is not None:
        snaps.flush()
    if rec is not None:
        np.savez_compressed(out / 'record.npz', **{key: np.stack(v) for key, v in rec.items()})
    manifest = dict(config=cfg, seed=seed, episodes=episodes, horizon_steps=horizon,
                    method=method or 'policy', action_selection='argmax' if deterministic else 'sample',
                    teammate_perturbation=dict(delay=teammate_delay, drop=teammate_drop, zero=teammate_zero),
                    checkpoint=str(checkpoint) if checkpoint else None,
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None,
                    elapsed_seconds=time.perf_counter() - started,
                    decision_seconds_mean=decide_s / max(decisions, 1),
                    planner_changed_fraction=changed / max(decisions, 1) if method == 'rollout' else None)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return rows
