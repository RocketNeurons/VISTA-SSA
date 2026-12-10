"""DAgger imitation of a classical teacher (the scheduler or the rollout planner, [classical] imitation_teacher).

Iteration 0 lets the teacher act. In iteration i each decision is the teacher's with probability
beta = 1 - i / (iterations - 1) and the student's otherwise, and every visited state is labelled with the teacher's
action. The student is fitted to the data of all iterations so far: cross-entropy towards the teacher's action plus
a value regression on the discounted returns (gamma of the config), on 32-step chunks that start from the student's
recorded LSTM state. Each iteration writes model_imitation_<i>.pt, the starting point of PPO.
"""
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import classical, planner
from .config import phase_of
from .evaluate import candidate_ids
from .runtime import components, make_policy


def _collect(job):
    """Run `envs` environments for `steps` steps; label with the scheduler; save one shard."""
    cfg, weights, out, envs, steps, beta, seed, chunk, keep = (job[k] for k in
        ('cfg', 'weights', 'out', 'envs', 'steps', 'beta', 'seed', 'chunk', 'keep'))
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    phase = phase_of(cfg)
    env_cls, binding = components(phase)
    kw = dict(cfg['env']); kw.update(num_envs=envs)
    env = env_cls(**kw)
    n, k = int(kw['num_agents']), int(kw['rso_top_k'])
    ckw = {**kw, **{f'classical_{a}': b for a, b in cfg.get('classical', {}).items()}}
    opt = cfg.get('classical', {})
    rollout = opt.get('imitation_teacher', 'sched') == 'rollout'
    if rollout and envs != 1:
        raise ValueError('the rollout teacher reads the catalogue of env 0: use --envs 1')
    teachers = ([planner.rollout_from({**ckw, 'num_envs': 1}, binding, opt, phase)] if rollout else
                [classical.scheduler_from({**ckw, 'num_envs': 1}, phase, opt) for _ in range(envs)])
    policy = make_policy(cfg, env, weights, 'cpu').eval()
    obs, _ = env.reset(seed=seed)
    B, D = obs.shape
    H = int(cfg['rnn']['hidden_size']) if str(cfg['rnn'].get('hidden_size')) != 'auto' else int(cfg['policy']['hidden_size'])
    state = {'lstm_h': torch.zeros(B, H), 'lstm_c': torch.zeros(B, H), 'done': torch.zeros(B, dtype=torch.bool)}
    # Whole episodes are run; a random fraction `keep` of the time chunks is stored (all agents of the chunk).
    n_chunks = steps // chunk
    kept = np.nonzero(rng.random(n_chunks) < keep)[0]
    slot = {int(c): i for i, c in enumerate(kept)}
    O = np.empty((len(kept), chunk, B, D), np.float16); A = np.empty((len(kept), chunk, B), np.int16)
    DN = np.empty((len(kept), chunk, B), np.uint8)
    H0 = np.empty((len(kept), B, H), np.float16); C0 = np.empty_like(H0)
    # rewards, dones and values for every step (returns need the full sequence)
    R = np.empty((steps, B), np.float32); DA = np.empty((steps, B), np.uint8); V = np.empty((steps, B), np.float32)
    agree = 0
    tg = np.empty((envs, n), np.int32); ob = np.empty((envs, n), np.uint8)
    ids = np.empty((envs, n, k), np.int32)
    for t in range(steps):
        ci, ct = divmod(t, chunk)
        j = slot.get(ci) if ci < n_chunks else None
        if j is not None and ct == 0:
            H0[j] = state['lstm_h'].numpy(); C0[j] = state['lstm_c'].numpy()
        with torch.no_grad():
            logits, value = policy.forward_eval(torch.as_tensor(obs), state)
        student = torch.distributions.Categorical(logits=logits).sample().numpy()
        if phase != 'phase1':
            binding.vec_candidate_ids(env.c_envs, ids)
        if hasattr(binding, 'vec_agent_activity') and n > 1:
            binding.vec_agent_activity(env.c_envs, tg, ob)
        teacher = np.empty(B, np.int64)
        for e in range(envs):
            sl = slice(e * n, (e + 1) * n)
            eid = np.tile(np.arange(k), (n, 1)) if phase == 'phase1' else ids[e]
            if rollout:
                teacher[sl] = teachers[e].act(obs[sl], eid, env.single_action_space.n, env)
            else:
                teacher[sl] = teachers[e].act(obs[sl], eid, env.single_action_space.n,
                                              (tg[e], ob[e]) if n > 1 and hasattr(binding, 'vec_agent_activity') else None)
        agree += int((student == teacher).sum())
        act = np.where(rng.random(B) < beta, teacher, student).astype(np.int32)
        if j is not None:
            O[j, ct] = obs; A[j, ct] = teacher
            DN[j, ct] = state['done'].numpy()   # reset flag applied before this step
        V[t] = value.reshape(-1).numpy()
        obs, rew, term, trunc, _ = env.step(act)
        done = np.logical_or(term, trunc)
        R[t] = rew; DA[t] = done
        state['done'] = torch.as_tensor(done)
        for e in range(envs):
            if done[e * n]:
                teachers[e].reset()
    env.close()
    ret = _returns(R, DA, V, float(cfg['train']['gamma']))
    RT = np.stack([ret[c * chunk:(c + 1) * chunk] for c in kept]) if len(kept) else np.empty((0, chunk, B), np.float32)
    np.savez(out, obs=O, act=A, ret=RT, reset=DN, h0=H0, c0=C0)
    return dict(out=str(out), agreement=agree / (steps * B), stored=int(O.shape[0] * chunk * B))


def _returns(rew, done, val, gamma):
    ret = np.empty_like(rew)
    nxt = val[-1]
    for t in range(len(rew) - 1, -1, -1):
        nxt = rew[t] + gamma * nxt * (1 - done[t])
        ret[t] = nxt
    return ret


def _load_chunks(shards):
    """Stack stored chunks as (chunks x agents, chunk, ...) sequences with their initial LSTM states."""
    obs, act, ret, reset, h0, c0 = [], [], [], [], [], []
    for s in shards:
        d = np.load(s)
        n, T, B = d['act'].shape
        sw = lambda x: x.swapaxes(1, 2).reshape(n * B, T, *x.shape[3:])
        obs.append(sw(d['obs'])); act.append(sw(d['act'])); ret.append(sw(d['ret'])); reset.append(sw(d['reset']))
        h0.append(d['h0'].reshape(n * B, -1)); c0.append(d['c0'].reshape(n * B, -1))
    cat = np.concatenate
    return cat(obs), cat(act), cat(ret), cat(reset), cat(h0), cat(c0)


def imitate(cfg, out, iterations=6, steps=None, envs=16, workers=32, epochs=4, lr=3e-4, batch=256,
            chunk=32, keep=1.0, value_coef=0.5, device='cuda', seed=0):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    phase = phase_of(cfg)
    env_cls, _ = components(phase)
    probe = env_cls(**{**cfg['env'], 'num_envs': 1})
    policy = make_policy(cfg, probe, None, device)
    recurrent = cfg.get('rnn_name') not in (None, 'None', '')
    probe.close()
    steps = int(steps or cfg['env']['max_steps'])   # whole episodes by default
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    shards, log = [], []
    ctx = mp.get_context('spawn')
    weights = None
    for it in range(iterations):
        beta = 1.0 if it == 0 else max(0.0, 1.0 - it / max(iterations - 1, 1))
        jobs = [dict(cfg=cfg, weights=weights, out=out / f'shard_{it:02d}_{w:03d}.npz', envs=envs, steps=steps,
                     beta=beta, seed=seed * 100000 + it * 1000 + w, chunk=chunk, keep=keep) for w in range(workers)]
        t0 = time.time()
        with ctx.Pool(workers) as pool:
            res = pool.map(_collect, jobs)
        shards += [r['out'] for r in res]
        agreement = float(np.mean([r['agreement'] for r in res]))
        t1 = time.time()
        obs, act, ret, done, h0, c0 = _load_chunks(shards)
        N = len(act)
        bs = min(batch, N)
        policy.train()
        losses = []
        unlabelled = rows = 0
        for ep in range(epochs):
            perm = np.random.default_rng(seed + it * 10 + ep).permutation(N)
            for i in range(0, N - bs + 1, bs):
                idx = perm[i:i + bs]
                x = torch.as_tensor(obs[idx], device=device).float()
                if not recurrent:   # no LSTM (ablation): one row per step, as the actions
                    x = x.reshape(-1, x.shape[-1])
                state = {'lstm_h': torch.as_tensor(h0[idx], device=device).float()[None],
                         'lstm_c': torch.as_tensor(c0[idx], device=device).float()[None],
                         'done': torch.as_tensor(done[idx], device=device)}
                logits, values = policy(x, state)
                a = torch.as_tensor(act[idx], device=device).long().reshape(-1)
                # Rows whose teacher action the student's action mask hides (the scheduler leaves a sensor idle when the
                # joint assignment gives it nothing, and there is no idle action) carry no label: left out of the loss.
                ce_rows = F.cross_entropy(logits, a, reduction='none')
                labelled = logits.gather(1, a[:, None]).squeeze(1) > -1e8
                ce = (ce_rows * labelled).sum() / labelled.sum().clamp(min=1)
                unlabelled += int((~labelled).sum()); rows += int(labelled.numel())
                vl = F.mse_loss(values.reshape(-1), torch.as_tensor(ret[idx], device=device).float().reshape(-1))
                loss = ce + value_coef * vl
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                losses.append((ce.item(), vl.item()))
        weights = out / f'model_imitation_{it:02d}.pt'
        torch.save(policy.state_dict(), weights)
        ce_m, vl_m = np.mean(losses[-max(1, len(losses) // epochs):], axis=0) if losses else (np.nan, np.nan)
        row = dict(iteration=it, beta=beta, samples=int(N * chunk), new_samples=int(sum(r['stored'] for r in res)),
                   agreement_before=agreement, cross_entropy=float(ce_m), value_mse=float(vl_m),
                   unlabelled_fraction=unlabelled / max(rows, 1),
                   collect_s=t1 - t0, train_s=time.time() - t1, checkpoint=str(weights))
        log.append(row)
        (out / 'imitation_log.json').write_text(json.dumps(log, indent=2))
        print(json.dumps(row), flush=True)
        del obs, act, ret, done, h0, c0
    return log
