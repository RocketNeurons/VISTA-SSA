"""Hyperparameter sweep with PufferLib's Protein, trials recorded locally in OUT/trials.jsonl.

    python scripts/sweep.py CONFIG OUT [--max-runs 40] [--checkpoint imitation.pt] [--set section.key=value ...]

The search space is the [sweep] section of the config; the first trial uses the config's own values. Each trial
records its settings, cost, steps, status and checkpoint folder. The paper's sweeps start every trial from the
imitation model (--checkpoint) and score a trial by evaluating its final model on tuning episodes
(--eval-episodes N --eval-seed 62000), because a long episode reports the training metric too rarely.
--schedule-timesteps keeps the learning-rate schedule of that many steps and stops each trial at its sampled budget.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import random
import time
from collections import deque
from copy import deepcopy

import numpy as np
import torch

from vista.config import load
from vista.runtime import register


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('out')
    ap.add_argument('--max-runs', type=int, default=40)
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--checkpoint', default=None, help='Start every trial from these weights (e.g. the imitation checkpoint)')
    ap.add_argument('--schedule-timesteps', type=float, default=None,
                    help='Keep the LR schedule of this many steps (the swept setting) and stop each trial at its '
                         'sampled budget train.total_timesteps, as the paper runs were stopped partway')
    ap.add_argument('--eval-episodes', type=int, default=0)
    ap.add_argument('--eval-seed', type=int, default=62000)
    ap.add_argument('--eval-steps', type=int, default=None)
    ap.add_argument('--eval-cpus', default=None, help='Comma-separated cores for the evaluation processes')
    a = ap.parse_args()

    register()
    import pufferlib.sweep
    from pufferlib import pufferl

    os.makedirs(a.out, exist_ok=True)
    args = load(a.config, a.set)
    args.update(wandb=False, neptune=False, no_model_upload=True)
    if a.checkpoint:
        args['load_model_path'] = a.checkpoint
    args['train']['data_dir'] = os.path.join(a.out, 'experiments')
    sweep_cfg = deepcopy(args['sweep'])
    method = sweep_cfg.pop('method')
    sweep = getattr(pufferlib.sweep, method)(sweep_cfg)
    target_key = f'environment/{args["sweep"]["metric"]}'
    points = args['sweep']['downsample']
    buffer = deque(maxlen=30)

    budget = {'steps': None, 'log_from': 0}
    captured = []

    def stop_if_perf_below(logs):
        # Own copy of the logs, with the trainer's rule (keep logs after min(20 % of the run, 100M) steps)
        # applied to the trial budget rather than to the longer schedule length.
        if target_key in logs and logs.get('agent_steps', 0) > budget['log_from']:
            captured.append(dict(logs))
        if pufferl.stop_if_loss_nan(logs):
            logs['is_loss_nan'] = True
            return True
        if budget['steps'] is not None and logs.get('agent_steps', 0) >= budget['steps']:
            logs['is_loss_nan'] = False
            budget['hit'] = True
            return True
        if a.eval_episodes or method != 'Protein' or 'uptime' not in logs or target_key not in logs:
            return False
        value, cost = logs[target_key], logs['uptime']
        buffer.append(value)
        logs['early_stop_threshold'] = max(sweep.get_early_stop_threshold(cost), -5)
        if sweep.should_stop(max(np.mean(buffer), value), cost):
            logs['is_loss_nan'] = False
            return True
        return False

    def eval_score(trial, pt):
        """Mean time-averaged U of the checkpoint over the tuning episodes (one process per episode)."""
        cpus = (a.eval_cpus or '').split(',')
        env_sets = [x for x in a.set if x.startswith('env.') and not x.startswith('env.num_envs')]
        procs, outs = [], []
        for j in range(a.eval_episodes):
            out = os.path.abspath(os.path.join(a.out, 'evals', f'trial{trial:03d}', f'ep{j:02d}'))
            cmd = [sys.executable, '-m', 'vista', 'eval', a.config, '--checkpoint', pt, '--episodes', '1',
                   '--seed', str(a.eval_seed + j), '--output', os.path.join(out, 'eval')]
            if a.eval_steps:
                cmd += ['--steps', str(a.eval_steps)]
            for x in env_sets:
                cmd += ['--set', x]
            if cpus[0]:
                cmd = ['taskset', '-c', cpus[j % len(cpus)]] + cmd
            os.makedirs(out, exist_ok=True)
            procs.append(subprocess.Popen(cmd, stdout=open(os.path.join(out, 'stdout.log'), 'w'),
                                          stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}))
            outs.append(out)
        for p in procs:
            p.wait()
        vals = []
        for out in outs:
            fs = glob.glob(os.path.join(out, 'eval', 'trajectory.csv'))
            if not fs:
                continue
            d = np.genfromtxt(fs[0], delimiter=',', names=True)
            t, u = np.atleast_1d(d['time_s']), np.atleast_1d(d['mean_u_km'])
            if len(t) > 1:
                vals.append(float(np.trapz(u, t) / (t[-1] - t[0])))
        return (float(np.mean(vals)) if len(vals) == a.eval_episodes else None), vals

    log_path = os.path.join(a.out, 'trials.jsonl')
    for i in range(a.max_runs):
        seed = time.time_ns() & 0xFFFFFFFF
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if i > 0:
            sweep.suggest(args)
        before = set(os.listdir(args['train']['data_dir'])) if os.path.isdir(args['train']['data_dir']) else set()
        started = time.time()
        buffer.clear()
        total = args['train']['total_timesteps']
        captured.clear()
        budget['hit'] = False
        budget['log_from'] = min(0.2 * total, 100_000_000)
        if a.schedule_timesteps:
            budget['steps'] = total
            args['train']['total_timesteps'] = int(max(a.schedule_timesteps, total))
        all_logs = pufferl.train(args['env_name'], args=args, early_stop_fn=stop_if_perf_below)
        args['train']['total_timesteps'] = total
        if a.schedule_timesteps:
            all_logs = captured
        all_logs = [e for e in all_logs if target_key in e]
        after = set(os.listdir(args['train']['data_dir'])) if os.path.isdir(args['train']['data_dir']) else set()
        record = dict(trial=i, numpy_seed=seed, wall_s=time.time() - started, checkpoint=a.checkpoint,
                      schedule_timesteps=a.schedule_timesteps,
                      train={k: v for k, v in args['train'].items() if isinstance(v, (int, float, str, bool))},
                      env={k: v for k, v in args['env'].items() if isinstance(v, (int, float, str, bool))},
                      outputs=sorted(after - before))
        pts = [o for o in record['outputs'] if o.endswith('.pt')]
        if a.eval_episodes:
            nan_end = bool(all_logs and all_logs[-1].get('is_loss_nan', False)) or not pts
            score, vals = (None, []) if nan_end else eval_score(i, os.path.join(args['train']['data_dir'], pts[-1]))
            if score is None or not np.isfinite(score):
                sweep.observe(args, 0, 0, is_failure=True)
                record.update(status='failed' if not nan_end else 'nan', eval_scores=vals)
            else:
                cost = time.time() - started
                sweep.observe(args, score, cost)
                record.update(status='complete', final_metric=score, final_steps=int(total), eval_scores=vals,
                              eval_seed=a.eval_seed, eval_steps=a.eval_steps, cost_s=cost,
                              train_metric_last=(float(all_logs[-1][target_key]) if all_logs else None))
        elif not all_logs:
            sweep.observe(args, 0, 0, is_failure=True)
            record.update(status='failed')
        else:
            scores = pufferl.downsample([l[target_key] for l in all_logs], points)
            costs = pufferl.downsample([l['uptime'] for l in all_logs], points)
            steps = pufferl.downsample([l['agent_steps'] for l in all_logs], points)
            nan_end = all_logs[-1].get('is_loss_nan', False)
            done = budget.get('hit') or all_logs[-1].get('agent_steps', 0) >= total
            record.update(status='nan' if nan_end else ('complete' if done else 'early_stopped'),
                          final_metric=float(all_logs[-1][target_key]), final_steps=int(all_logs[-1]['agent_steps']),
                          scores=[float(x) for x in scores], costs=[float(x) for x in costs], steps=[int(x) for x in steps])
            if nan_end:
                s, c = scores.pop(), costs.pop()
                args['train']['total_timesteps'] = steps.pop()
                sweep.observe(args, s, c, is_failure=True)
            for s, c, t in zip(scores, costs, steps):
                args['train']['total_timesteps'] = t
                sweep.observe(args, s, c)
            args['train']['total_timesteps'] = total
        with open(log_path, 'a') as f:
            f.write(json.dumps(record) + '\n')
        print(f'trial {i}: {record["status"]} {record.get("final_metric")}', flush=True)


if __name__ == '__main__':
    main()
