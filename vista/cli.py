"""The `vista` command: imitate, train and evaluate on the paper's scenarios.

    vista imitate CONFIG --out DIR             DAgger imitation of the config's classical teacher
    vista train CONFIG [--checkpoint FILE]     PPO with PufferLib, from the given weights if any
    vista eval CONFIG --checkpoint FILE        evaluate a trained policy
    vista eval CONFIG --classical sched        evaluate the scheduler (or rollout, the planner)

CONFIG is a preset name (`vista list`) or an INI file; --set section.key=value overrides any setting.
"""
import argparse
from .config import PRESETS, load

# imitation settings when neither the command line nor the config's [imitate] section gives them
IMITATE_DEFAULTS = dict(iterations=6, workers=32, envs=16, keep=1.0, epochs=4)


def main(argv=None):
    parser = argparse.ArgumentParser(description='VISTA sensor tasking: imitation, training and evaluation.')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help='List the presets')

    p = sub.add_parser('imitate', help='Imitate the classical teacher of the config (DAgger)')
    p.add_argument('config')
    p.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE')
    p.add_argument('--out', required=True, help='Output folder: data shards, one checkpoint per iteration, log')
    p.add_argument('--iterations', type=int)
    p.add_argument('--workers', type=int)
    p.add_argument('--envs', type=int, help='Environments per worker')
    p.add_argument('--steps', type=int, help='Steps per worker and iteration (default: one episode)')
    p.add_argument('--keep', type=float, help='Fraction of the 32-step chunks stored')
    p.add_argument('--epochs', type=int)
    p.add_argument('--seed', type=int, default=0)

    p = sub.add_parser('train', help='PPO training')
    p.add_argument('config')
    p.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE')
    p.add_argument('--device', choices=('cpu', 'cuda'))
    p.add_argument('--checkpoint', help='Initial weights, usually the last imitation checkpoint')
    p.add_argument('--stop-epoch', type=int, help='Stop at this epoch, keeping the learning-rate schedule of '
                                                  'total_timesteps (default: stop_epoch of the config, if any)')

    p = sub.add_parser('eval', help='Evaluate a policy or a classical method')
    p.add_argument('config')
    p.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    method = p.add_mutually_exclusive_group(required=True)
    method.add_argument('--checkpoint', help='Policy weights')
    method.add_argument('--classical', choices=('sched', 'rollout'), help='Scheduler or rollout planner')
    p.add_argument('--episodes', type=int, default=1)
    p.add_argument('--seed', type=int, default=42, help='Seed of the first episode; the others follow')
    p.add_argument('--steps', type=int, help='Episode length (default: eval_steps of the config)')
    p.add_argument('--output', default='runs/eval')
    p.add_argument('--deterministic', action='store_true', help='Take the most likely action instead of sampling')
    p.add_argument('--render', action='store_true', help='Draw the episode in a window')
    p.add_argument('--render-every', type=int, default=1, help='Draw one step in N')
    p.add_argument('--frames', help='Folder for the drawn frames as PNG files (implies --render)')
    p.add_argument('--teammate-delay', type=int, default=0, help='Teammate tokens from this many steps earlier')
    p.add_argument('--teammate-drop', type=float, default=0.0, help='Chance per step that a teammate token is lost')
    p.add_argument('--teammate-zero', action='store_true', help='Remove all teammate information')
    p.add_argument('--snapshot-every', type=int, default=0,
                   help='Store the episode state every N steps (the starting states of Phase II training)')
    p.add_argument('--rso-every', type=int, default=0,
                   help='Store the uncertainty of every object every N steps (a multiple of 30)')
    p.add_argument('--record-every', type=int, default=0,
                   help="Record VISTA's internal states every N steps (representation diagnostics)")

    args = parser.parse_args(argv)
    if args.command == 'list':
        print('\n'.join(PRESETS))
        return
    cfg = load(args.config, args.set)
    if args.command == 'imitate':
        from .imitate import imitate
        settings = {**IMITATE_DEFAULTS, **cfg.get('imitate', {})}
        pick = lambda name: getattr(args, name) if getattr(args, name) is not None else settings[name]
        imitate(cfg, args.out, iterations=int(pick('iterations')), steps=args.steps, envs=int(pick('envs')),
                workers=int(pick('workers')), epochs=int(pick('epochs')), keep=float(pick('keep')), seed=args.seed)
    elif args.command == 'eval':
        from .evaluate import evaluate
        evaluate(cfg, checkpoint=args.checkpoint, method=args.classical, episodes=args.episodes, steps=args.steps,
                 render=args.render, output=args.output, seed=args.seed, device=args.device,
                 deterministic=args.deterministic, teammate_delay=args.teammate_delay,
                 teammate_drop=args.teammate_drop, teammate_zero=args.teammate_zero,
                 snapshot_every=args.snapshot_every, rso_every=args.rso_every,
                 record_every=args.record_every, render_every=args.render_every, frames=args.frames)
    else:
        from .runtime import register
        register()
        from pufferlib import pufferl
        if args.device:
            cfg['train']['device'] = args.device
        cfg['load_model_path'] = args.checkpoint
        kwargs = {}
        stop = args.stop_epoch if args.stop_epoch is not None else cfg.get('stop_epoch')
        if stop:
            kwargs['early_stop_fn'] = lambda logs, stop=int(stop): logs.get('epoch', 0) >= stop
        pufferl.train(env_name=cfg['env_name'], args=cfg, **kwargs)
