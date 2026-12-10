"""Compare evaluation runs: time-averaged catalogue mean uncertainty and the paired change against a reference.

    python tools/compare.py REF RUN [RUN ...]     RUN/REF: a name in results/evals or a .trajectory.csv.gz path
    python tools/compare.py --best FILE ...       prints the name of the file with the lowest mean (model choice)
"""
import sys
from pathlib import Path

from results import pct_se, per_seed


def name(run):
    return Path(run).name.removesuffix('.trajectory.csv.gz')


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[0] == '--best':
        print(name(min(args[1:], key=lambda r: per_seed(r).mean())))
        sys.exit()
    ref = args[0]
    for run in args:
        u = per_seed(run)
        line = f'{name(run):40s} U {u.mean():8.3f} km ({len(u)} episodes)'
        if run != ref:
            d, se = pct_se(run, ref)
            line += f'   vs {name(ref)}: {d:+.1f} +/- {se:.1f} %'
        print(line)
