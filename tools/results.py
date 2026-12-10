"""Evaluation results behind the paper's numbers, read from results/evals.

Each evaluation run is a pair of files: <RUN>.trajectory.csv.gz (catalogue mean uncertainty every 30 steps of every
episode) and <RUN>.episodes.csv (one row per episode). Every comparison is paired: two runs are compared on the
evaluation seeds they share.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

EVALS = Path(__file__).resolve().parents[1] / 'results' / 'evals'
trapezoid = getattr(np, 'trapezoid', None) or np.trapz   # numpy 2 renamed trapz
SEEDS = ('', '-s1', '-s2')   # run-name suffixes of training seeds 0, 1 and 2


@lru_cache(maxsize=None)
def trajectory(run):
    """The run's trajectory table, or None if it does not exist. run: a name in results/evals, or the path of a
    .trajectory.csv.gz file written by scripts/evaluate.sh."""
    path = Path(run) if str(run).endswith('.trajectory.csv.gz') else EVALS / f'{run}.trajectory.csv.gz'
    return pd.read_csv(path) if path.exists() else None


def runs(prefix=''):
    """Names of the stored runs that start with prefix."""
    return sorted(p.name[:-len('.trajectory.csv.gz')] for p in EVALS.glob(f'{prefix}*.trajectory.csv.gz'))


def per_seed(run):
    """Time-averaged catalogue mean uncertainty of each evaluation episode, indexed by its seed."""
    d = trajectory(run)
    if d is None:
        return None
    return d.groupby('seed').apply(lambda g: trapezoid(g.mean_u_km, g.time_s) / (g.time_s.max() - g.time_s.min()))


def final(run):
    """Catalogue mean uncertainty of each evaluation episode at its end, indexed by its seed."""
    d = trajectory(run)
    if d is None:
        return None
    return d.sort_values('time_s').groupby('seed').mean_u_km.last()


def pct(run, ref, values=per_seed):
    """Change of run against ref in %, on the seeds both have (negative = lower uncertainty). values: per_seed
    (time-averaged) or final."""
    x, r = values(run), values(ref)
    if x is None or r is None:
        return None
    j = pd.concat([x, r], axis=1, join='inner').dropna()
    return float((j.iloc[:, 0] - j.iloc[:, 1]).mean() / j.iloc[:, 1].mean() * 100)


def pct_se(run, ref):
    """pct() with the standard error of the paired difference."""
    x, r = per_seed(run), per_seed(ref)
    if x is None or r is None:
        return None
    j = pd.concat([x, r], axis=1, join='inner').dropna()
    d = (j.iloc[:, 0] - j.iloc[:, 1]) / j.iloc[:, 1].mean() * 100
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def stat(values):
    """(mean, standard deviation or None, count) over training seeds, ignoring missing ones."""
    v = [x for x in values if x is not None]
    return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else None, len(v)) if v else None


def hours_to(run, threshold=1.0):
    """Hours until the catalogue mean uncertainty first falls below threshold after its peak, per episode
    (inf when it never does)."""
    d = trajectory(run)
    if d is None:
        return None
    out = []
    for _, g in d.groupby('seed'):
        g = g.sort_values('time_s')
        t, u = g.time_s.values / 3600.0, g.mean_u_km.values
        peak = int(np.argmax(u))
        below = np.nonzero(u[peak:] < threshold)[0]
        out.append(t[peak + below[0]] if below.size else np.inf)
    return np.array(out)
