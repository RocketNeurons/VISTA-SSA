"""Does VISTA's Phase I state still register a change of orbital geometry? From the recorded states in
results/record_p1 (8 episodes per scenario and training seed), a linear classifier tells the in-distribution episodes
from the 150 deg inclination band (and, as a non-geometric shift, from 120 objects). Cross-validated by episode, so
the classifier is always scored on episodes it has not seen. Both scenarios have the same catalogue uncertainty hour
by hour, so the classifier cannot read the scenario from the uncertainty level.

    python tools/geometry_probe.py      (needs scikit-learn)

Writes results/diagnostics_p1/geometry_probe.csv: shift, state (input = mean candidate token, encoder, recurrent),
model_seed, hour (all, 0 ... 5), balanced accuracy (0.5 = no difference).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / 'results' / 'record_p1'
OUT = ROOT / 'results' / 'diagnostics_p1' / 'geometry_probe.csv'
DT = 5.0
STATES = {'input': 'tokens', 'encoder': 'pre', 'recurrent': 'post'}


def load(scenario, seed):
    r = np.load(RECORDS / f'{scenario}-vista-s{seed}.npz')
    x = {s: (r[k].mean(axis=1) if k == 'tokens' else r[k]) for s, k in STATES.items()}
    return x, r['episode'], r['step'] * DT / 3600


def probe(ref, shifted, state):
    """Out-of-episode predictions of a linear classifier, ref = 0 and shifted = 1."""
    (xa, ga, ha), (xb, gb, hb) = ref, shifted
    x, y = np.concatenate([xa[state], xb[state]]), np.r_[np.zeros(len(ga)), np.ones(len(gb))]
    groups, hours = np.concatenate([ga, gb]), np.concatenate([ha, hb])
    pred = np.zeros_like(y)
    for train, test in GroupKFold(n_splits=8).split(x, y, groups):   # one episode of each scenario held out per fold
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(x[train], y[train])
        pred[test] = model.predict(x[test])
    return y, pred, hours


def main():
    rows = []
    for shift in ('inclination_150', 'catalogue_120'):
        for seed in (0, 1, 2):
            ref, shifted = load('id', seed), load(shift, seed)
            for state in STATES:
                y, pred, hours = probe(ref, shifted, state)
                rows.append(dict(shift=shift, state=state, model_seed=seed, hour='all',
                                 accuracy=balanced_accuracy_score(y, pred)))
                for h in range(6):
                    m = (hours >= h) & (hours < h + 1)
                    rows.append(dict(shift=shift, state=state, model_seed=seed, hour=str(h),
                                     accuracy=balanced_accuracy_score(y[m], pred[m])))
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False, float_format='%.4f')
    print(d[d.hour == 'all'].groupby(['shift', 'state']).accuracy.mean().round(3))


if __name__ == '__main__':
    main()
