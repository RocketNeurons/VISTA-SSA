"""VISTA's representation and attention diagnostics in Phase I, from the recorded states in results/record_p1
(vista eval --record-every 20, model of training seed 0, 8 episodes per scenario):

    python tools/diagnostics.py      (needs umap-learn and scipy)

Writes results/diagnostics_p1/:
  umap.csv          one row per sample: scenario, episode, time_h, mean_u_km, encoder_1/2 and recurrent_1/2 (one
                    joint UMAP fit over the three scenarios per state)
  associations.csv  scenario, head, feature, rho: Spearman correlation between a head's attention to a candidate and
                    the candidate's feature (point-biserial for the binary "selectable" flag)
  projection.csv    state, scenario, share of samples whose 15 nearest neighbours change from a same-scenario to an
                    other-scenario majority in the projection (intrusion rate)
"""
import configparser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr, spearmanr
from sklearn.neighbors import NearestNeighbors
import umap

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / 'results' / 'record_p1'
OUT = ROOT / 'results' / 'diagnostics_p1'
SCENARIOS = ('id', 'catalogue_120', 'inclination_150')
FEATURES = ('uncertainty', 'age', 'visibility', 'quality', 'slew', 'relative_speed')
DT = 5.0


def candidate_features(tokens, env):
    """Physical candidate features from the Phase I candidate tokens (the inverse of their scaling)."""
    inv = lambda tok, norm: norm * np.expm1(np.arctanh(np.clip(tok, -0.999999, 0.999999)))
    u = sum(inv(tokens[..., i], env['obs_u_norm']) for i in (6, 7, 8))
    vel = np.arctanh(np.clip(tokens[..., 3:6], -0.999999, 0.999999)) * env['obs_vel_norm']
    return {'uncertainty': u, 'age': inv(tokens[..., 10], env['obs_age_norm']), 'visibility': tokens[..., 12],
            'quality': tokens[..., 13], 'slew': 60.0 * np.arctanh(np.clip(tokens[..., 17], 0, 0.999999)),
            'relative_speed': np.linalg.norm(vel, axis=-1)}


def intrusion(latent, projected, labels, k=15):
    """Share of samples whose neighbours switch from a same-scenario majority to an other-scenario majority, with
    the other-scenario share rising by more than 0.25 (the check described in the experimental setup)."""
    def other_share(x):
        idx = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)[:, 1:]
        return (labels[idx] != labels[:, None]).mean(axis=1)
    before, after = other_share(latent), other_share(projected)
    return (before < 0.5) & (after >= 0.5) & (after - before > 0.25)


def main():
    cfg = configparser.ConfigParser(inline_comment_prefixes=(';', '#'))
    cfg.read(ROOT / 'configs' / 'phase1_vista.ini')
    env = {k: float(cfg['env'][k]) for k in ('obs_u_norm', 'obs_vel_norm', 'obs_age_norm')}
    recs = {s: np.load(RECORDS / f'{s}-vista-s0.npz') for s in SCENARIOS}
    OUT.mkdir(parents=True, exist_ok=True)

    samples = pd.concat([pd.DataFrame({'scenario': s, 'episode': r['episode'], 'time_h': r['step'] * DT / 3600,
                                       'mean_u_km': r['mean_u']}) for s, r in recs.items()], ignore_index=True)
    labels = samples.scenario.to_numpy()
    projection = []
    for state, key in (('encoder', 'pre'), ('recurrent', 'post')):
        latent = np.concatenate([recs[s][key] for s in SCENARIOS])
        xy = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(latent)
        samples[f'{state}_1'], samples[f'{state}_2'] = xy[:, 0], xy[:, 1]
        moved = intrusion(latent, xy, labels)
        for s in SCENARIOS:
            projection.append({'state': state, 'scenario': s, 'intrusion': float(moved[labels == s].mean())})
    samples.to_csv(OUT / 'umap.csv', index=False, float_format='%.5g')
    pd.DataFrame(projection).to_csv(OUT / 'projection.csv', index=False, float_format='%.4f')

    rows = []
    for s, r in recs.items():
        feats = candidate_features(r['tokens'], env)
        for head in range(r['attention'].shape[1]):
            w = r['attention'][:, head, :].ravel()
            for f in FEATURES:
                v = feats[f].ravel()
                ok = np.isfinite(v) & np.isfinite(w)
                if f == 'visibility':
                    rho = pointbiserialr(v[ok] > 0.5, w[ok]).statistic if np.unique(v[ok] > 0.5).size > 1 else np.nan
                else:
                    rho = spearmanr(v[ok], w[ok]).statistic
                rows.append({'scenario': s, 'head': head + 1, 'feature': f, 'rho': rho})
    pd.DataFrame(rows).to_csv(OUT / 'associations.csv', index=False, float_format='%.4f')
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
