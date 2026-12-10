"""Writes the paper's settings table from the presets, so the paper and the code read the same numbers:
    python tools/settings_table.py [--params]     (--params also counts the trainable parameters; needs the build)
Output: results/tables/experiment_reproducibility.tex.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vista.config import load  # noqa: E402

PHASES = ['phase1', 'phase2', 'phase3']


def cfg(name):
    return load(str(ROOT / 'configs' / f'{name}.ini'))


def mnum(x, digits=3):
    """A number as LaTeX math content (no dollars): thousands separators, small or large floats as a x 10^b."""
    x = float(x)
    if x == int(x) and abs(x) < 1e7:
        return f'{int(x):,}'.replace(',', '{,}')
    if x != 0 and (abs(x) < 1e-2 or abs(x) >= 1e5):
        m, e = f'{x:.{digits - 1}e}'.split('e')
        return f'{float(m):g}\\times10^{{{int(e)}}}'
    return f'{x:.{digits}g}'


def num(x, digits=3):
    return f'${mnum(x, digits)}$'


def uni(e, lo, hi, unit=''):
    a, b = float(e[lo]), float(e[hi])
    return (num(a) if a == b else f'$\\mathcal{{U}}[{mnum(a)}, {mnum(b)}]$') + unit


def on(e, key):
    return bool(int(e.get(key, 0) or 0))


def env_rows(c):
    """(section, setting, [value per phase]) from the VISTA preset of each phase (the flat LSTM shares the scenario)."""
    E = [c[f'{p}_vista']['env'] for p in PHASES]
    rows = []

    def row(section, name, f):
        rows.append((section, name, [f(e, p) for e, p in zip(E, PHASES)]))

    def sensors(e, p):
        n = int(e['num_agents'])
        if p == 'phase1':
            return f"1 ground sensor at {num(e['ground_lat_deg'])}$^\\circ$ latitude and longitude"
        if not on(e, 'ground_sensor'):
            planes = int(e['num_orbits'])
            return f'{n} space-based telescopes in {planes} orbital planes'
        mods = [int(e.get(f'sensor_{i}_modality', 0)) for i in range(n)]
        sites = {(float(e[f'sensor_{i}_lat_deg']), float(e[f'sensor_{i}_lon_deg'])) for i in range(n)}
        span = max(max(abs(a), abs(b)) for a, b in sites)
        return (f'{mods.count(0)} telescopes and {mods.count(1)} radars at {len(sites)} ground sites, '
                f'$\\pm{num(span)}^\\circ$ latitude and longitude')

    row('Scenario', 'Sensors', sensors)
    row('Scenario', 'Catalogue objects', lambda e, p: '240 to 1{,}920' if p == 'phase3' else num(e['num_rso']))
    row('Scenario', 'Candidates $K$', lambda e, p: num(e['rso_top_k']) + (', plus a hold action' if p == 'phase1' else ''))
    row('Scenario', 'Training / evaluation episode', lambda e, p: f"{float(e['max_steps']) * float(e['dt']) / 3600:.3g}~h / "
        f"{float(c[f'{p}_vista']['eval_steps']) * float(e['dt']) / 3600:.3g}~h")
    # evaluation protocol of scripts/evaluate.sh (REPRODUCE.md): held-out and tuning episodes per phase
    episodes = {'phase1': '100 / 48', 'phase2': '48 / 16', 'phase3': '48 / 48'}
    row('Scenario', 'Evaluation / tuning episodes', lambda e, p: episodes[p])
    row('RSO population', 'Semimajor axis', lambda e, p: uni(e, 'rso_a_min', 'rso_a_max', '~km'))
    row('RSO population', 'Eccentricity', lambda e, p: uni(e, 'rso_e_min', 'rso_e_max'))
    row('RSO population', 'Inclination / RAAN', lambda e, p: (
        f"planes through the band of $\\pm${num(e['rso_dome_radius_deg'])}$^\\circ$ swept by the sites"
        if int(e.get('rso_dome_mode', 0) or 0) == 2 else
        uni(e, 'rso_inc_min', 'rso_inc_max', '$^\\circ$') + ' / ' +
        (uni(e, 'rso_raan_min', 'rso_raan_max', '$^\\circ$') if 'rso_raan_min' in e else '$\\mathcal{U}[0, 360)^\\circ$')))
    row('RSO population', 'Diameter', lambda e, p: uni(e, 'rso_size_min', 'rso_size_max', '~m')
        + (' (log-uniform)' if on(e, 'rso_size_log') else ''))
    row('RSO population', 'Initial $\\sigma_R/\\sigma_T/\\sigma_N$', lambda e, p: ' / '.join(
        uni(e, f'u_init_{x}', f'u_init_{x}_max') for x in 'rtn') + '~km')
    row('RSO population', 'Initial $\\sigma_v$ / age', lambda e, p: uni(e, 'sigma_vel_init', 'sigma_vel_init_max', '~km/s')
        + ' / ' + uni(e, 'age_init', 'age_init_max', '~s'))
    row('Sensing', 'FoV half-angle', lambda e, p: f"{num(e['fov_deg'])}$^\\circ$" + (
        f" (radar {num(e['radar_fov_deg'])}$^\\circ$)" if p == 'phase3' else ''))
    row('Sensing', 'Maximum slew rate', lambda e, p: f"{num(e['max_slew_rate_deg'])}$^\\circ$/s" + (
        f" (radar {num(e['radar_max_slew_rate_deg'])}$^\\circ$/s)" if p == 'phase3' else ''))
    row('Sensing', 'Range gate / elevation mask', lambda e, p: (
        f"{num(e['max_obs_range'])}~km" if on(e, 'enable_range_mask') else 'none') + ' / ' + (
        f"{num(e['min_elevation_deg'])}$^\\circ$" if float(e.get('min_elevation_deg', 0) or 0) > 0 else 'none'))
    row('Sensing', 'Measurement noise', lambda e, p: (
        f"position {num(e['ekf_meas_sigma'])}~km" if p == 'phase1' else
        f"angles {num(e['angle_sigma_arcsec'])}~arcsec" + (
            f"; radar {num(float(e['radar_range_sigma_km']) * 1000)}~m, {num(e['radar_angle_sigma_deg'])}$^\\circ$"
            if p == 'phase3' else '')))
    row('Sensing', 'Pointing', lambda e, p: 'true object' if p == 'phase1' else 'catalogue estimate, misses')
    row('Sensing', 'Quality weights (range / angle / size)', lambda e, p: ' / '.join(
        num(e[f'quality_{x}_weight']) for x in ('dist', 'angle', 'size')) if p == 'phase1' else '-')
    # ground sites turn with the Earth and see by night; Phase I is the fixed site of the first study
    row('Sensing', 'Earth rotation / lighting', lambda e, p: ('yes' if p == 'phase3' else 'no') + ' / ' + (
        f"Sun below {num(e['sun_max_elev_deg'])}$^\\circ$, sunlit, magnitude {num(e['optical_mag_limit'])}, "
        f"albedo {num(e['rso_albedo'])}" if p == 'phase3' else 'no'))
    return rows


def net_rows(c, params):
    rows = []
    for pol, label in (('vista', 'VISTA'), ('lstm', 'Flat LSTM')):
        vals = []
        for p in PHASES:
            k = c[f'{p}_{pol}']
            pc, e = k['policy'], k['env']
            if pol == 'vista':
                d = int(pc['d_model'])
                v = (f"width {d}, {pc['nhead']} heads, {pc['transformer_num_layers']} layer, FF {4 * d}; "
                     f"LSTM {pc['hidden_size']}; pointer")
            else:
                n = int(e['num_agents'])
                obs = 12 + 7 * (n - 1) + 19 * int(e['rso_top_k'])
                h = int(pc['hidden_size'])
                v = f"MLP {obs}$\\to${h}$\\to${h}; LSTM {h}; categorical"
            if params:
                v += f'; {fmt_params(k)} parameters'
            vals.append(v)
        rows.append(('Networks', label, vals))
    return rows


def train_rows(c):
    items = [
        ('Imitation teacher', lambda k: {'sched': 'scheduler', 'rollout': 'rollout planner'}[
            k.get('classical', {}).get('imitation_teacher', 'sched')]),
        ('DAgger iterations / episodes', lambda k: f"{k['imitate']['iterations']} / "
            f"{int(k['imitate']['workers']) * int(k['imitate']['envs'])} per iteration"
            + (f", half kept" if float(k['imitate']['keep']) == 0.5 else '')),
        ('Optimizer', lambda k: str(k['train'].get('optimizer', 'adam')).capitalize()),
        ('Learning rate', lambda k: num(k['train']['learning_rate']) + (', cosine' if k['train'].get('anneal_lr') else '')),
        ('$\\gamma$ / $\\lambda$', lambda k: f"{num(k['train']['gamma'])} / {num(k['train']['gae_lambda'])}"),
        ('Entropy / clip', lambda k: f"{num(k['train']['ent_coef'])} / {num(k['train']['clip_coef'])}"),
        ('Value coef. / grad. norm', lambda k: f"{num(k['train']['vf_coef'])} / {num(k['train']['max_grad_norm'])}"),
        ('Minibatch / BPTT', lambda k: f"{num(k['train']['minibatch_size'])} / {num(k['train']['bptt_horizon'])}"),
        ('Environments', lambda k: f"${k['vec']['num_envs']}\\times{k['env']['num_envs']}$"),
        ('PPO steps', lambda k: f"{budget(k) / 1e6:.1f}~M"),
    ]
    rows = []
    for pol, label in (('vista', 'VISTA'), ('lstm', 'flat LSTM')):
        rows += [(f'Training, {label}', name, [f(c[f'{p}_{pol}']) for p in PHASES]) for name, f in items]
    return rows


def budget(k):
    t, v, e = k['train'], k['vec'], k['env']
    steps = k.get('stop_epoch')
    batch = int(v['num_envs']) * int(e['num_envs']) * int(e['num_agents']) * int(t['bptt_horizon'])
    return steps * batch if steps else int(t['total_timesteps'])


def fmt_params(k):
    from vista.runtime import components, make_policy
    from vista.config import phase_of
    env_cls, _ = components(phase_of(k))
    env = env_cls(**{**k['env'], 'num_envs': 1})
    n = sum(p.numel() for p in make_policy(k, env, None, 'cpu').parameters())
    env.close()
    return num(n)


def shared(c):
    """Settings equal in every scenario, stated once in the caption."""
    E = [c[f'{p}_vista']['env'] for p in PHASES]
    dt, sa = {num(e['dt']) for e in E}, {num(e['ekf_sigma_a']) for e in E}
    assert len(dt) == 1 and len(sa) == 1, 'decision interval or process noise differs between scenarios'
    return f'In every scenario, decisions are taken every {dt.pop()}~s and the process noise is {sa.pop()}~km/s$^2$. '


def latex(rows, common=''):
    out = ['% written by tools/settings_table.py from the presets; do not edit by hand',
           '\\begin{table*}[p]', '\\centering',
           '\\caption{Settings of every experiment, generated from the released presets (configs/). '
           + common + '$\\mathcal{U}$ denotes a uniform distribution.}',
           '\\label{tab:experiment-reproducibility}', '\\footnotesize', '\\setlength{\\tabcolsep}{3pt}',
           '\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.19\\textwidth}'
           + '>{\\raggedright\\arraybackslash}p{0.255\\textwidth}' * 3 + '@{}}',
           '\\toprule', '\\textbf{Setting} & \\textbf{Phase I} & \\textbf{Phase II} & \\textbf{Phase III} \\\\']
    section = None
    for sec, name, vals in rows:
        if sec != section:
            out += ['\\midrule', f'\\multicolumn{{4}}{{@{{}}l}}{{\\bfseries {sec}}} \\\\']
            section = sec
        # adjacent inline math ('$6$' + '$^\\circ$') would read as '$$' (display math): merge it into one group
        out.append((' & '.join([name] + vals) + ' \\\\').replace('$$', ''))
    out += ['\\bottomrule', '\\end{tabular}', '\\end{table*}', '']
    return '\n'.join(out)


def main():
    params = '--params' in sys.argv
    c = {f'{p}_{pol}': cfg(f'{p}_{pol}') for p in PHASES for pol in ('vista', 'lstm')}
    rows = env_rows(c) + net_rows(c, params) + train_rows(c)
    out = ROOT / 'results' / 'tables' / 'experiment_reproducibility.tex'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(latex(rows, shared(c)))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
