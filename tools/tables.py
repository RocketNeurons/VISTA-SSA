"""Writes the result tables from results/: python tools/tables.py [OUT_DIR] (default results/tables).

The paper's tables (main_results, training_route, timing) and the Phase III tables behind figure fig_phase3
(phase3_curve, ablations, alerts, teammates, catalogue_delay, catalogue_delay_trained), the supplementary numbers
the paper points to. Unless a table says otherwise, every number is a
change of the time-averaged catalogue mean uncertainty in %, paired over the evaluation seeds, then the mean and
standard deviation over training seeds 0-2 (run suffixes '', -s1, -s2). Negative is better.
"""
import sys
from pathlib import Path

import pandas as pd

from results import SEEDS, final, pct, pct_se, per_seed, stat

ROOT = Path(__file__).resolve().parents[1]


def tx(s, percent=True):
    """A stat() as LaTeX: $mean\\pm sd$\\%."""
    if s is None:
        return '--'
    return f'${s[0]:+.1f}' + (f'\\pm{s[1]:.1f}' if s[1] is not None else '') + '$' + ('\\%' if percent else '')


def table(label, caption, columns, header, rows, colsep='3pt', place='!t'):
    """A table with the paper's layout. header: the column titles row; rows: LaTeX rows or '\\midrule'."""
    return '\n'.join([f'\\begin{{table}}[{place}]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
                      '\\footnotesize', f'\\setlength{{\\tabcolsep}}{{{colsep}}}', f'\\begin{{tabular}}{{{columns}}}',
                      '\\toprule', header, '\\midrule', *rows, '\\bottomrule', '\\end{tabular}', '\\end{table}', ''])


def main_results():
    """The reference scenario of every phase: each method's time-averaged catalogue mean uncertainty (learned policies:
    mean and sd of the per-seed means over three training seeds) and the change of the learned policies against the
    stronger classical method of that scenario (paired %, mean and sd over training seeds)."""
    scenarios = [('I', '1 ground sensor', '30', 'SCHED-p1', 'REF-p1-rollout', [f'P1SEED-{{p}}-s{i}' for i in range(3)]),
                 ('II', '12 space telescopes', '20,000', 'REF-p2v5-sched', 'REF-p2v6-rollout',
                  ['P2FINAL-{p}', 'P2SEED-{p}-s1', 'P2SEED-{p}-s2'])]
    scenarios += [('III' if n == 240 else '', '4 ground sites' if n == 240 else '', f'{n:,}', f'SCHEDR-{n}', f'ROLLR3-{n}',
                   [f'R{n}{s}-{{p}}' for s in SEEDS]) for n in (240, 480, 960, 1920)]
    rows = []
    for phase, sensors, objects, sched, roll, learned in scenarios:
        if rows and phase:
            rows.append('\\midrule')
        for measure, values in (('Time-avg.', per_seed), ('Final', final)):
            km = {sched: values(sched).mean(), roll: values(roll).mean()}
            ref = min(km, key=km.get)   # the stronger classical method for this measure
            d = 3 if km[sched] < 1 else 2   # decimals: three below 1 km
            cells = [f'{km[sched]:.{d}f}', f'{km[roll]:.{d}f}']
            for p in ('lstm', 'vista'):
                v = stat([values(x.format(p=p)).mean() for x in learned])
                cells.append(f'${v[0]:.{d}f}\\pm{v[1]:.{d}f}$' if p == 'lstm' else
                             f'$\\mathbf{{{v[0]:.{d}f}}}\\pm{v[1]:.{d}f}$')
            for p in ('lstm', 'vista'):
                cells.append(tx(stat([pct(x.format(p=p), ref, values) for x in learned]), False))
            first = measure == 'Time-avg.'
            rows.append(f'{phase if first else ""} & {sensors if first else ""} & {objects if first else ""} & {measure} & '
                        + ' & '.join(cells) + ' \\\\')
    t = table('tab:main-results',
              'Reference results of the three phases: catalogue mean uncertainty of each method, averaged over the '
              'episode and at its end, and the change of the learned policies against the stronger classical method '
              'for each measure. Learned policies: mean and standard deviation over three training seeds.',
              '@{}lllrrrrrrr@{}',
              '\\textbf{Phase} & \\textbf{Sensors} & \\textbf{Objects} & & \\multicolumn{4}{c}{\\textbf{Mean uncertainty (km)}} & '
              '\\multicolumn{2}{c}{\\textbf{Against best classical (\\%)}} \\\\\n\\cmidrule(lr){5-8}\\cmidrule(l){9-10}\n'
              '& & & & Scheduler & Planner & Flat LSTM & VISTA & Flat LSTM & VISTA \\\\', rows)
    return t.replace('\\begin{table}[!t]', '\\begin{table*}[!t]').replace('\\end{table}', '\\end{table*}')


def phase3_curve():
    """VISTA, the flat LSTM and the planner against the scheduler for 240 to 1,920 objects."""
    rows = []
    for n in (240, 480, 960, 1920):
        sched = f'SCHEDR-{n}'
        km = per_seed(sched).mean()
        vista = stat([pct(f'R{n}{s}-vista', sched) for s in SEEDS])
        flat = stat([pct(f'R{n}{s}-lstm', sched) for s in SEEDS])
        gap = stat([pct(f'R{n}{s}-vista', f'R{n}{s}-lstm') for s in SEEDS])
        rows.append(f"{n:,}".ljust(5) + f" & {km:.1f}~km & ${pct(f'ROLLR3-{n}', sched):+.1f}$ & "
                    f"{tx(vista, False)} & {tx(flat, False)} & {tx(gap, False)} \\\\")
    return table('tab:phase3-curve', 'Phase III: change of the time-averaged catalogue mean uncertainty against the '
                 'scheduler, mean and\nstandard deviation over three training seeds, in per cent.', '@{}rrrrrr@{}',
                 '\\textbf{Objects} & \\textbf{Scheduler} & \\textbf{Planner} & \\textbf{VISTA} & \\textbf{Flat LSTM} & '
                 '\\shortstack[r]{\\textbf{VISTA}\\\\\\textbf{vs flat}} \\\\', rows, '2.5pt')


def ablations(n=1920):
    """One VISTA component changed at a time (runs A<n>[-s<k>]-<variant>)."""
    variants = [('categorical', 'Categorical head instead of the pointer'),
                ('pool', 'Mean pooling instead of attention'), ('nolstm', 'No LSTM'),
                ('noteam', 'No teammate tokens'), ('retr_random', 'Random shortlist of observable objects')]
    sched = f'SCHEDR-{n}'
    vista = [f'R{n}{s}-vista' for s in SEEDS]
    rows = [f"VISTA & {tx(stat([pct(r, sched) for r in vista]))} & -- \\\\",
            f"Flat LSTM & {tx(stat([pct(f'R{n}{s}-lstm', sched) for s in SEEDS]))} & "
            f"{tx(stat([pct(f'R{n}{s}-lstm', v) for s, v in zip(SEEDS, vista)]))} \\\\", '\\midrule']
    for key, label in variants:
        runs = [f'A{n}{s}-{key}' for s in SEEDS]
        rows.append(f"{label} & {tx(stat([pct(r, sched) for r in runs]))} & "
                    f"{tx(stat([pct(r, v) for r, v in zip(runs, vista)]))} \\\\")
    return table('tab:ablations', f'Phase III ablations at {n:,} objects: change of the time-averaged catalogue mean '
                 'uncertainty, mean and standard deviation over 3 training seeds.', '@{}lrr@{}',
                 '\\textbf{Model} & \\textbf{vs scheduler} & \\textbf{vs VISTA} \\\\', rows)


def alerts():
    """Regional degradation alerts: VISTA with and without the LSTM, for three discount factors, against the
    scheduler that ignores the alerts (SCHEDA0) and the one that keeps them (SCHEDAA)."""
    floor, ceil = 'SCHEDA0-1920', 'SCHEDAA-1920'
    rows = [f"Scheduler keeping them & {tx(stat([pct(ceil, floor)]))} & -- & -- \\\\"]
    for g, pattern in (('65', 'AL1920{s}-{p}'), ('75', 'ALG75-1920{s}-{p}'), ('85', 'ALG85-1920{s}-{p}')):
        v = [pattern.format(s=s, p='vista') for s in SEEDS]
        n = [pattern.format(s=s, p='nolstm') for s in SEEDS]
        rows.append(f"VISTA, gamma 0.{g} & {tx(stat([pct(r, floor) for r in v]))} & "
                    f"{tx(stat([pct(r, ceil) for r in v]))} & -- \\\\")
        rows.append(f"No LSTM, gamma 0.{g} & {tx(stat([pct(r, floor) for r in n]))} & "
                    f"{tx(stat([pct(r, ceil) for r in n]))} & {tx(stat([pct(b, a) for a, b in zip(v, n)]))} \\\\")
    return table('tab:alerts', 'Phase III, 1,920 objects, with regional degradation alerts that each site sees for one '
                 'step. Change of the time-averaged catalogue mean uncertainty against the scheduler that ignores the '
                 'alerts and against the scheduler that keeps them, mean and standard deviation over three training '
                 'seeds.', '@{}lrrr@{}',
                 '\\textbf{Model} & \\textbf{vs ignoring} & \\textbf{vs keeping} & \\textbf{vs VISTA} \\\\', rows)


def teammates(n=1920):
    """The seed-0 VISTA model with its teammate tokens degraded at evaluation (runs TM<n>-<test>)."""
    tests = [('delay1', 'Delayed 1 step (5 s)'), ('delay6', 'Delayed 6 steps (30 s)'),
             ('delay12', 'Delayed 12 steps (1 min)'), ('delay60', 'Delayed 60 steps (5 min)'),
             ('drop25', 'Lost in 25\\% of steps'), ('drop50', 'Lost in 50\\% of steps'),
             ('drop100', 'Frozen at the first step'), ('zero', 'Removed (zeros)')]
    one = lambda c: '--' if c is None else ('$0.0$\\%' if abs(c[0]) < 0.05 else f'${c[0]:+.1f}$\\%')
    base, sched = f'R{n}-vista', f'SCHEDR-{n}'
    rows = [f'As trained & {one(pct_se(base, sched))} & -- \\\\']
    rows += [f'{label} & {one(pct_se(f"TM{n}-{k}", sched))} & {one(pct_se(f"TM{n}-{k}", base))} \\\\'
             for k, label in tests]
    rows += ['\\midrule', f'Trained without teammate tokens & {one(pct_se(f"A{n}-noteam", sched))} & '
             f'{one(pct_se(f"A{n}-noteam", base))} \\\\']
    return table('tab:teammates', f'Phase III, {n:,} objects: the VISTA model with its teammate information delayed, '
                 'lost or removed at evaluation. Change of the time-averaged catalogue mean uncertainty.', '@{}lrr@{}',
                 '\\textbf{Teammate tokens} & \\textbf{vs scheduler} & \\textbf{vs VISTA} \\\\', rows)


def catalogue_delay():
    """Catalogue shared between the sites only every Y steps: the scheduler ignoring and using its teammates'
    broadcasts, and the learned policies (trained with the instant catalogue) against the stronger of the two."""
    rows = []
    for y, label in ((0, 'At once'), (12, '1 min'), (60, '5 min'), (180, '15 min'), (720, '1 h')):
        name = lambda pol, s: f'R1920{s}-{pol}' if y == 0 else f'CAT{y}-1920{s}-{pol}'
        ignoring = 'SCHEDR-1920' if y == 0 else f'CAT{y}-1920-sched'
        using = 'SCHEDR-1920' if y == 0 else f'CATTM{y}-1920-sched'
        a, b = per_seed(ignoring).mean(), per_seed(using).mean()
        ref = using if b <= a else ignoring
        rows.append(f"{label} & {a:.1f} & {b:.1f} & {tx(stat([pct(name('vista', s), ref) for s in SEEDS]))} & "
                    f"{tx(stat([pct(name('lstm', s), ref) for s in SEEDS]))} & "
                    f"{tx(stat([pct(name('vista', s), name('lstm', s)) for s in SEEDS]))} \\\\")
    return table('tab:catalogue-delay', 'Phase III, 1,920 objects, with the catalogue shared between the sites only at '
                 'intervals. Mean uncertainty of the scheduler that ignores and that uses its teammates\' detection '
                 'broadcasts, and change of the time-averaged catalogue mean uncertainty of the learned policies '
                 'against the stronger of the two at the same interval, mean and standard deviation over three '
                 'training seeds.', '@{}lrrrrr@{}',
                 ' & \\multicolumn{2}{c}{\\textbf{Scheduler (km)}} & & & \\\\\n'
                 '\\textbf{Shared} & \\textbf{ignoring} & \\textbf{using} & \\textbf{VISTA} & \\textbf{Flat LSTM} & '
                 '\\shortstack[r]{\\textbf{VISTA}\\\\\\textbf{vs flat}} \\\\', rows, '2.5pt')


def catalogue_delay_trained():
    """Policies trained with the catalogue shared every 15 min (runs D180at<E>-1920[-s<k>]-<policy>), evaluated with
    the interval E, against the scheduler that uses the broadcasts."""
    rows = []
    for e, label in ((0, 'At once'), (60, '5 min'), (180, '15 min'), (720, '1 h')):
        sched = 'SCHEDR-1920' if e == 0 else f'CATTM{e}-1920-sched'
        name = lambda pol, s: f'D180at{e}-1920{s}-{pol}'
        cells = [stat([pct(name(p, s), sched) for s in SEEDS]) for p in ('vista', 'lstm', 'nolstm')]
        cells.append(stat([pct(name('vista', s), name('lstm', s)) for s in SEEDS]))
        rows.append(f"{label} & " + ' & '.join(tx(c) for c in cells) + ' \\\\')
    return table('tab:catalogue-delay-trained', 'Phase III, 1,920 objects, policies trained with the catalogue shared '
                 'every 15~min and evaluated with the interval of the first column. Change of the time-averaged '
                 'catalogue mean uncertainty against the scheduler that uses its teammates\' detection broadcasts, with '
                 'the same interval, mean and standard deviation over three training seeds.', '@{}lrrrr@{}',
                 '\\textbf{Shared} & \\textbf{VISTA} & \\textbf{Flat LSTM} & \\textbf{No LSTM} & '
                 '\\textbf{VISTA vs flat} \\\\', rows)


def timing():
    """Median time per decision of the whole sensor team (results/timing.csv)."""
    d = pd.read_csv(ROOT / 'results' / 'timing.csv')
    d = d[(d.tag != 'smoke') & ~((d.tag == 'phase2') & (d.objects == 2000))]   # the 2,000-object case is not in the paper
    methods = ['vista', 'lstm', 'sched', 'rollout', 'simulator_step']
    rows = []
    for (tag, n), g in d.groupby(['tag', 'objects'], sort=True):
        ms = [g[g.method == m].ms_median.iloc[0] for m in methods]
        cells = [f'{x:.2f}' if x < 10 else f'{x:.0f}' for x in ms]
        phase = {'phase1': 'I', 'phase2': 'II', 'phase3': 'III'}[tag]
        rows.append(f"{phase} & {int(g.sensors.iloc[0])} & {int(n):,}".replace(',', '{,}') + ' & '
                    + ' & '.join(cells) + ' \\\\')
    out = table('tab:timing', 'Time per decision of the whole sensor team in milliseconds, median over the timed '
                'steps, one CPU core per method (Intel Xeon 6767P). The 95th percentile is within 17\\% of the median for '
                'the four methods. The simulator step, shown for reference, includes ranking the whole catalogue for '
                'the shortlists that every method uses.', '@{}lrrrrrrr@{}',
                'Phase & Sensors & Objects & VISTA & \\shortstack[r]{Flat\\\\LSTM} & Scheduler & Planner & '
                '\\shortstack[r]{Simulator\\\\step} \\\\', rows, '2.3pt')
    return out.replace('[!t]', '[t]', 1)



def training_route():
    """Phase I: VISTA and the flat LSTM after each training route, against their imitation teacher, the scheduler, on
    the 100 evaluation episodes (runs P1SCR1X / P1SCR / P1DAG / P1SEED-<policy>-s<seed>)."""
    routes = (('PPO from scratch', 'P1SCR1X'), ('PPO from scratch, $3\\times$ steps', 'P1SCR'),
              ('DAgger only', 'P1DAG'), ('DAgger, then PPO', 'P1SEED'))
    rows = []
    for name, run in routes:
        cells = [tx(stat([pct(f'{run}-{pol}-s{s}', 'SCHED-p1') for s in (0, 1, 2)]), False)
                 for pol in ('vista', 'lstm')]
        rows.append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
    return table('tab:training-route',
                 'Phase I training routes: change of the time-averaged mean uncertainty against the scheduler, the '
                 'imitation teacher, mean and standard deviation over three seeds, in per cent.',
                 '@{}lrr@{}', '\\textbf{Training route} & \\textbf{VISTA} & \\textbf{Flat LSTM} \\\\', rows,
                 place='!h')

TABLES = dict(main_results=main_results, training_route=training_route, timing=timing, phase3_curve=phase3_curve,
              ablations=ablations, alerts=alerts, teammates=teammates, catalogue_delay=catalogue_delay,
              catalogue_delay_trained=catalogue_delay_trained)

if __name__ == '__main__':
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results' / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    for name, make in TABLES.items():
        source = 'results/timing.csv' if name == 'timing' else 'results/evals'
        (out / f'{name}.tex').write_text(f'% written by tools/tables.py ({name}) from {source}; do not edit by hand\n'
                                         + make())
        print(f'wrote {out / name}.tex')
