"""Tables and summary for the v2-SUB1 comparison (written by experiments/run_v2_sub1.py).

Reads results/v2_sub1/runs/ and writes into results/v2_sub1/:
  table_dev_42_44.csv, table_heldout_55_64.csv, table_gaussian_mnist.csv  (pooled per experiment)
  per_seed.csv                (every run)
  false_alarms.csv            (every false alarm, split into stable regime / late detection)
  cost.csv                    (from bench.json, if present)
  summary.md

Run:  python -m experiments.analyze_v2_sub1
"""

import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / 'results' / 'v2_sub1'
RUNS = OUT / 'runs'
MODELS = ('pearson', 'sub1_f2', 'sub1_f1', 'sub')
LABEL = {'pearson': 'Pearson (paper thresholds)', 'sub1_f2': 'v2-SUB1, factor 2 (main)',
         'sub1_f1': 'v2-SUB1, factor 1', 'sub': 'v2-SUB (reference)'}
GROUPS = (('dev_42_44', 'dev', ('T1', 'T2', 'T3'), 'T1-T3, development seeds 42-44 (pooled)'),
          ('heldout_55_64', 'heldout_55_64', ('T1', 'T2', 'T3'), 'T1-T3, new held-out seeds 55-64 (pooled)'),
          ('gaussian_mnist', 'dev', ('gaussian', 'mnist_A', 'mnist_B'), 'Gaussian and MNIST, original streams'))
COLUMNS = ['experiment', 'model', 'runs', 'det', 'changes', 'mean_delay', 'fa', 'fa_stable', 'fa_late',
           'disc', 'disc_total', 'ret', 'ret_total', 'correct_assign', 'detected']


def load(folder, exp):
    """{model: [runs]} for one experiment of one run folder."""
    src = 'mnist' if exp.startswith('mnist') else exp
    out = {}
    for path in sorted((RUNS / folder / src).glob('*.json')):
        model = path.stem.rsplit('_seed', 1)[0]
        out.setdefault(model, []).extend(
            r for r in json.loads(path.read_text(encoding='utf-8')) if r['experiment'] == exp)
    for runs in out.values():
        runs.sort(key=lambda r: r['config']['seed'])
    return out


def false_alarms(run):
    """Every false alarm with its kind (stable regime or late detection), score and threshold."""
    m, cps = run['metrics'], list(run['config']['true_cps'])
    alarms = sorted([a for _, a in m['matches']] + list(m['false_alarms']))
    info = {a['time']: a for a in run['alarms']}
    bad = {ep['start'] for ep in m['episodes'][1:] if ep['alarm'] is None or not ep['correct']}
    rows = []
    for fa in m['false_alarms']:
        a = info.get(fa + 1, {})
        before = [c for c in cps if c <= fa]
        if not before:
            stable, kind = True, 'stable regime (first episode)'
        else:
            c = before[-1]
            earlier = [x for x in alarms if c <= x < fa]
            stable = bool(earlier)
            kind = (f'stable regime (change at {c} already alarmed at {earlier[0]})' if stable
                    else f'late detection ({fa - c} after the change at {c})')
        later = [c for c in cps if c > fa][:2]
        rows.append(dict(model=run['model'], experiment=run['experiment'], seed=run['config']['seed'],
                         time=fa, regime=a.get('regime'), score=a.get('score'),
                         threshold=a.get('threshold'), factor=a.get('factor'),
                         steps_since_resume=a.get('steps_since_resume'), stable=stable, kind=kind,
                         cascade='yes' if any(c in bad for c in later) else 'no'))
    return rows


def pooled(runs, exp, model):
    t = dict(experiment=exp, model=model, runs=len(runs), det=0, changes=0, delay_sum=0, fa=0,
             fa_stable=0, fa_late=0, disc=0, disc_total=0, ret=0, ret_total=0, correct_assign=0,
             detected=0)
    for r in runs:
        m = r['metrics']
        t['det'] += m['detected_count']
        t['changes'] += m['change_total']
        t['delay_sum'] += m['delay_sum']
        t['fa'] += m['false_alarm_count']
        t['disc'] += m['novel_correct']
        t['disc_total'] += m['novel_total']
        t['ret'] += m['recall_correct']
        t['ret_total'] += m['recall_total']
        eps = [e for e in m['episodes'][1:] if e['alarm'] is not None]
        t['detected'] += len(eps)
        t['correct_assign'] += sum(e['correct'] for e in eps)
        fas = false_alarms(r)
        t['fa_stable'] += sum(f['stable'] for f in fas)
        t['fa_late'] += sum(not f['stable'] for f in fas)
    t['mean_delay'] = round(t['delay_sum'] / t['det'], 2) if t['det'] else None
    return t


def write_csv(path, rows, columns):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def md_table(rows):
    lines = ['| Exp. | Model | Det. | Delay | FA (stable / late) | Disc. | Ret. | Correct / detected |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['experiment']} | {LABEL[r['model']]} | {r['det']}/{r['changes']} | "
                     f"{r['mean_delay']} | {r['fa']} ({r['fa_stable']} / {r['fa_late']}) | "
                     f"{r['disc']}/{r['disc_total']} | {r['ret']}/{r['ret_total']} | "
                     f"{r['correct_assign']}/{r['detected']} |")
    return lines


def f2_worse(rows):
    """Every metric on which factor 2 is worse than factor 1, per experiment."""
    by = {(r['experiment'], r['model']): r for r in rows}
    out = []
    for exp in dict.fromkeys(r['experiment'] for r in rows):
        a, b = by.get((exp, 'sub1_f2')), by.get((exp, 'sub1_f1'))
        if not a or not b:
            continue
        worse = []
        for key, higher_better in (('det', True), ('disc', True), ('ret', True),
                                   ('correct_assign', True), ('fa', False), ('fa_stable', False),
                                   ('mean_delay', False)):
            x, y = a[key], b[key]
            if x is None or y is None or x == y:
                continue
            if (x < y) == higher_better:
                worse.append(f'{key} {x} vs {y}')
        out.append((exp, worse))
    return out


def main():
    summary = ['# v2-SUB1 (one kernel per regime): results', '',
               'Models run on identical streams (same stream hash per experiment and seed). '
               'Levels fixed in advance: alpha_ep = 1e-3 (full, one kernel), alpha_nu = 1e-3, '
               'alpha_phi = 1e-2, beta = 0.05, S = 500, t0 = n, k_conf = 6, lambda = 0.1. '
               'Nothing was tuned. Held-out seeds 55-64 are new.', '',
               'FA kinds: **stable regime** = the change before the alarm was already alarmed '
               '(or no change yet); **late detection** = first alarm after a change, past the tolerance.', '']
    checks = [p for p in ('reproduction_check.txt', 'null_episodes.txt') if (OUT / p).exists()]
    if checks:
        summary += ['## Checks', '']
        for p in checks:
            summary += [line for line in (OUT / p).read_text(encoding='utf-8').splitlines()] + ['']
    per_seed, all_fa, worse_all = [], [], []
    for name, folder, exps, title in GROUPS:
        rows = []
        for exp in exps:
            data = load(folder, exp)
            hashes = {m: [r['config']['stream_sha256'] for r in runs] for m, runs in data.items()}
            assert len({tuple(h) for h in hashes.values()}) == 1, f'stream mismatch {name} {exp}'
            for model in MODELS:
                runs = data.get(model, [])
                if not runs:
                    continue
                rows.append(pooled(runs, exp, model))
                for r in runs:
                    per_seed.append(dict(pooled([r], exp, model), group=name, seed=r['config']['seed']))
                    all_fa += [dict(f, group=name) for f in false_alarms(r)]
        write_csv(OUT / f'table_{name}.csv', rows, COLUMNS)
        summary += [f'## {title}', ''] + md_table(rows) + ['']
        worse_all += [(name, exp, w) for exp, w in f2_worse(rows)]
    write_csv(OUT / 'per_seed.csv', per_seed, ['group', 'seed'] + COLUMNS)
    fa_cols = ['group', 'model', 'experiment', 'seed', 'time', 'regime', 'score', 'threshold',
               'factor', 'steps_since_resume', 'stable', 'kind', 'cascade']
    write_csv(OUT / 'false_alarms.csv', all_fa, fa_cols)

    stable = [f for f in all_fa if f['stable']]
    summary += ['## Stable-regime false alarms', '']
    if stable:
        summary += ['| Group | Model | Exp. | Seed | Time | Regime | Score | Threshold | Steps since resume | Cascade |',
                    '|---|---|---|---:|---:|---:|---:|---:|---:|---|']
        for f in stable:
            sc = '-' if f['score'] is None else f"{f['score']:.4f}"
            th = '-' if f['threshold'] is None else f"{f['threshold']:.4f}"
            summary.append(f"| {f['group']} | {LABEL[f['model']]} | {f['experiment']} | {f['seed']} | "
                           f"{f['time']} | {f['regime']} | {sc} | {th} | {f['steps_since_resume']} | "
                           f"{f['cascade']} |")
    else:
        summary.append('None, for any model, experiment or seed.')
    summary += ['']
    late = [f for f in all_fa if not f['stable']]
    summary += ['## Late detections (false alarms past the tolerance)', '',
                '| Group | Model | Exp. | Seed | Time | Kind | Cascade |', '|---|---|---|---:|---:|---|---|']
    summary += [f"| {f['group']} | {LABEL[f['model']]} | {f['experiment']} | {f['seed']} | {f['time']} | "
                f"{f['kind']} | {f['cascade']} |" for f in late] + ['']

    summary += ['## Where factor 2 is worse than factor 1', '']
    any_worse = False
    for name, exp, w in worse_all:
        if w:
            any_worse = True
            summary.append(f'- **{name} / {exp}: factor 2 is worse** on ' + '; '.join(w) +
                           ' (factor 2 vs factor 1).')
    if not any_worse:
        summary.append('Nowhere: factor 2 is equal or better than factor 1 on every metric.')
    summary += ['']

    bench_path = OUT / 'bench.json'
    if bench_path.exists():
        bench = json.loads(bench_path.read_text(encoding='utf-8'))
        cols = ['tier', 'model', 'points', 'mean_ms_per_point', 'detect_ms_per_step', 'region_point_ms',
                'region_point_max_ms', 'region_end_ms', 'regimes', 'regime_kb_median']
        write_csv(OUT / 'cost.csv', bench, cols)
        summary += ['## Cost (seed 42, sequential, one process)', '',
                    '| Tier | Model | ms/point (whole stream) | ms per detection step | ms per region point (mean / max) | ms at region end | memory per regime (KB) |',
                    '|---|---|---:|---:|---:|---:|---:|']
        for b in bench:
            summary.append(f"| {b['tier']} | {LABEL[b['model']]} | {b['mean_ms_per_point']:.2f} | "
                           f"{b['detect_ms_per_step']:.2f} | {b['region_point_ms']:.2f} / "
                           f"{b['region_point_max_ms']:.2f} | {b['region_end_ms']:.2f} | "
                           f"{b['regime_kb_median']:.0f} |")
        summary += ['', 'Memory per regime = stored arrays (R, the inverse G, row means, and for v2-SUB '
                    "the factor-8 kernel's own G and row means).", '']
    (OUT / 'summary.md').write_text('\n'.join(summary) + '\n', encoding='utf-8')
    print('\n'.join(summary))


if __name__ == '__main__':
    main()
