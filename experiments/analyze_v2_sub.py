"""Summary of the subsampling-calibrated Adaptive Pearson runs (v2-SUB only).

Reads results/v2_sub_dev/ and results/v2_sub_heldout/ (written by experiments/run_v2_sub.py)
and writes summary.md into each. No other pipeline is read or rerun.

Run:  python -m experiments.analyze_v2_sub
"""

import json
import statistics
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent / 'results'
DEV, HELD = BASE / 'v2_sub_dev', BASE / 'v2_sub_heldout'
DEV_EXPS = (('T1', 'T1'), ('T2', 'T2'), ('T3', 'T3'), ('gaussian', 'Gaussian'),
            ('mnist_A', 'MNIST A'), ('mnist_B', 'MNIST B'))
HELD_EXPS = (('T1', 'T1'), ('T2', 'T2'), ('T3', 'T3'))


def metrics_of(run):
    (value,) = run['metrics'].values()     # one model per run
    return value


def labels_of(config):
    """Zero-based label array from change points and episode labels."""
    cps = [0] + list(config['true_cps']) + [config['stream_length']]
    labels = np.empty(config['stream_length'], dtype=object)
    for (a, b), lab in zip(zip(cps[:-1], cps[1:]), config['episode_labels']):
        labels[a:b] = lab
    return labels


def purity(labels, start, end):
    """Majority label and its share over zero-based [start, end)."""
    values, counts = np.unique(labels[start:end].astype(str), return_counts=True)
    i = int(np.argmax(counts))
    return values[i], counts[i] / counts.sum(), dict(zip(values.tolist(), counts.tolist()))


def regime_truth(run):
    """Per regime: majority label of R, purity and whether R and its region are clean."""
    config, adaptive = run['config'], run['adaptive']
    labels = labels_of(config)
    created = {e['regime']: (e['batch_start'], e['batch_end'])
               for e in adaptive['recognition_log'] if e['is_new']}
    used = {r['regime']: r.get('L_used') for r in adaptive['regimes']}
    regions = {}
    for g in adaptive['regions']:
        if g['kind'].startswith('calibration'):
            end = g['end'] or g['planned_end']
            if used.get(g['regime']):
                end = min(end, g['start'] - 1 + used[g['regime']])
            regions[g['regime']] = (g['start'] - 1, end)
    out = {}
    for i, (a, b) in created.items():
        lab, share, counts = purity(labels, a, b)
        clean = share == 1.0
        if i in regions:
            ra, rb = regions[i]
            rlab, rshare, _ = purity(labels, ra, min(rb, len(labels)))
            clean = clean and rshare == 1.0 and rlab == lab
        out[i] = dict(label=lab, purity=share, counts=counts, clean=clean)
    return out


def false_alarm_rows(run):
    """(seed, time, regime, steps since resume, kind, decision, cascade) per false alarm."""
    config, metrics, adaptive = run['config'], metrics_of(run), run['adaptive']
    alarm_info = {a['time']: a for a in adaptive['alarm_log']}
    decisions = sorted(adaptive['recognition_log'], key=lambda e: e['time'])
    cps = list(config['true_cps'])
    alarms = sorted([a for _, a in metrics['matches']] + list(metrics['false_alarms']))
    bad = {ep['start'] for ep in metrics['episodes'][1:] if ep['alarm'] is None or not ep['correct']}
    rows = []
    for fa in metrics['false_alarms']:
        info = alarm_info.get(fa + 1)
        regime, steps = (None, None) if info is None else (info['regime'], info['steps_since_resume'])
        before = [c for c in cps if c <= fa]
        if not before:
            kind = 'stable regime (first episode)'
        else:
            c = before[-1]
            earlier = [a for a in alarms if c <= a < fa]
            kind = (f'late detection of the change at {c} ({fa - c} after it)' if not earlier
                    else f'stable regime (change at {c} already alarmed at {earlier[0]})')
        decision = next((e for e in decisions if e['alarm_time'] == fa + 1), None)
        decided = ('-' if decision is None else
                   f"new regime {decision['regime']}" if decision['is_new']
                   else f"recall {decision['regime']}")
        later = [c for c in cps if c > fa][:2]
        cascade = 'yes' if any(c in bad for c in later) else 'no'
        rows.append((config['seed'], fa, regime, steps, kind, decided, cascade))
    return rows


def pooled(data):
    tot = dict(det=0, changes=0, delay_sum=0, fa=0, disc=0, disc_t=0, ret=0, ret_t=0)
    for run in data['runs']:
        m = metrics_of(run)
        tot['det'] += m['detected_count']
        tot['changes'] += m['change_total']
        tot['delay_sum'] += m['delay_sum']
        tot['fa'] += m['false_alarm_count']
        tot['disc'] += m['novel_correct']
        tot['disc_t'] += m['novel_total']
        tot['ret'] += m['recall_correct']
        tot['ret_t'] += m['recall_total']
    return tot, (tot['delay_sum'] / tot['det'] if tot['det'] else None)


def load(root, exp):
    path = root / exp / 'results.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def row(data):
    tot, delay = pooled(data)
    d = 'n/a' if delay is None else f'{delay:.2f}'
    return (f"{tot['det']}/{tot['changes']} | {d} | {tot['fa']} | {tot['disc']}/{tot['disc_t']} | "
            f"{tot['ret']}/{tot['ret_t']}")


def alarm_factor(run, a0):
    for a in run['adaptive']['alarm_log']:
        if a['time'] == a0 + 1:
            return a.get('factor')
    return None


def fa_rows(data):
    out = []
    for run in data['runs']:
        for seed, fa, regime, steps, kind, decided, cascade in false_alarm_rows(run):
            out.append(dict(seed=seed, time=fa, regime=regime, steps=steps, kind=kind,
                            factor=alarm_factor(run, fa), decided=decided, cascade=cascade,
                            stable=kind.startswith('stable')))
    return out


def mmm(values):
    return 'n/a' if not values else (f'{min(values):.4g} / {statistics.median(values):.4g} / '
                                     f'{max(values):.4g}')


def thresholds(data):
    vals = dict(eta1=[], eta8=[], nu=[], nu_final=[], phi=[])
    mixed = total = 0
    for run in data['runs']:
        truth = regime_truth(run)
        for r in run['adaptive']['regimes']:
            if r.get('calibrated_at') is None:
                continue
            total += 1
            t = truth.get(r['regime'])
            if not (t and t['clean']):
                mixed += 1
                continue
            e = r.get('eta_by_factor') or {}
            vals['eta1'].append(e.get('1.0'))
            vals['eta8'].append(e.get('8.0'))
            vals['nu'].append(r['nu_initial'])
            vals['nu_final'].append(r['nu'])
            vals['phi'].append(r['phi'])
    adj = [a for run in data['runs'] for a in run['adaptive']['nu_adjustments']]
    pairs = [p for run in data['runs'] for p in run['adaptive']['pairs']]
    lowered = sum(a['changed'] for a in adj)
    floored = sum(1 for a in adj if a['changed'] and abs(a['new'] - a['old']) > 0 and
                  a['new'] > a['q_beta'])
    not_sep = sum(1 for p in pairs if not p.get('sep'))
    not_det = sum(1 for p in pairs if not p.get('det'))
    return vals, dict(regimes=total, mixed=mixed, pairs=len(pairs), lowered=lowered,
                      floored=floored, not_sep=not_sep, not_det=not_det)


def section(root, exps, title):
    data = {e: load(root, e) for e, _ in exps}
    lines = [f'# {title}', '', '## Results', '',
             '| Exp. | Det. | Delay | FA | Disc. | Ret. |', '|---|---:|---:|---:|---:|---:|']
    for e, label in exps:
        lines.append(f'| {label} | {row(data[e]) if data[e] else "missing"} |')

    lines += ['', '## False alarms', '']
    total_stable = 0
    for e, label in exps:
        if not data[e]:
            continue
        rows = fa_rows(data[e])
        st = sum(r['stable'] for r in rows)
        total_stable += st
        lines.append(f'- **{label}:** {len(rows)} FA: {st} during a stable regime, {len(rows) - st} '
                     f'late detections')
        for r in rows:
            lines.append(f"  - seed {r['seed']}, t={r['time']}, kernel f={r['factor']}, steps since "
                         f"resume {r['steps']}, regime {r['regime']}: {r['kind']}; decided "
                         f"{r['decided']}; cascade {r['cascade']}")
    lines.append(f'\n**Stable-regime false alarms in total: {total_stable}.**')

    lines += ['', '## Thresholds over clean regimes (min / median / max)', '',
              '| Exp. | eta_1(1) | eta_8(1) | nu (initial) | nu (final) | phi | regimes (mixed) | '
              'pairs | NP cap lowered nu | not separable | not detectable |',
              '|---|---|---|---|---|---|---|---:|---:|---:|---:|']
    for e, label in exps:
        if not data[e]:
            continue
        v, c = thresholds(data[e])
        lines.append(f"| {label} | {mmm(v['eta1'])} | {mmm(v['eta8'])} | {mmm(v['nu'])} | "
                     f"{mmm(v['nu_final'])} | {mmm(v['phi'])} | {c['regimes']} ({c['mixed']}) | "
                     f"{c['pairs']} | {c['lowered']} | {c['not_sep']} | {c['not_det']} |")

    lines += ['', '## Detections by kernel (count, median delay)', '']
    for e, label in exps:
        if not data[e]:
            continue
        by = {}
        for run in data[e]['runs']:
            for ch, a in metrics_of(run)['matches']:
                by.setdefault(alarm_factor(run, a), []).append(a - ch)
        lines.append(f'- {label}: ' + ', '.join(
            f'f={f}: {len(d)} (median delay {statistics.median(d):.0f})' for f, d in sorted(by.items())))
    return '\n'.join(lines) + '\n'


def main():
    dev = section(DEV, DEV_EXPS, 'v2-SUB: development (T1-T3 seeds 42-44, Gaussian, MNIST)')
    (DEV / 'summary.md').write_text(dev, encoding='utf-8')
    held = section(HELD, HELD_EXPS, 'v2-SUB: held-out seeds 45-54 (pooled over 10 seeds)')
    (HELD / 'summary.md').write_text(held, encoding='utf-8')
    print(dev)
    print(held)


if __name__ == '__main__':
    main()
