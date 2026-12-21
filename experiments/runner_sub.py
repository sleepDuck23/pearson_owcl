"""Run the subsampling-calibrated Adaptive Pearson model (v2-SUB) on one stream and save reports.

Uses the shared evaluator (``experiments.evaluation``) unchanged, so the metrics are directly
comparable with the Pearson and MMD pipelines. ``run_sub`` returns the metrics, thresholds,
plots and a serializable log of the model (regimes, pairs, regions, cap adjustments,
decisions, calibrations, aborts, alarms, resumes); ``save_report`` writes results.md and
results.json for a list of runs.
"""

import contextlib
import hashlib
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.evaluation import (
    aggregate_metrics, detection_indices, episode_boundaries, evaluate_model, format_rate,
    validate_max_delay,
)
from experiments.runner import stream_description

NAME = 'AdaptivePearsonSUB'
PARAMETER_KEYS = ('n', 'm', 'k_conf', 'L', 'alpha_ep', 'alpha_nu', 'alpha_phi', 'beta', 't_star',
                  'reg_lambda', 'gamma', 'factor', 'normalize_distance', 'det_factors',
                  'n_subsets', 'seed', 'shrink', 'calib_mode', 'online_scheme')


def parameters_snapshot(model):
    return {key: getattr(model, key) for key in PARAMETER_KEYS}


def metrics_table(metrics):
    """One-column version of ``evaluation.comparison_table``."""
    rows = [('Detected changes', lambda m: format_rate(m['detected_count'], m['change_total'])),
            ('False alarms', lambda m: str(m['false_alarm_count'])),
            ('Mean detection delay (samples)', lambda m: 'N/A' if m['mean_delay'] is None
             else f"{m['mean_delay']:.2f}"),
            ('First-encounter discovery', lambda m: format_rate(m['novel_correct'], m['novel_total'])),
            ('Return-episode assignment', lambda m: format_rate(m['recall_correct'], m['recall_total']))]
    lines = ['| Metric | Adaptive Pearson (v2-SUB) |', '|---|---:|']
    lines += [f'| {label} | {value(metrics)} |' for label, value in rows]
    return '\n'.join(lines)


def learning_fit_warning(model, true_labels):
    """Explain when B + L cannot fit inside an episode (regions then cross changes)."""
    boundaries = episode_boundaries(true_labels)
    lengths = np.diff(boundaries)
    first, shortest = int(lengths[0]), int(lengths.min())
    need = model.n + model.L
    messages = []
    if need > first:
        messages.append(f'the first calibration region ends at observation {need}, after the '
                        f'first episode ({first} observations)')
    if need > shortest:
        messages.append(f'B + L = n + L = {need} exceeds the shortest episode ({shortest}), so '
                        'post-alarm learning regions can include the next regime and detection '
                        'is paused across that change')
    if messages:
        return 'WARNING: ' + '; '.join(messages) + '.'
    return None


def _fmt(value):
    return 'n/a' if value is None else f'{value:.4g}'


def model_log(model):
    """Serializable logs of a finished run."""
    return dict(regimes=model.regime_summary(), pairs=model.pair_summary(),
                regions=[dict(region) for region in model.region_log],
                nu_adjustments=[dict(a) for a in model.nu_adjustments],
                recognition_log=[dict(e) for e in model.recognition_log],
                alarms=list(model.global_changepoints),
                calibrations=[dict(c) for c in model.calibration_log],
                aborts=[dict(a) for a in model.abort_log],
                alarm_log=[dict(a) for a in model.alarm_log],
                resumes=[dict(r) for r in model.resume_log])


def model_report(model):
    factors = [str(f) for f in model.det_factors]
    lines = ['Regimes (times are one-based observation counts):', '',
             '| Regime | Created | Calibrated | gamma | ' +
             ' | '.join(f'mean f={f} | sd f={f} | eta(1) f={f}' for f in factors) +
             ' | nu initial | nu final | phi |',
             '|' + '---:|' * (4 + 3 * len(factors) + 3)]
    for r in model.regime_summary():
        cells = []
        for f in factors:
            cells += [_fmt(r['sub_mean'].get(f)), _fmt(r['sub_sd'].get(f)),
                      _fmt(r['eta_by_factor'].get(f))]
        lines.append(f"| {r['regime']} | {r['created']} | {r['calibrated_at'] or 'not completed'} | "
                     f"{r['gamma']:.4g} | " + ' | '.join(cells) +
                     f" | {_fmt(r['nu_initial'])} | {_fmt(r['nu'])} | {_fmt(r['phi'])} |")
    lines += ['', 'Adjustments of nu_k (one per evaluated pair):', '']
    if model.nu_adjustments:
        lines += ['| Time | Regime k | Source x | q(beta) | nu old | nu new |',
                  '|---:|---:|---:|---:|---:|---:|']
        lines += [f"| {a['time']} | {a['regime']} | {a['source']} | {a['q_beta']:.4g} | "
                  f"{a['old']:.4g} | {a['new']:.4g} |" for a in model.nu_adjustments]
    else:
        lines.append('None.')
    lines += ['', 'Pairs (x = data regime, k = reference regime):', '']
    if model.pairs:
        lines += ['| x | k | T | sep | det | q(beta) |', '|---:|---:|---:|---|---|---:|']
        lines += [f"| {p['data_regime']} | {p['reference_regime']} | {p['T']} | {p['sep']} | "
                  f"{p['det']} | {p['q_beta']:.4g} |" for p in model.pair_summary()]
    else:
        lines.append('None evaluated.')
    lines += ['', 'Learning regions:', '',
              '| Regime | Kind | Start | End | Cross-tested | Detection paused | Completed '
              '| Calibration | Aborted (Fix C) |',
              '|---:|---|---:|---:|---|---|---|---|---|']
    lines += [f"| {g['regime']} | {g['kind']} | {g['start']} | {g['end'] or g['planned_end']} | "
              f"{g['cross_tested'] or '-'} | {g['paused']} | {g['completed']} | "
              f"{g['calib_mode']}{' (' + g['online_scheme'] + ')' if g.get('online_scheme') else ''} | "
              f"{g['aborted']} |" for g in model.region_log]
    lines += ['', f'Alarms ({len(model.alarm_log)}): time, kernel, regime, steps since resume, '
              'last k_conf scores', '']
    lines += [f"- {a['time']}: kernel f={a['factor']:g}, regime {a['regime']}, step "
              f"{a['steps_since_resume']}, scores {[round(v, 4) for v in a['scores']]}, "
              f"threshold {a['thresholds'][-1]:.4g}" for a in model.alarm_log]
    lines += ['', f'Fix C aborted cross tests: {len(model.abort_log)}']
    lines += [f'- {a}' for a in model.abort_log]
    return '\n'.join(lines)


def plot_run(data, true_cps, true_labels, model, title, *, show=True, block=True,
             output_prefix=None):
    """Score with per-regime thresholds, learning regions shaded; regime IDs."""
    data = np.asarray(data)
    scalar = data.ndim == 1 or data.shape[1] == 1
    fig, axes = plt.subplots(2 if scalar else 1, 1, figsize=(12, 7 if scalar else 4),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    fig.suptitle(f'{title}: Adaptive Pearson (v2-SUB)')
    if scalar:
        axes[0].plot(data.reshape(-1), color='black', linewidth=0.5)
        axes[0].set_ylabel('Signal')
    ax = axes[-1]
    ax.plot(model.pearson_div_scores, color='darkgreen', linewidth=1, label='Score (kernel 1)')
    ax.step(range(len(model.threshold_log)), model.threshold_log, where='post', color='orange',
            linestyle='--', label='eta (kernel 1) of current regime')
    end = len(data)
    for i, event in enumerate(e for e in model.recognition_log if e['alarm_time'] is not None):
        ax.axvspan(event['batch_start'], event['batch_end'] - 1, color='grey', alpha=0.15,
                   label='Recognition batch B' if i == 0 else None)
    for i, region in enumerate(model.region_log):
        stop = min(region['end'] or region['planned_end'], end)
        ax.axvspan(region['start'] - 1, stop - 1, color='skyblue', alpha=0.25,
                   label='Learning region' if i == 0 else None)
    for i, cp in enumerate(detection_indices(model)):
        ax.axvline(cp, color='red', alpha=0.7, label='Alarm' if i == 0 else None)
    ax.set_ylabel('Score')
    ax.legend(loc='upper right')
    for axis in axes:
        for cp in true_cps:
            axis.axvline(cp, color='black', linestyle=':', alpha=0.5)
        axis.grid(alpha=0.2)
    axes[-1].set_xlabel('Stream index (zero-based)')
    fig.tight_layout()
    score_figure = fig

    lookup, truth = {}, []
    for label in true_labels:
        lookup.setdefault(label, len(lookup))
        truth.append(lookup[label])
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.set_title(f'{title}: regime IDs (truth ordered by first appearance)')
    prediction = np.asarray(model.regime_log, dtype=float)
    prediction[prediction < 0] = np.nan
    ax.step(range(len(truth)), truth, where='post', color='grey', label='Truth')
    ax.step(range(len(prediction)), prediction, where='post', color='red', label=NAME)
    ax.set_ylabel('Regime ID')
    ax.set_xlabel('Stream index (zero-based)')
    ax.legend()
    fig.tight_layout()

    plots = {}
    if output_prefix is not None:
        output_prefix = Path(output_prefix)
        output_prefix.parent.mkdir(parents=True, exist_ok=True)
        for kind, figure in (('scores', score_figure), ('regimes', fig)):
            path = output_prefix.with_name(f'{output_prefix.name}_adaptive_{kind}.png')
            figure.savefig(path, dpi=150)
            plots[kind] = str(path)
    if show:
        plt.show(block=block)
    else:
        plt.close(score_figure)
        plt.close(fig)
    return plots


def run_sub(data, true_cps, true_labels, *, title, model, max_delay, show=True, seed=None,
            plot_dir=None, block=True, stream_metadata=None, report=True):
    """Stream through a fresh model; truth is used only for evaluation and plots."""
    data = np.asarray(data)
    if len(data) != len(true_labels) or not np.isfinite(data).all():
        raise ValueError('The stream must contain finite observations and one truth label per sample')
    validate_max_delay(max_delay)
    boundaries = episode_boundaries(true_labels)
    if list(true_cps) != boundaries[1:-1].tolist():
        raise ValueError('True changes must equal the episode-label boundaries')
    if model.t != 0:
        raise ValueError(f'{NAME}: construct a fresh model for each run')
    if boundaries[1] < model.n:
        raise ValueError(f'{NAME}: initialization must finish within the initial episode')
    parameters = parameters_snapshot(model)
    if seed is not None:
        np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        for x in data:
            model.update(x)
    print(f"\n{title}\nTrue change points: {list(true_cps)}")
    if stream_metadata is not None:
        print(stream_description(stream_metadata))
    print(f'Alarm tolerance: {max_delay} samples (inclusive); delay = alarm index - change index')
    print(f"{NAME}: " + ', '.join(f'{k}={v}' for k, v in parameters.items()))
    warning = learning_fit_warning(model, true_labels)
    if warning:
        print(warning)
    metrics = evaluate_model(true_cps, true_labels, model, max_delay)
    print(metrics_table(metrics))
    log = model_log(model)
    if report:
        print()
        print(model_report(model))
    plots = {}
    if show or plot_dir is not None:
        prefix = Path(plot_dir) / f'seed_{seed}' if plot_dir is not None else None
        plots = plot_run(data, true_cps, true_labels, model, title, show=show, block=block,
                         output_prefix=prefix)
    thresholds = {NAME: [dict(regime=r['regime'], detection=r['eta'], novelty=r['nu'],
                              novelty_floor=r['phi'], novelty_initial=r['nu_initial'])
                         for r in log['regimes']]}
    return dict(models={NAME: model}, metrics={NAME: metrics}, thresholds=thresholds,
                plots=plots, adaptive=log, warning=warning,
                config=dict(title=title, seed=seed, max_delay=max_delay,
                            stream_metadata=stream_metadata,
                            model_parameters={NAME: parameters}, stream_length=len(data),
                            stream_sha256=hashlib.sha256(
                                np.ascontiguousarray(data, dtype='<f8').tobytes()).hexdigest(),
                            true_cps=list(true_cps),
                            episode_labels=np.asarray(true_labels)[boundaries[:-1]].tolist()))


def print_aggregate(runs):
    metrics = aggregate_metrics([run['metrics'][NAME] for run in runs])
    print(f"\nAGGREGATE OVER {len(runs)} STREAMS")
    print(f"Alarm tolerance: {metrics['max_delay']} samples (inclusive)")
    print(metrics_table(metrics))
    return metrics


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def save_report(runs, output_dir, title):
    """Save per-run tables, logs, plots and a pooled table (results.md / results.json)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate = aggregate_metrics([run['metrics'][NAME] for run in runs])
    lines = [f'# {title}: Adaptive Pearson (v2-SUB)', '',
             'Scored with the shared evaluator. Delay is measured at confirmed alarms; '
             'assignment is scored when the decision becomes available.', '']
    for run in runs:
        config, model = run['config'], run['models'][NAME]
        lines += [f"## {config['title']}", '',
                  f"Alarm tolerance: **{config['max_delay']} samples** (inclusive). "
                  f"Stream SHA-256: `{config['stream_sha256']}`.", '']
        if config.get('stream_metadata') is not None:
            lines += [stream_description(config['stream_metadata']), '']
        lines += [f'{NAME}: ' + ', '.join(f'{k}={v}' for k, v in
                                          config['model_parameters'][NAME].items()) + '.', '']
        if run.get('warning'):
            lines += [run['warning'], '']
        lines += [metrics_table(run['metrics'][NAME]), '', model_report(model), '']
        for kind, path in run['plots'].items():
            lines += [f"![{config['title']} {kind}]({Path(path).name})", '']
    lines += ['## Aggregate', '', metrics_table(aggregate), '']
    report_path = output_dir / 'results.md'
    report_path.write_text('\n'.join(lines), encoding='utf-8')
    serializable = [dict(config=run['config'], thresholds=run['thresholds'],
                         metrics=run['metrics'], adaptive=run['adaptive'], plots=run['plots'])
                    for run in runs]
    (output_dir / 'results.json').write_text(json.dumps(
        dict(model=NAME, runs=serializable, aggregate=aggregate), indent=2,
        allow_nan=False, default=json_default) + '\n', encoding='utf-8')
    print(f'Results saved to {report_path}')
    return str(report_path)
