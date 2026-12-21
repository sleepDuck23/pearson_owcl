"""Held-out seeds 45-54 on T1, T2 and T3 for Pearson, with the paper's thresholds.

Nothing is re-tuned for these seeds: Pearson uses ``build_models()['Pearson']`` of
main_<tier>.py unchanged, i.e. the paper's thresholds tuned on seeds 42-44 (T1: eta 0.20,
nu 0.70; T2: 0.075, 0.05; T3: 0.035, 0.05). The shared ``run_comparison`` also runs MMD, which
is not wanted here, so Pearson is streamed alone in the same way (same seeding, stdout
suppressed) and scored by the same ``evaluate_model``. Only the seed changes: same generator,
episode lengths, n, m and episode order.

The adaptive model (v2-SUB) on the same held-out seeds: python main_adaptive_sub_T1.py --heldout
(also T2, T3), results in results/v2_sub_heldout/.

Run:   python main_heldout_45_54.py [--tier T1|T2|T3|all] [--workers K]
       python main_heldout_45_54.py --harness-check   # Pearson T1 seed 42 vs the recorded run
Results: results/heldout_45_54/<tier>/pearson/results.json
"""

import argparse
import concurrent.futures
import contextlib
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np  # noqa: E402

# main_T2.py and main_T3.py call matplotlib.use('Qt5Agg') at import; only their
# build_models() and constants are needed here, so that call is skipped while
# importing them (their files are not modified).
_use = matplotlib.use
matplotlib.use = lambda *args, **kwargs: None
try:
    import main_T1  # noqa: E402
    import main_T2  # noqa: E402
    import main_T3  # noqa: E402
finally:
    matplotlib.use = _use
from data.generation import generate_moment_matched_stream  # noqa: E402
from experiments.evaluation import evaluate_model  # noqa: E402
from experiments.runner import labels_for_segments  # noqa: E402

SEEDS = tuple(range(45, 55))
TIERS = {'T1': main_T1, 'T2': main_T2, 'T3': main_T3}
OUTPUT_ROOT = Path(__file__).resolve().parent / 'results' / 'heldout_45_54'


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def make_stream(tier, seed):
    mod = TIERS[tier]
    data, cps, sequence, meta = generate_moment_matched_stream(
        tier, mod.SEGMENT_LENGTH, seed, mod.MEANS, mod.STDS,
        randomize_families=mod.RANDOMIZE_FAMILIES, return_metadata=True)
    return data, cps, labels_for_segments(sequence, mod.SEGMENT_LENGTH), meta


def sha256(data):
    return hashlib.sha256(np.ascontiguousarray(data, dtype='<f8').tobytes()).hexdigest()


def run_length(values):
    """[(value, start, end_exclusive), ...] of a per-sample list."""
    out, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            out.append((int(values[start]), start, i))
            start = i
    return out


def run_pearson(tier, seed):
    """Pearson alone, exactly as run_comparison streams and scores it."""
    pearson_main = TIERS[tier]
    data, cps, labels, meta = make_stream(tier, seed)
    model = pearson_main.build_models()['Pearson']
    np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        for x in data:
            model.update(x)
    metrics = evaluate_model(cps, labels, model, pearson_main.MAX_DELAY)
    boundaries = [0] + list(cps) + [len(data)]
    return dict(
        config=dict(tier=tier, seed=seed, stream_sha256=sha256(data), true_cps=list(cps),
                    episode_labels=[labels[b] for b in boundaries[:-1]],
                    stream_length=len(data), max_delay=pearson_main.MAX_DELAY,
                    stream_metadata=meta, eta=model.eta, nu=model.nu, n=model.n, m=model.m,
                    k_conf=model.k_conf),
        metrics=metrics,
        log=dict(alarms=list(model.global_changepoints),
                 recognition_log=[{k: v for k, v in e.items()} for e in model.recognition_log],
                 regime_runs=run_length(model.regime_log)))


def _run_pearson_args(args):
    return run_pearson(*args)


def run_tier_pearson(tier, output_root=OUTPUT_ROOT, seeds=SEEDS, workers=1):
    """Seeds are independent (each run seeds NumPy itself), so they may run in parallel."""
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_pearson_args, [(tier, seed) for seed in seeds]))
    else:
        results = [run_pearson(tier, seed) for seed in seeds]
    runs = []
    for seed, run in zip(seeds, results):
        m = run['metrics']
        print(f"{tier} seed {seed} Pearson: det {m['detected_count']}/{m['change_total']}, "
              f"FA {m['false_alarm_count']}, delay {m['mean_delay']}, disc "
              f"{m['novel_correct']}/{m['novel_total']}, ret {m['recall_correct']}/{m['recall_total']}")
        runs.append(run)
    out = Path(output_root) / tier / 'pearson'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.json').write_text(json.dumps(dict(method='Pearson', tier=tier, runs=runs),
                                                 indent=1, allow_nan=False,
                                                 default=_json_default) + '\n', encoding='utf-8')
    return runs


def harness_check():
    """Pearson T1 seed 42 through this path vs the run recorded before this task."""
    run = run_pearson('T1', 42)
    m = run['metrics']
    recorded = dict(stream='122a259f51aa', detected_count=11, false_alarm_count=0,
                    mean_delay=14.636363636363637, novel_correct=3, recall_correct=8,
                    matches=[[700, 716], [1400, 1413], [2100, 2112], [2800, 2815],
                             [3500, 3514], [4200, 4213], [4900, 4915], [5600, 5619],
                             [6300, 6314], [7000, 7015], [7700, 7715]])
    got = dict(stream=run['config']['stream_sha256'][:12], detected_count=m['detected_count'],
               false_alarm_count=m['false_alarm_count'], mean_delay=m['mean_delay'],
               novel_correct=m['novel_correct'], recall_correct=m['recall_correct'],
               matches=[list(p) for p in m['matches']])
    same = got == recorded
    print('harness check (Pearson T1 seed 42):', 'IDENTICAL' if same else f'DIFFERENT\n{got}')
    return same


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tier', choices=('T1', 'T2', 'T3', 'all'), default='all')
    parser.add_argument('--harness-check', action='store_true')
    parser.add_argument('--workers', type=int, default=1,
                        help='parallel processes for the seeds (results are identical)')
    args = parser.parse_args()
    if args.harness_check:
        raise SystemExit(0 if harness_check() else 1)
    for tier in (('T1', 'T2', 'T3') if args.tier == 'all' else (args.tier,)):
        run_tier_pearson(tier, workers=args.workers)
