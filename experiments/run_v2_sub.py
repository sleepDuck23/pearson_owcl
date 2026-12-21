"""Run the subsampling-calibrated Adaptive Pearson model ("v2-SUB") on the paper's experiments.

Model: ``SubAdaptivePearsonOWRCPD`` with the fixed levels alpha_ep = 1e-3 (alpha_ep / 2 per
kernel), alpha_nu = 1e-3, alpha_phi = 1e-2, beta = 0.05, S = 500 subsets, t* = n, k_conf = 6,
detection factors {1, 8}, online calibration. n, m, L, lambda and the streams come from the
experiment's main (``main_adaptive_sub_*``). The subset seed is the run seed.

Experiments: T1, T2, T3 (development seeds 42-44, held-out seeds 45-54), Gaussian, MNIST A/B.

Run everything in parallel:     python -m experiments.run_v2_sub
One experiment, sequentially:   python main_adaptive_sub_T1.py [--heldout]  (T2, T3, gaussian, mnist)
Write elsewhere and compare:    python -m experiments.run_v2_sub --out-root DIR --compare
Compare a finished run only:    python -m experiments.run_v2_sub --out-root DIR --compare-only
Batch calibration instead:      add --calib-mode batch

Default results: results/v2_sub_dev/<experiment>/ and results/v2_sub_heldout/<tier>/ (the
stored record, produced with batch calibration; the online calibration reproduces it, see
results/v2_sub_online_check/). --compare checks a run against that stored record: stream
hashes, alarm times and kernels, regime assignments, pair flags and metrics must be identical,
thresholds equal up to 1e-9 relative.
"""

import argparse
import concurrent.futures
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

REPO = Path(__file__).resolve().parent.parent
BASE = REPO / 'results'
STORED_DEV, STORED_HELD = BASE / 'v2_sub_dev', BASE / 'v2_sub_heldout'
DEV_SEEDS = (42, 43, 44)
HELDOUT_SEEDS = tuple(range(45, 55))
TIERS = ('T1', 'T2', 'T3')
LEVELS = dict(alpha_ep=1e-3, alpha_nu=1e-3, alpha_phi=1e-2, beta=0.05, n_subsets=500,
              det_factors=(1.0, 8.0))
THRESHOLD_KEYS = ('nu', 'nu_initial', 'phi', 'eta', 'mu_m', 'sigma_m')


def roots(out_root=None):
    if out_root is None:
        return STORED_DEV, STORED_HELD
    return Path(out_root) / 'dev', Path(out_root) / 'heldout'


def build_model(module, seed, calib_mode='online'):
    from model.owcl_adaptive_pearson_sub import SubAdaptivePearsonOWRCPD
    return SubAdaptivePearsonOWRCPD(
        n=module.N, m=module.M, k_conf=module.K_CONF, L=module.L, t_star=module.T_STAR,
        reg_lambda=module.REG_LAMBDA, gamma=0.1, factor=1.0, normalize_distance=False,
        seed=seed, calib_mode=calib_mode, **LEVELS)


def run_tier_seed(tier, seed, plot_dir=None, calib_mode='online'):
    from experiments.runner_sub import run_sub
    module = importlib.import_module(f'main_adaptive_sub_{tier}')
    data, cps, labels, meta = module.make_stream(seed)
    return run_sub(data, cps, labels, title=f'{tier}, seed={seed} (v2-SUB)',
                   model=build_model(module, seed, calib_mode), max_delay=module.MAX_DELAY,
                   show=False, seed=seed, plot_dir=plot_dir, block=False, stream_metadata=meta)


def run_gaussian(dev_root=STORED_DEV, calib_mode='online'):
    from experiments.runner import labels_for_segments
    from experiments.runner_sub import run_sub, save_report
    G = importlib.import_module('main_adaptive_sub_gaussian')
    out = Path(dev_root) / 'gaussian'
    data, cps = G.make_stream()
    run = run_sub(data, cps, labels_for_segments(G.SEQUENCE, G.SEGMENT_LENGTH),
                  title=f'Gaussian reference, seed={G.SEED} (v2-SUB)',
                  model=build_model(G, G.SEED, calib_mode), max_delay=G.MAX_DELAY, show=False,
                  seed=G.SEED, plot_dir=out, block=False)
    save_report([run], out, 'Gaussian reference (v2-SUB)')


def run_mnist(dev_root=STORED_DEV, calib_mode='online'):
    """MNIST A and B. Needs BLAS threads pinned before numpy is imported (stream hash)."""
    from experiments.runner import labels_for_segments
    from experiments.runner_sub import run_sub, save_report
    M = importlib.import_module('main_adaptive_sub_mnist')
    for name, (data, cps, sequence) in M.make_streams().items():
        out = Path(dev_root) / f'mnist_{name}'
        run = run_sub(data, cps, labels_for_segments(sequence, M.SAMPLES_PER_DIGIT),
                      title=f'MNIST sequence {name} (v2-SUB)',
                      model=build_model(M, M.EVALUATION_SEED, calib_mode), max_delay=M.MAX_DELAY,
                      show=False, seed=M.EVALUATION_SEED, plot_dir=out, block=False)
        save_report([run], out, f'MNIST sequence {name} (v2-SUB)')


def _mnist_subprocess(dev_root, calib_mode):
    """MNIST in a fresh process with BLAS threads pinned (a pool worker may have numpy loaded)."""
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run([sys.executable, '-m', 'experiments.run_v2_sub', '--experiment', 'mnist',
                    '--dev-root', str(dev_root), '--calib-mode', calib_mode],
                   cwd=REPO, env=env, check=True, stdout=subprocess.DEVNULL)


def _job(args):
    kind, payload, dev_root, calib_mode = args
    if kind == 'tier':
        tier, seed, root = payload
        return payload, run_tier_seed(tier, seed, plot_dir=Path(root) / tier, calib_mode=calib_mode)
    if kind == 'gaussian':
        run_gaussian(dev_root, calib_mode)
    else:
        _mnist_subprocess(dev_root, calib_mode)
    return (kind,), None


def run_experiment(experiment, heldout=False, out_root=None, calib_mode='online'):
    """One experiment sequentially (used by the mains)."""
    from experiments.runner_sub import save_report
    dev_root, held_root = roots(out_root)
    if experiment == 'gaussian':
        return run_gaussian(dev_root, calib_mode)
    if experiment == 'mnist':
        return run_mnist(dev_root, calib_mode)
    root, seeds = (held_root, HELDOUT_SEEDS) if heldout else (dev_root, DEV_SEEDS)
    runs = [run_tier_seed(experiment, s, plot_dir=root / experiment, calib_mode=calib_mode)
            for s in seeds]
    label = 'held-out seeds 45-54' if heldout else 'seeds 42-44'
    save_report(runs, root / experiment, f'{experiment} ({label}, v2-SUB)')
    return runs


# -- comparison with the stored record ----------------------------------------------

def _rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _metrics(run):
    (value,) = run['metrics'].values()     # one model per run
    return value


def first_difference(new, old):
    """None-like float (max threshold rel. difference) if identical, else a description."""
    if new['config']['stream_sha256'] != old['config']['stream_sha256']:
        return 'stream hash'
    if _metrics(new) != _metrics(old):
        return 'metrics'
    an, ao = new['adaptive'], old['adaptive']
    tn = [(a['time'], a.get('factor')) for a in an['alarm_log']]
    to = [(a['time'], a.get('factor')) for a in ao['alarm_log']]
    if tn != to:
        i = next((i for i, (x, y) in enumerate(zip(tn, to)) if x != y), min(len(tn), len(to)))
        return f'alarm #{i}: new {tn[i:i + 1]} vs stored {to[i:i + 1]}'
    if [(r['time'], r['regime'], r['is_new']) for r in an['recognition_log']] != \
            [(r['time'], r['regime'], r['is_new']) for r in ao['recognition_log']]:
        return 'regime assignments'
    if [(p.get('T'), p.get('sep'), p.get('det')) for p in an['pairs']] != \
            [(p.get('T'), p.get('sep'), p.get('det')) for p in ao['pairs']]:
        return 'pair flags'
    if len(an['regimes']) != len(ao['regimes']):
        return 'number of regimes'
    worst = 0.0
    for x, y in zip(an['regimes'], ao['regimes']):
        for k in THRESHOLD_KEYS:
            if (x.get(k) is None) != (y.get(k) is None):
                return f'regime {x["regime"]} {k}: presence'
            if x.get(k) is not None:
                worst = max(worst, _rel(x[k], y[k]))
        for f, v in (x.get('eta_by_factor') or {}).items():
            worst = max(worst, _rel(v, y['eta_by_factor'][f]))
    if worst > 1e-9:
        return f'thresholds differ by {worst:.2e} relative'
    return worst


def compare(out_root):
    """Compare a run written under out_root with the stored record; True if all identical."""
    dev_root, held_root = roots(out_root)
    jobs = [(dev_root, STORED_DEV, e) for e in ('T1', 'T2', 'T3', 'gaussian', 'mnist_A', 'mnist_B')]
    jobs += [(held_root, STORED_HELD, t) for t in TIERS]
    all_ok = True
    for new_root, old_root, exp in jobs:
        new = json.loads((new_root / exp / 'results.json').read_text(encoding='utf-8'))
        old = json.loads((old_root / exp / 'results.json').read_text(encoding='utf-8'))
        old_by_seed = {r['config']['seed']: r for r in old['runs']}
        worst, bad = 0.0, []
        for run in new['runs']:
            res = first_difference(run, old_by_seed[run['config']['seed']])
            if isinstance(res, str):
                bad.append((run['config']['seed'], res))
            else:
                worst = max(worst, res)
        all_ok &= not bad
        kind = 'held-out' if new_root == held_root else 'dev'
        print(f'{kind:8s} {exp:9s} runs {len(new["runs"]):2d}: ' +
              ('IDENTICAL' if not bad else f'DIFFERENT {bad}') +
              f' (max threshold rel. diff {worst:.1e})')
    print(f'all identical to the stored v2-SUB record: {all_ok}')
    return all_ok


def main(workers=12, out_root=None, calib_mode='online', do_compare=False):
    from experiments.runner_sub import save_report
    dev_root, held_root = roots(out_root)
    start = time.time()
    jobs = [('tier', (t, s, str(root)), dev_root, calib_mode) for t in ('T3', 'T2', 'T1')
            for root, seeds in ((dev_root, DEV_SEEDS), (held_root, HELDOUT_SEEDS)) for s in seeds]
    jobs += [('mnist', None, dev_root, calib_mode), ('gaussian', None, dev_root, calib_mode)]
    groups = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_job, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futures):
            key, run = fut.result()
            print(f'[{time.time() - start:6.0f}s] done {key}', flush=True)
            if run is not None:
                tier, seed, root = key
                groups.setdefault((root, tier), []).append(run)
    for (root, tier), runs in sorted(groups.items()):
        runs.sort(key=lambda r: r['config']['seed'])
        label = 'held-out seeds 45-54' if Path(root) == held_root else 'seeds 42-44'
        save_report(runs, Path(root) / tier, f'{tier} ({label}, v2-SUB)')
    print(f'total wall time {time.time() - start:.0f}s')
    if do_compare and out_root is not None:
        compare(out_root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=('T1', 'T2', 'T3', 'gaussian', 'mnist'))
    parser.add_argument('--heldout', action='store_true', help='T tiers: seeds 45-54')
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--out-root', help='write dev/ and heldout/ here instead of the stored record')
    parser.add_argument('--dev-root', help=argparse.SUPPRESS)     # used by the MNIST subprocess
    parser.add_argument('--calib-mode', choices=('online', 'batch'), default='online')
    parser.add_argument('--compare', action='store_true', help='compare with the stored record after the run')
    parser.add_argument('--compare-only', action='store_true')
    args = parser.parse_args()
    if args.compare_only:
        raise SystemExit(0 if compare(args.out_root) else 1)
    if args.experiment in ('gaussian', 'mnist') and args.dev_root:
        (run_gaussian if args.experiment == 'gaussian' else run_mnist)(args.dev_root, args.calib_mode)
    elif args.experiment:
        run_experiment(args.experiment, heldout=args.heldout, out_root=args.out_root,
                       calib_mode=args.calib_mode)
    else:
        main(args.workers, args.out_root, args.calib_mode, args.compare)
