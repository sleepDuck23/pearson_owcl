"""Run v2-SUB1 (one kernel per regime) next to Pearson and v2-SUB on identical streams.

Models (each gets the very same stream array for a given experiment and seed):
  pearson  : PearsonOWRCPD with its existing thresholds (build_models() of main_T1/2/3,
             main_mmd_pearson for Gaussian, main_mnist for MNIST)
  sub1_f2  : v2-SUB1, bandwidth_factor = 2 (main)
  sub1_f1  : v2-SUB1, bandwidth_factor = 1 (plain median)
  sub      : v2-SUB (reference), exactly as experiments/run_v2_sub.py builds it

Experiments: T1, T2, T3 on development seeds 42-44 and on the new held-out seeds 55-64;
Gaussian, MNIST A and MNIST B on the original streams. Levels are fixed (alpha_ep = 1e-3,
alpha_nu = 1e-3, alpha_phi = 1e-2, beta = 0.05, S = 500, t* = n, k_conf = 6); nothing is tuned.

Run everything:      python -m experiments.run_v2_sub1            (results/v2_sub1/runs/)
Reproduction check:  python -m experiments.run_v2_sub1 --check    (v2-SUB vs results/v2_sub_dev)
Cost benchmark:      python -m experiments.run_v2_sub1 --bench    (T1 and T3 seed 42, sequential)
Tables and summary:  python -m experiments.analyze_v2_sub1
"""

import argparse
import concurrent.futures
import contextlib
import importlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / 'results' / 'v2_sub1'
RUNS = OUT / 'runs'
DEV_SEEDS = (42, 43, 44)
HELDOUT_SEEDS = tuple(range(55, 65))
TIERS = ('T1', 'T2', 'T3')
MODELS = ('pearson', 'sub1_f2', 'sub1_f1', 'sub')
LEVELS = dict(alpha_ep=1e-3, alpha_nu=1e-3, alpha_phi=1e-2, beta=0.05, n_subsets=500)
PEARSON_MAIN = {'T1': 'main_T1', 'T2': 'main_T2', 'T3': 'main_T3',
                'gaussian': 'main_mmd_pearson', 'mnist': 'main_mnist'}
ADAPTIVE_MAIN = {'T1': 'main_adaptive_sub_T1', 'T2': 'main_adaptive_sub_T2',
                 'T3': 'main_adaptive_sub_T3', 'gaussian': 'main_adaptive_sub_gaussian',
                 'mnist': 'main_adaptive_sub_mnist'}


def build_adaptive(key, module, seed, record_timing=False):
    common = dict(n=module.N, m=module.M, k_conf=module.K_CONF, L=module.L, t_star=module.T_STAR,
                  reg_lambda=module.REG_LAMBDA, gamma=0.1, normalize_distance=False, seed=seed,
                  calib_mode='online', record_timing=record_timing, verbose=False, **LEVELS)
    if key == 'sub':
        from model.owcl_adaptive_pearson_sub import SubAdaptivePearsonOWRCPD
        return SubAdaptivePearsonOWRCPD(factor=1.0, det_factors=(1.0, 8.0), **common)
    from model.owcl_adaptive_pearson_sub1 import SubOneKernelAdaptivePearsonOWRCPD
    factor = {'sub1_f2': 2.0, 'sub1_f1': 1.0}[key]
    return SubOneKernelAdaptivePearsonOWRCPD(bandwidth_factor=factor, **common)


def streams(exp, seed):
    """[(name, data, cps, labels, meta, seed)] for an experiment."""
    from experiments.runner import labels_for_segments
    module = importlib.import_module(ADAPTIVE_MAIN[exp])
    if exp in TIERS:
        data, cps, labels, meta = module.make_stream(seed)
        return [(exp, data, cps, labels, meta, seed)]
    if exp == 'gaussian':
        data, cps = module.make_stream()
        return [('gaussian', data, cps, labels_for_segments(module.SEQUENCE, module.SEGMENT_LENGTH),
                 None, module.SEED)]
    return [(f'mnist_{name}', data, cps, labels_for_segments(seq, module.SAMPLES_PER_DIGIT), None,
             module.EVALUATION_SEED) for name, (data, cps, seq) in module.make_streams().items()]


def sha256(data):
    import hashlib
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(data, dtype='<f8').tobytes()).hexdigest()


def import_pearson_main(exp):
    """main_T2 and main_T3 call matplotlib.use('Qt5Agg') at import: keep the Agg backend."""
    import matplotlib
    use, matplotlib.use = matplotlib.use, (lambda *args, **kwargs: None)
    try:
        return importlib.import_module(PEARSON_MAIN[exp])
    finally:
        matplotlib.use = use


def run_pearson(exp, data, cps, labels, meta, seed):
    """Pearson alone, streamed and scored exactly as run_comparison does it."""
    import numpy as np
    from experiments.evaluation import evaluate_model
    pmain = import_pearson_main(exp)
    amain = importlib.import_module(ADAPTIVE_MAIN[exp])
    assert (pmain.N, pmain.M, pmain.K_CONF, pmain.MAX_DELAY) == \
        (amain.N, amain.M, amain.K_CONF, amain.MAX_DELAY), exp
    model = pmain.build_models()['Pearson']
    np.random.seed(seed)
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        for x in data:
            model.update(x)
    wall = time.perf_counter() - start
    metrics = evaluate_model(cps, labels, model, pmain.MAX_DELAY)
    alarms = [dict(time=t, regime=int(model.regime_log[t - 1]),
                   score=float(model.pearson_div_scores[t - 1]), threshold=float(model.eta))
              for t in model.global_changepoints]
    return dict(model='pearson', metrics=metrics, alarms=alarms, wall=wall,
                config=dict(seed=seed, stream_sha256=sha256(data), true_cps=list(cps),
                            stream_length=len(data), max_delay=pmain.MAX_DELAY, eta=model.eta,
                            nu=model.nu, factor=getattr(model, 'factor', None),
                            episode_labels=[labels[b] for b in [0] + list(cps)]))


def run_adaptive(key, exp, data, cps, labels, meta, seed):
    from experiments.runner_sub import run_sub
    module = importlib.import_module(ADAPTIVE_MAIN[exp])
    model = build_adaptive(key, module, seed)
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        run = run_sub(data, cps, labels, title=f'{exp}, seed={seed} ({key})', model=model,
                      max_delay=module.MAX_DELAY, show=False, seed=seed, plot_dir=None,
                      block=False, stream_metadata=meta, report=False)
    wall = time.perf_counter() - start
    if key != 'sub':
        assert all(r['views'] == {} for r in model.regimes)
        assert model.kernel_gammas_used <= {r['gamma'] for r in model.regimes}
    run.pop('models'), run.pop('plots')
    (metrics,) = run['metrics'].values()
    run.update(model=key, metrics=metrics, wall=wall,
               alarms=[dict(time=a['time'], regime=a['regime'], factor=a['factor'],
                            steps_since_resume=a['steps_since_resume'],
                            score=a['scores'][-1], threshold=a['thresholds'][-1],
                            scores=a['scores'], thresholds=a['thresholds'])
                       for a in run['adaptive']['alarm_log']])
    return run


def run_one(key, exp, seed=None):
    """All streams of one experiment (two for MNIST) with one model."""
    out = []
    for name, data, cps, labels, meta, s in streams(exp, seed):
        base = 'mnist' if name.startswith('mnist') else name
        run = (run_pearson(base, data, cps, labels, meta, s) if key == 'pearson'
               else run_adaptive(key, base, data, cps, labels, meta, s))
        run['experiment'] = name
        out.append(run)
    return out


def _dump(runs, path):
    from experiments.runner_sub import json_default
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(runs, default=json_default), encoding='utf-8')


def _output(key, exp, seed, group):
    return RUNS / group / exp / f'{key}_seed{seed}.json'


def _job(args):
    key, exp, seed, group = args
    if exp == 'mnist':        # fresh process with BLAS threads pinned (MNIST stream hash)
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        subprocess.run([sys.executable, '-m', 'experiments.run_v2_sub1', '--mnist-worker', key],
                       cwd=REPO, env=env, check=True)
        return args
    runs = run_one(key, exp, seed)
    _dump(runs, RUNS / group / exp / f'{key}_seed{seed}.json')
    return args


def main(workers=12):
    start = time.time()
    jobs = [(k, t, s, g) for t in ('T3', 'T2', 'T1') for k in ('sub', 'sub1_f1', 'sub1_f2', 'pearson')
            for g, seeds in (('dev', DEV_SEEDS), ('heldout_55_64', HELDOUT_SEEDS)) for s in seeds]
    jobs += [(k, e, None, 'dev') for e in ('mnist', 'gaussian') for k in MODELS]
    jobs = [j for j in jobs if not _output(*j).exists()]      # resume: skip finished runs
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for i, fut in enumerate(concurrent.futures.as_completed([pool.submit(_job, j) for j in jobs])):
            print(f'[{time.time() - start:6.0f}s] {i + 1}/{len(jobs)} done {fut.result()}', flush=True)
    print(f'total wall time {time.time() - start:.0f}s')


# -- v2-SUB reproduction check ------------------------------------------------------

def check():
    """v2-SUB rerun here (dev seeds 42-44, Gaussian, MNIST) against results/v2_sub_dev/."""
    from experiments.run_v2_sub import STORED_DEV, first_difference
    ok = True
    for exp in ('T1', 'T2', 'T3', 'gaussian', 'mnist_A', 'mnist_B'):
        stored = json.loads((STORED_DEV / exp / 'results.json').read_text(encoding='utf-8'))
        by_seed = {r['config']['seed']: r for r in stored['runs']}
        if exp in TIERS:
            new = [r for s in DEV_SEEDS for r in
                   json.loads((RUNS / 'dev' / exp / f'sub_seed{s}.json').read_text(encoding='utf-8'))]
        else:
            name = 'mnist' if exp.startswith('mnist') else exp
            new = [r for r in json.loads((RUNS / 'dev' / name / 'sub_seedNone.json')
                                         .read_text(encoding='utf-8')) if r['experiment'] == exp]
        for run in new:
            run = dict(run, metrics={'x': run['metrics']})
            res = first_difference(run, by_seed[run['config']['seed']])
            same = not isinstance(res, str)
            ok &= same
            print(f'{exp:9s} seed {run["config"]["seed"]}: ' +
                  (f'IDENTICAL (max threshold rel. diff {res:.1e})' if same else f'DIFFERENT: {res}'))
    print(f'v2-SUB reproduces its stored results: {ok}')
    (OUT / 'reproduction_check.txt').write_text(f'v2-SUB reproduces results/v2_sub_dev: {ok}\n',
                                                encoding='utf-8')
    return ok


# -- cost benchmark -----------------------------------------------------------------

def regime_bytes(regime):
    import numpy as np
    total = 0
    for v in regime.values():
        if isinstance(v, np.ndarray):
            total += v.nbytes
        elif isinstance(v, dict):
            total += regime_bytes(v)
    return total


def bench():
    """Sequential, one process: time per point and stored memory per regime (T1, T3 seed 42)."""
    import numpy as np
    rows = []
    for tier in ('T1', 'T3'):
        module = importlib.import_module(ADAPTIVE_MAIN[tier])
        data = module.make_stream(42)[0]
        for key in ('sub', 'sub1_f2'):
            model = build_adaptive(key, module, 42, record_timing=True)
            per_state = {}
            with contextlib.redirect_stdout(io.StringIO()):
                for x in data:
                    state = model.state
                    t0 = time.perf_counter()
                    model.update(x)
                    per_state.setdefault(state, []).append(time.perf_counter() - t0)
            allt = np.concatenate([np.asarray(v) for v in per_state.values()])
            det = np.asarray(per_state.get('ACTIVE', []))
            mem = [regime_bytes(r) for r in model.regimes]
            row = dict(tier=tier, model=key, points=len(data), mean_ms_per_point=1e3 * allt.mean(),
                       detect_ms_per_step=1e3 * det.mean() if det.size else None,
                       region_point_ms=1e3 * float(np.mean(model.timing['region_point'])),
                       region_point_max_ms=1e3 * float(np.max(model.timing['region_point'])),
                       region_end_ms=1e3 * float(np.mean(model.timing['region_end'])),
                       regimes=len(mem), regime_kb_median=float(np.median(mem)) / 1024,
                       states={s: len(v) for s, v in per_state.items()})
            rows.append(row)
            print(row, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'bench.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--mnist-worker', choices=MODELS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mnist_worker:
        _dump(run_one(args.mnist_worker, 'mnist'), RUNS / 'dev' / 'mnist' / f'{args.mnist_worker}_seedNone.json')
    elif args.check:
        raise SystemExit(0 if check() else 1)
    elif args.bench:
        bench()
    else:
        main(args.workers)
