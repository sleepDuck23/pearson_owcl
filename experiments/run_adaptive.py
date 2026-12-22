"""Run the adaptive model next to Pearson on identical streams, and save every run.

Models (each gets the very same stream array for a given experiment and seed):
  pearson           : PearsonOWRCPD with the paper's thresholds (build_models() of main_T1,
                      main_T2, main_T3, main_gaussian, main_mnist)
  adaptive_factor2  : AdaptiveOWRCPD, bandwidth_factor = 2 (default)
  adaptive_factor1  : AdaptiveOWRCPD, bandwidth_factor = 1 (plain median heuristic)

Experiments: T1, T2, T3 on the development seeds (SEEDS of main_T1/2/3) and the held-out seeds
(HELDOUT_SEEDS of main_adaptive_T1/2/3); Gaussian, MNIST A and MNIST B. The adaptive levels
are fixed in LEVELS; n, m, k_conf, L, t* and lambda come from main_adaptive_<experiment>.py.

Everything, in parallel:   python -m experiments.run_adaptive
One experiment:            python main_adaptive_T1.py [--heldout]   (T2, T3, gaussian, mnist)
Tables and summary:        python -m experiments.analyze_adaptive

Runs are saved as results/adaptive/runs/<dev|heldout>/<experiment>/<model>_seed<seed>.json.
"""

import argparse
import concurrent.futures
import contextlib
import hashlib
import importlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from experiments.evaluation import episode_boundaries, evaluate_model, validate_max_delay

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / 'results' / 'adaptive' / 'runs'
EXPERIMENTS = ('T1', 'T2', 'T3', 'gaussian', 'mnist')
TIERS = ('T1', 'T2', 'T3')
MODELS = ('pearson', 'adaptive_factor2', 'adaptive_factor1')
FACTORS = {'adaptive_factor2': 2.0, 'adaptive_factor1': 1.0}
LEVELS = dict(alpha_ep=1e-3, alpha_nu=1e-3, alpha_phi=1e-2, beta=0.05, n_subsets=500)
PEARSON_MAIN = {'T1': 'main_T1', 'T2': 'main_T2', 'T3': 'main_T3',
                'gaussian': 'main_gaussian', 'mnist': 'main_mnist'}
PARAMETER_KEYS = ('n', 'm', 'k_conf', 'L', 'bandwidth_factor', 'alpha_ep', 'alpha_nu',
                  'alpha_phi', 'beta', 't_star', 'reg_lambda', 'n_subsets', 'seed', 'shrink',
                  'online_scheme')


def adaptive_main(exp):
    return importlib.import_module(f'main_adaptive_{exp}')


def build_adaptive(key, module, seed):
    from model.owcl_adaptive import AdaptiveOWRCPD
    return AdaptiveOWRCPD(n=module.N, m=module.M, k_conf=module.K_CONF, L=module.L,
                          bandwidth_factor=FACTORS[key], t_star=module.T_STAR,
                          reg_lambda=module.REG_LAMBDA, seed=seed, verbose=False, **LEVELS)


def seeds_of(exp, group):
    module = adaptive_main(exp)
    return module.HELDOUT_SEEDS if group == 'heldout' else module.SEEDS


def streams(exp, seed):
    """[(name, data, cps, labels, metadata, seed)] for an experiment (two streams for MNIST)."""
    from experiments.runner import labels_for_segments
    module = adaptive_main(exp)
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
    return hashlib.sha256(np.ascontiguousarray(data, dtype='<f8').tobytes()).hexdigest()


def stream_config(data, cps, labels, seed, max_delay, meta):
    boundaries = episode_boundaries(labels)
    return dict(seed=seed, stream_sha256=sha256(data), true_cps=list(cps), stream_length=len(data),
                max_delay=max_delay, stream_metadata=meta,
                episode_labels=np.asarray(labels)[boundaries[:-1]].tolist())


def run_pearson(exp, data, cps, labels, meta, seed):
    """Pearson alone, streamed and scored exactly as experiments.runner.run_comparison does."""
    pmain, amain = importlib.import_module(PEARSON_MAIN[exp]), adaptive_main(exp)
    model = pmain.build_models()['Pearson']
    np.random.seed(seed)
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        for x in data:
            model.update(x)
    wall = time.perf_counter() - start
    metrics = evaluate_model(cps, labels, model, amain.MAX_DELAY)
    alarms = [dict(time=t, regime=int(model.regime_log[t - 1]),
                   score=float(model.pearson_div_scores[t - 1]), threshold=float(model.eta))
              for t in model.global_changepoints]
    config = stream_config(data, cps, labels, seed, amain.MAX_DELAY, meta)
    config.update(eta=model.eta, nu=model.nu, factor=model.factor)
    return dict(model='pearson', metrics=metrics, alarms=alarms, wall=wall, config=config)


def learning_fit_warning(model, labels):
    """Explain when B + L cannot fit inside an episode (regions then cross changes)."""
    lengths = np.diff(episode_boundaries(labels))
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
    return 'WARNING: ' + '; '.join(messages) + '.' if messages else None


def model_log(model):
    """Serializable logs of a finished adaptive run."""
    return dict(regimes=model.regime_summary(), pairs=model.pair_summary(),
                regions=[dict(region) for region in model.region_log],
                nu_adjustments=[dict(a) for a in model.nu_adjustments],
                recognition_log=[dict(e) for e in model.recognition_log],
                alarms=list(model.global_changepoints),
                calibrations=[dict(c) for c in model.calibration_log],
                aborts=[dict(a) for a in model.abort_log],
                alarm_log=[dict(a) for a in model.alarm_log],
                resumes=[dict(r) for r in model.resume_log])


def run_adaptive(key, exp, data, cps, labels, meta, seed):
    """A fresh adaptive model on one stream; truth is used only for evaluation."""
    module = adaptive_main(exp)
    validate_max_delay(module.MAX_DELAY)
    model = build_adaptive(key, module, seed)
    if episode_boundaries(labels)[1] < model.n:
        raise ValueError('initialization must finish within the initial episode')
    np.random.seed(seed)
    start = time.perf_counter()
    for x in data:
        model.update(x)
    wall = time.perf_counter() - start
    config = stream_config(data, cps, labels, seed, module.MAX_DELAY, meta)
    config['model_parameters'] = {k: getattr(model, k) for k in PARAMETER_KEYS}
    return dict(model=key, metrics=evaluate_model(cps, labels, model, module.MAX_DELAY),
                wall=wall, config=config, warning=learning_fit_warning(model, labels),
                adaptive=model_log(model),
                alarms=[dict(time=a['time'], regime=a['regime'],
                             steps_since_resume=a['steps_since_resume'],
                             score=a['scores'][-1], threshold=a['thresholds'][-1],
                             scores=a['scores'], thresholds=a['thresholds'])
                        for a in model.alarm_log])


def run_one(key, exp, seed=None):
    """All streams of one experiment (two for MNIST) with one model."""
    out = []
    for name, data, cps, labels, meta, s in streams(exp, seed):
        run = (run_pearson(exp, data, cps, labels, meta, s) if key == 'pearson'
               else run_adaptive(key, exp, data, cps, labels, meta, s))
        run['experiment'] = name
        out.append(run)
    return out


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def output_path(key, exp, seed, group):
    return RUNS / group / exp / f'{key}_seed{seed}.json'


def save(runs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(runs, default=json_default), encoding='utf-8')


def _job(args):
    key, exp, seed, group = args
    if exp == 'mnist':        # fresh process with BLAS threads pinned (MNIST stream hash)
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        subprocess.run([sys.executable, '-m', 'experiments.run_adaptive', '--mnist-worker', key],
                       cwd=REPO, env=env, check=True)
        return args
    save(run_one(key, exp, seed), output_path(key, exp, seed, group))
    return args


def jobs_for(experiments, groups=('dev', 'heldout'), models=MODELS):
    jobs = []
    for exp in experiments:
        if exp in TIERS:
            jobs += [(k, exp, s, g) for k in models for g in groups for s in seeds_of(exp, g)]
        elif 'dev' in groups:
            jobs += [(k, exp, None, 'dev') for k in models]
    return jobs


def run_jobs(jobs, workers=12, skip_done=False):
    if skip_done:
        jobs = [j for j in jobs if not output_path(*j).exists()]
    start = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_job, j) for j in jobs]
        for i, fut in enumerate(concurrent.futures.as_completed(futures)):
            print(f'[{time.time() - start:6.0f}s] {i + 1}/{len(jobs)} done {fut.result()}', flush=True)
    print(f'total wall time {time.time() - start:.0f}s')


def run_experiment(exp, heldout=False, workers=4):
    """One experiment (used by the mains): Pearson and both adaptive factors."""
    run_jobs(jobs_for([exp], groups=('heldout',) if heldout else ('dev',)), workers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--skip-done', action='store_true', help='keep runs already saved')
    parser.add_argument('--mnist-worker', choices=MODELS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mnist_worker:
        save(run_one(args.mnist_worker, 'mnist'), output_path(args.mnist_worker, 'mnist', None, 'dev'))
    else:
        order = ('T3', 'T2', 'T1', 'mnist', 'gaussian')        # longest first
        run_jobs(jobs_for(order, models=tuple(args.models)), args.workers, args.skip_done)
