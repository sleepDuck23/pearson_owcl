# Open-world change-point detection: Pearson, MMD and Adaptive Pearson

Online detectors that watch a data stream, raise an alarm when its distribution changes, and
recognize whether the new regime (a stretch of observations from one distribution) has been
seen before or is new. All of them process one observation at a time with `update(x)`.

| Model | File | Thresholds |
|---|---|---|
| MMD (`OWR_CPD`) | [model/owcl_mmd.py](model/owcl_mmd.py) | global, set by hand in each experiment main |
| Pearson (`PearsonOWRCPD`) | [model/owcl_pearson.py](model/owcl_pearson.py) | global, set by hand in each experiment main |
| Adaptive Pearson (`AdaptiveOWRCPD`) | [model/owcl_adaptive.py](model/owcl_adaptive.py) | per regime, learned from the regime's own data |

## What the adaptive model does

The adaptive model uses the Pearson score but needs no hand-tuned thresholds. Each regime
learns its own detection and recognition thresholds from its own data.

- **One kernel per regime.** A new regime stores a fixed representative R (the n observations
  after the alarm) and one RBF bandwidth, gamma = `bandwidth_factor` / (2 × median squared
  pairwise distance in R), default `bandwidth_factor = 2`. That kernel is used for everything:
  detection, calibration, recognition and the cap below.
- **No full inverse.** The distances within R are accumulated while R arrives. The Gram
  inverse G = (K_R + nλI)⁻¹ is then built by one Schur update per point of R, spread over the
  first half of the learning region. A recalled regime reuses its stored G.
- **Calibration from a learning region.** The L observations after R form the regime's
  learning region. The model scores 500 random m-point subsets of it against R and keeps their
  mean and standard deviation. The scores are accumulated point by point while the region
  streams in, so there is no burst of work at its end. Scores against R wait while G is being
  built, then two waiting points are scored per arrival in the second half of the region.
- **Detection.** Every step, the last m observations are scored against the current regime.
  The threshold is eta(t) = mean + (log(1/alpha_t) − 1) · sd, with a schedule alpha_t that
  sums to at most alpha_ep = 1e-3 over an unbounded episode. A change is confirmed after
  k_conf = 6 consecutive exceedances.
- **Recognition.** After an alarm, the next n observations B are scored against every stored
  regime. B is recalled to the closest regime whose score is below its threshold nu; otherwise
  B becomes a new regime. nu and its floor phi come from the same calibration
  (levels 1e-3 and 1e-2).
- **Cap between regimes.** When a regime's learning region is scored against an older regime
  for the first time, that regime's nu is lowered to the 5 % quantile of those cross scores
  (never below phi). The model also records whether the two regimes are separable and whether
  a switch between them is detectable. Each ordered pair is tested once.

The full specification is in the module docstring of
[model/owcl_adaptive.py](model/owcl_adaptive.py).

## Installation

Python 3, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
```

MNIST and the real-data experiments download their datasets on first use (internet needed).

## Run the experiments

Run every command from the repository root.

### Pearson and MMD (paper experiments)

```bash
python3 main_gaussian.py   # Gaussian reference: 4 regimes, sequence 1-2-3-2-1-4
python3 main_T1.py         # T1: four distribution families, distinct means
python3 main_T2.py         # T2: common mean, distinct variances
python3 main_T3.py         # T3: common mean and variance (only the shape differs)
python3 main_mnist.py      # MNIST digit sequences A and B (PCA to 50 dimensions)
```

Each main prints per-seed and pooled metrics for both models and shows the figures. To run
without plots: `python3 -c "import main_T1; main_T1.main(show=False)"`. Thresholds and all
model parameters are set in `build_models()` of each main.

### Adaptive Pearson

```bash
python3 main_adaptive_gaussian.py
python3 main_adaptive_T1.py              # development seeds (42-44)
python3 main_adaptive_T1.py --heldout    # held-out seeds (55-64); same for T2 and T3
python3 main_adaptive_mnist.py
```

Each adaptive main runs the adaptive model at bandwidth factors 2 and 1, and Pearson with
its paper thresholds, on the same streams. The stream constants come from the matching
Pearson/MMD main, so all models see identical observations.

To run everything in parallel and build the tables:

```bash
python3 -m experiments.run_adaptive        # all experiments and seeds (--workers N)
python3 -m experiments.analyze_adaptive    # CSV tables and summary.md
```

Pearson on T3 takes about 30 minutes per seed; the adaptive runs take a few minutes in total.

### Pearson and MMD on real data

```bash
python3 main_pamap2.py     # PAMAP2 activity sensors
python3 main_wisdm.py      # WISDM Activity Recognition v1.1 accelerometer
python3 main_cwru.py       # CWRU bearing vibration
python3 main_putemg.py     # putEMG forearm electromyography
python3 main_core50.py     # CORe50 object video
python3 main_tau.py        # TAU Urban Acoustic Scenes
```

These run `run_experiment(show=False)` for a run without plots. The thresholds in these
mains are starting values, not calibrated settings.

### Tests

```bash
python3 -m unittest tests.test_adaptive -v
```

The tests check the adaptive model's scores against the Pearson score, the threshold
formulas, the one-kernel rule, the cap and pair flags, the online subset scorer against the
batch computation, the Schur-built G and the region schedule against a direct inverse, and the
aborted cross test. They also print the null simulation
(change-free episodes; how many raise an alarm), an offline calibration check, and the
memory used by the online scorer. They take about 2.5 minutes.

## Results

Results are written locally and are not tracked by git.

- **Adaptive runs:** `results/adaptive/runs/<dev|heldout>/<experiment>/<model>_seed<seed>.json`.
  Models are `pearson`, `adaptive_factor2` and `adaptive_factor1`. Each file holds the
  metrics, every alarm with its scores and thresholds, every recognition decision, and the
  regimes' thresholds and pair flags.
- **Tables:** `results/adaptive/` holds `table_dev.csv`, `table_heldout.csv`,
  `table_gaussian_mnist.csv`, `per_seed.csv`, `false_alarms.csv` and `summary.md`.
  `experiments.analyze_adaptive` writes them.
- **Pearson and MMD mains:** these print their results; `main(output_dir=...)` in the T1, T2
  and T3 mains also saves a report with figures.

## Repository layout

```
model/          owcl_pearson.py, owcl_mmd.py, owcl_adaptive.py   the detectors
experiments/    evaluation.py      metrics shared by every model
                runner.py          Pearson/MMD comparison runner and plots
                run_adaptive.py    adaptive runs (and Pearson on the same streams)
                analyze_adaptive.py tables and summary of the adaptive runs
data/           generation.py      synthetic T1/T2/T3 streams
                manage_pamap2.py, manage_wisdm.py, remote_zip.py   dataset download and loading
cwru/ putemg/ core50/ tau/   data loaders of the real-data experiments
tests/          test_adaptive.py
main_*.py       one entry point per experiment
```

## Data

- **T1, T2, T3** ([data/generation.py](data/generation.py)): four regimes in the recurring
  sequence 1-2-3-4-2-1-4-3-1-4-2-3 (11 changes per stream). Each seed assigns the Gaussian,
  Laplace, exponential and uniform families to the four regimes at random, with the
  population means and standard deviations set in each main. Segments have 700 (T1, T2) or
  2000 (T3) observations.
- **Gaussian reference** ([main_gaussian.py](main_gaussian.py)): six 300-sample Gaussian
  segments.
- **MNIST** ([main_mnist.py](main_mnist.py)): `fetch_openml` downloads MNIST into
  `data/openml/`. PCA (50 dimensions) is fitted on images that are never used in the streams.
  Every repeated digit uses fresh images.
- **Real data**: each loader downloads and caches its dataset under its own folder
  (`cwru/recordings/`, `putemg/recordings/`, `core50/recordings/`, `tau/recordings/`,
  `data/PAMAP2_Dataset/`, `data/wisdm/`). Sources:
  [PAMAP2](https://archive.ics.uci.edu/ml/machine-learning-databases/00231/),
  [WISDM v1.1](https://www.cis.fordham.edu/wisdm/dataset.php),
  [CWRU](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data),
  [putEMG](https://doi.org/10.3390/s19163548),
  [CORe50](https://vlomonaco.github.io/core50/),
  [TAU Urban Acoustic Scenes 2020](https://zenodo.org/records/3819968).

## Evaluation

Every experiment uses [experiments/evaluation.py](experiments/evaluation.py). Models receive
only observations; true changes and labels are used for scoring and plots only.

- **Detection.** A change at index c is detected by the earliest unused alarm in
  [c, c + MAX_DELAY], before the next change. Delay = alarm index − c. Every other alarm is a
  false alarm. Alarms before the first representative is complete are ignored.
- **Assignment.** Only the decision that follows a matched alarm counts, and it must come
  before the episode ends. Truth labels map to model IDs one to one, in time order.
  *Discovery* scores first appearances (a fresh ID); *return* scores later appearances
  (the ID already mapped to that label).
- **Pooling.** Repeated runs sum the counts and pool every matched delay.

Tolerances (`MAX_DELAY`, in observations seen by the model):

| Experiment | MAX_DELAY |
|---|---:|
| Gaussian, T1, MNIST | m + 6 = 46 |
| T2 | n + 6 = 306 |
| T3 | n + 6 = 606 |
| PAMAP2 | n + 6 = 606 |
| WISDM | m + 6 = 56 |
| CWRU, putEMG | m + 6 = 14 |
| CORe50 | m + 6 = 18 |
| TAU | m + 6 = 21 |

The adaptive analysis also splits false alarms into **stable-regime** false alarms (the last
change was already alarmed) and **late detections** (a real change detected after the
tolerance).
