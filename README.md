# Changepoint Detection Method

Changepoint detection is a statistical inference problem concerned with detecting changes  in the process generating an observed time series. We focus on changes in the predictive mechanism of a multivariate time series: changes in how past observations predict future values.

This repository develops and evaluates a model-agnostic method for localizing a single such change, assuming exactly one exists.

The method scores candidate boundaries on a discrete grid by fitting predictive models in local, fixed-size windows on either side. Each model predicts observations in the opposite window, and its cross-window error is divided by its error within its own window. Combining these relative errors in both directions measures how poorly the learned relationships transfer across the boundary. The candidate with the highest score is the estimated change location.

Experiments compare forward-only and forward-backward scoring, with and without normalization, using VAR, MLP, RNN, and autoencoder models. We also compare against the KMO VAR-score baseline based on Kirch, Muhsal, and Ombao (2015), using synthetic causal and spectral changes and seizure EEG data.

## From candidate boundaries to a change estimate

The grid defines the possible estimates; the score ranks them. With the grid
fixed, the estimator's design separates two questions: how to score prediction
transfer across a boundary, and which predictive model should supply the errors.
The following experiments examine these choices separately, then consider how
model fitting and evaluation are organized.

![Candidate windows, prediction transfer in both directions, and the maximum-score estimate](docs/results/method_illustration.png)

The illustration shows the normalized bidirectional score with time-reversed
backward prediction. The experiments below vary these components separately.

## How should a candidate be scored?

At each candidate, fit models in windows to its left and right. Evaluate their
predictions across the boundary and within their own windows. We compare three
scoring choices:

- Direction: forward-only prediction from left to right, or bidirectional
  prediction that also evaluates right to left.
- Normalization: cross-window error alone, or error relative to the same model's
  own-window error.
- Reversal: preserve time order for backward prediction, or reverse both windows
  used for that prediction.

These choices can be combined. The figures isolate some choices while holding
others fixed. Localization error is
`100 * abs(estimated_boundary - true_boundary) / T`.

### Direction and normalization on linear VAR data

The first example changes the coefficients of a linear VAR process at
observation 5,000.

![Linear VAR predictive coefficients before and after the change](docs/results/linear_var_mechanism.png)

Rows are predicted variables and columns are lag-one source variables. The
before/after matrices show changes in active relationships, signs, and strengths.

![Forward and bidirectional VAR scores, with and without normalization](docs/results/var_score_comparison.png)

Bidirectional scores peak closer to the boundary in this example. Normalization
changes the score shape and brings the bidirectional maximum onto the true
boundary. Both panels use VAR predictors without reversal and with the same
chronological train/validation split: T=10,000, d=10, fitted lag 2, window 2,000.

### Adding reversal across different mechanisms

The broader comparison adds reversed backward prediction. Its columns use
linear VAR, nonlinear VAR with tanh applied to a lagged linear signal, and the
same nonlinear VAR data after marginal matching.

![VAR scores comparing prediction direction, reversal, and normalization across three datasets](docs/results/var_reversal_comparison.png)

Without normalization, the reversed scores peak early in these examples;
normalization moves their maxima close to the boundary. All panels retain the
preceding example's scan settings and chronological split. Splitting is fixed.

Marginal matching is a separate experimental control: does localization survive
when individual variables' distributions provide no indication of the change?
For each variable, we assign the first regime's sorted values to the second
regime according to its ranks. Their empirical univariate marginals then match
exactly, while lagged dependence and the linear predictive projection still
change in these data. Matching uses the known boundary to construct the control.

### Localization over 100 replicates

A separate linear VAR study compares scoring configurations with the KMO
VAR-score baseline from [Kirch, Muhsal, and Ombao (2015)](#references).
Here T=2,000, d=10, true boundary=1,000, fitted lag=2, and window=150. Each
configuration below completed 100 replicates, without splitting or reversal.

| Method | Score | Normalize | Mean error (% of T) |
| --- | --- | --- | ---: |
| Cross-regime VAR | Forward | No | 0.165 |
| Cross-regime VAR | Forward | Yes | 0.320 |
| Cross-regime VAR | Bidirectional | No | 0.040 |
| Cross-regime VAR | Bidirectional | Yes | 0.020 |
| KMO VAR baseline | KMO VAR-score | — | 0.000 |

Bidirectional scoring reduces mean error in this setup. Normalization helps
bidirectional scoring but worsens forward-only scoring. KMO recovers the boundary
exactly in all 100 replicates.

## Which predictive model should supply the errors?

Predictor choice is independent of the scoring rule. The relevant distinction
is whether a mechanism change alters its linear predictive projection.

### Changes visible to linear prediction

A linear predictor can detect a changing linear projection even when the
underlying mechanisms are nonlinear. In a separate tanh nonlinear VAR example,
KMO has zero localization error and bidirectional VAR without normalization or
reversal has 0.1% error (T=10,000, d=10, fitted lag 2, window 1,000;
chronological split). The nonlinear mechanism retains a change visible to
linear prediction. The broader VAR figure shows that this change remains
detectable after marginal matching.

### Changes beyond the linear projection

To test a different kind of change, we use a centered quadratic relationship:
a response depends on a previous driver's squared value, and its coefficient
changes sign. The symmetric driver has zero linear correlation with that
centered quadratic term. The conditional mechanism changes while the population
linear projection stays unchanged. This motivates comparing nonlinear MLP
prediction with linear VAR and the VAR-based KMO baseline.

![MLP, VAR, and KMO scores on a nonlinear predictive relationship](docs/results/quadratic_model_comparison.png)

The change is at 25% of T, with d=10, fitted lag 2, and window 2,000.

| Method | Error, T=20,000 (% of T) | Error, T=10,000 (% of T) |
| --- | ---: | ---: |
| Cross-regime MLP | 0.100 | 0.100 |
| Cross-regime VAR | 32.650 | 53.600 |
| KMO VAR baseline | 32.600 | 32.700 |

MLP scores peak near the true change at both lengths, while VAR and KMO peak
far from it in these examples. The distinction is whether the mechanism change
is visible through linear prediction, rather than whether the data generator
is nonlinear.

## How should fitting and evaluation be organized?

Fitting is a separate choice from the score and predictor. The following saved
MLP configurations compare reversal and normalization with and without a
train/validation split on marginal-matched quadratic data.

![MLP scores comparing reversal, normalization, and validation split configurations](docs/results/mlp_split_comparison.png)

The series has T=10,000, d=10, true boundary=5,000, fitted lag=2, and window=2,000.
Split/no-reversal curves were not saved. These are separate stochastic fits,
and splitting changes both training quantity and temporal allocation. A
controlled validation study will separate training-budget effects from
temporal-allocation effects.

## How sensitive is localization to the setup?

We vary one factor at a time in a linear VAR(1) study, using 100 paired dataset
seeds per setup. Defaults are T=2,000, d=10, change at 50% of T, process-noise
standard deviation 1, fitted lag 2, and window 150. The VAR scores use
within-window normalization; the bidirectional variant reverses backward time.
Both evaluate within-window errors on the fitting examples.

![Localization sensitivity to change location, window size, fitted lag, series length, dimension, and process-noise scale](docs/results/var_sensitivity.png)

Each point is the mean absolute localization error in samples over 100
replicates. Bidirectional VAR remains accurate at early and late change
locations where KMO's mean error rises. Very small windows and excessive fitted
lag orders increase VAR localization error in these runs.

The process-noise sweep changes the innovation standard deviation from 1 to 2
and 4. Localization errors remain unchanged. With zero initial conditions and
paired innovations, this linear generator rescales the entire series with the
noise standard deviation, so the flat curves reflect that scale behavior.

## Next steps

The main evidence gap is a full MLP study across repeated datasets and training
seeds, including a comparable three-method experiment on linear data. On the
engineering side, we will solidify the existing experiment scripts and add
command-line configuration. The displayed runs used manually edited settings;
single-command reproduction instructions will follow that work.

## Repository structure

```text
changepoint_detection/
├── scripts/      Run and configure experiments
├── src/cpd/      Detection methods, models, and experiment utilities
├── tests/        Automated tests
├── docs/results/ Figures displayed in this README
└── dataset/      EEG download script and local data
```

## Setup

Use Python 3.10. From the repository root, install:

```sh
python -m pip install numpy matplotlib pandas pytest
```

Set the import paths in your terminal:

```powershell
# PowerShell
$env:PYTHONPATH = "$($PWD.Path)\src;$($PWD.Path)"
```

```sh
# Linux/macOS
export PYTHONPATH="$PWD/src:$PWD"
```

MLP, autoencoder, and RNN models require
[machine_learning_templates](https://github.com/abo7mied/machine_learning_templates).
From the repository root, clone it with:

```sh
git clone https://github.com/abo7mied/machine_learning_templates.git
```

VAR and KMO run without this library. The library version is not yet pinned.

For EEG experiments, also install `pyedflib` and place the recordings and annotation
CSVs in `dataset/seizure_eeg/raw/`. The download script is
`dataset/seizure_eeg/raw/download.sh`.

## Running experiments

Edit the settings near the top of a script, then run it from the repository root.

| Experiment | Purpose | Command |
| --- | --- | --- |
| Causal simulations | Evaluate localization of changes in simulated predictive relationships | `python scripts/run_causal.py` |
| Spectral simulations | Evaluate localization of changes in frequency-band mixtures | `python scripts/run_spectral.py` |
| Seizure EEG | Compare estimated boundaries with annotation-derived seizure transitions | `python scripts/run_seizure_eeg.py` |
| Hyperparameter sweep | Compare neural-network settings for localization accuracy | `python scripts/hyperparameter_sweep.py` |

## Outputs

Results are saved under `outputs/`, including score plots, series plots, CSV values,
and error tables. Save options and output paths are configured in each script.

## Tests

```sh
python -m pytest tests
```

## References

Kirch, C., Muhsal, B., & Ombao, H. (2015).
[Detection of Changes in Multivariate Time Series With Application to EEG Data](https://doi.org/10.1080/01621459.2014.957545).
*Journal of the American Statistical Association*, 110(511), 1197–1216.
