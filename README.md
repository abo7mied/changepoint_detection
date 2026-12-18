# Changepoint Detection Method

This repository focuses on estimating the location of a single change in a
multivariate time series, assuming a change is present.

We propose a model-agnostic framework combining forward–backward prediction
and within-regime normalization. At each candidate boundary, we fit models in
the left and right windows. Forward–backward scoring evaluates the left model on
the right window and the right model on the left window. Normalization divides
each cross-window prediction error by the same model's error within its own
window, measuring the relative loss of predictive accuracy across the boundary.
The candidate with the highest combined score is the estimated change location.

Experiments compare one-direction and two-direction scoring, with and without
normalization, using VAR, MLP, RNN, and autoencoder models. We also compare against
the KMO VAR-score baseline based on [Kirch, Muhsal, and Ombao (2015)](#references),
using synthetic causal and spectral changes and seizure EEG data.

## Selected results

The experiments below examine how scoring choices affect localization and when
a nonlinear MLP predictor helps compared with linear VAR and the KMO baseline.
They include direction and normalization ablations, plus exploratory reversal
and split configurations.
Localization error is `100 * abs(estimated_boundary - true_boundary) / T`.

These experiments used manually edited script settings, so reproducing them is
not yet a straightforward single-command process. We plan to add command-line
configuration and update the experiment instructions.

### Do bidirectional scoring and normalization improve localization?

This example uses a linear VAR time series whose predictive coefficients change
at a known boundary.

![Linear VAR predictive coefficients before and after the change](docs/results/linear_var_mechanism.png)

Each cell gives a lag-one coefficient from a source variable (column) to a
predicted variable (row). At the change at observation 5,000, the active
predictive relationships and their signs and strengths change: the left panel
shows the coefficients before the boundary, and the right panel shows them after.

Forward scoring transfers predictions from the left window
to the right; bidirectional scoring also transfers predictions from right to
left. Normalization adjusts each transfer error by the model's own-window error.

![Forward and bidirectional VAR scores, with and without normalization](docs/results/var_score_comparison.png)

The dashed line marks the true change and dots mark score maxima. Bidirectional
scores peak closer to the boundary in this example. Both panels use VAR
predictors with the same chronological train/validation split and no time
reversal; their vertical scales differ. The series has 10,000 observations and
10 variables, with the change at 5,000, fitted lag 2, and window size 2,000.

How does reversing the backward prediction affect the score? The broader
comparison below adds a bidirectional variant that reverses the windows used
for right-to-left prediction. From left to right, the datasets are linear VAR,
nonlinear VAR with a tanh transformation of the lagged linear signal, and the
same nonlinear VAR data after empirical marginal matching.

![VAR scores comparing prediction direction, reversal, and normalization across three datasets](docs/results/var_reversal_comparison.png)

Rows switch normalization off and on. In these examples, the unnormalized
reversed scores peak before the boundary; normalization moves their maxima
close to the true change. Marginal matching replaces the second regime's sorted
values with the first regime's, separately for each variable, while preserving
the second regime's ranks. Each variable then has exactly the same empirical
marginal distribution in both regimes. The change in lagged dependence and the
best linear predictive relationship remains in these data, so VAR can still
localize the boundary. The nonlinear VAR mechanism itself is nonlinear; its
changing linear projection supplies the signal available to a linear predictor.
Matching uses the known boundary as an experimental control. All panels use VAR predictors, the same
chronological split, fitted lag 2, window size 2,000, and change at 5,000.
Splitting is fixed throughout this figure. Vertical scales are panel-specific.

A separate study on a shorter linear VAR series (`T=2000`, `d=10`, true boundary
`1000`, fitted lag `2`, window `150`) compares 16 scoring configurations and
the KMO baseline. All configurations completed 100 replicates. The subset below
uses no train/validation split or time reversal.

| Method | Score | Normalize | Mean error (% of T) |
| --- | --- | --- | ---: |
| Cross-regime VAR | Forward | No | 0.165 |
| Cross-regime VAR | Forward | Yes | 0.320 |
| Cross-regime VAR | Bidirectional | No | 0.040 |
| Cross-regime VAR | Bidirectional | Yes | 0.020 |
| KMO VAR baseline | KMO VAR-score | — | 0.000 |

Bidirectional scoring has lower mean error than its forward-only counterparts
here. Normalization improves bidirectional scoring but worsens forward-only
scoring. KMO recovers the boundary exactly in all 100 replicates.

### How do MLP score configurations compare?

This comparison records bidirectional MLP scores with time reversal,
normalization, and a train/validation split switched on or off. Time reversal
reverses the windows used for the right-to-left prediction. The dataset has a
nonlinear predictive relationship; each variable's empirical distribution is
equalized across the two regimes to remove univariate distribution differences.

![MLP scores comparing reversal, normalization, and validation split configurations](docs/results/mlp_split_comparison.png)

Columns separate split and unsplit configurations; rows separate scores with
and without normalization. Dashed lines mark the true change and dots mark
estimated changes. Split/no-reversal curves were not saved. The series has
10,000 observations and 10 variables, with the change at 5,000, fitted lag 2,
and window size 2,000. Vertical scales are panel-specific.

These saved configurations change training-data quantity and temporal allocation,
and use separately fitted neural models. They record the available comparisons;
an equal-training-budget study is needed to evaluate the effect of validation.

### When does a nonlinear predictor help?

Nonlinear dynamics can still contain changes visible to linear prediction.
In a separate tanh experiment, KMO locates the boundary exactly and
bidirectional VAR without normalization or reversal has 0.1% localization error
(`T=10000`, `d=10`, fitted lag `2`, window `1000`; VAR uses a chronological
train/validation split). The tanh mechanism is nonlinear, but retains changing
linear predictive dependence. A linear predictor can detect that change without
representing the full nonlinear relationship.

To examine a change beyond linear predictive dependence, the following
experiment uses a centered quadratic relationship: a response depends on a
previous driver's squared value, and its coefficient changes sign at the
boundary. The driver is symmetric, so the centered quadratic term has zero
linear correlation with it. The sign change alters the conditional relationship
while leaving the population linear projection unchanged. This motivates
comparing the nonlinear MLP predictor with VAR and the VAR-based KMO baseline.

![MLP, VAR, and KMO scores on a nonlinear predictive relationship](docs/results/quadratic_model_comparison.png)

Rows compare the methods on the same series; columns show two series lengths.
The dashed line marks the true change and dots mark estimated changes. Each
panel uses its own score scale. The change is at 25% of the series length, with
10 variables, fitted lag 2, and window size 2,000.

| Method | Error, T=20,000 (% of T) | Error, T=10,000 (% of T) |
| --- | ---: | ---: |
| Cross-regime MLP | 0.100 | 0.100 |
| Cross-regime VAR | 32.650 | 53.600 |
| KMO VAR baseline | 32.600 | 32.700 |

MLP scores have a localized peak near the true boundary at both lengths, while
the linear alternatives peak far from it. Each model has its own score scale.

The next study will evaluate MLP across repeated datasets and training seeds,
and add a comparable three-method experiment on linear data. A controlled
validation study will need equal training-data budgets and matched temporal
allocations.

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
