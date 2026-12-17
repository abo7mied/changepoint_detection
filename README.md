# Changepoint Detection Method

This repository focuses on estimating the location of a single change in a
multivariate time series, assuming a change is present.

We propose a model-agnostic framework combining **forward–backward prediction**
and **within-regime normalization**. At each candidate boundary, we fit models in
the left and right windows. Forward–backward scoring evaluates the left model on
the right window and the right model on the left window. Normalization divides
each cross-window prediction error by the same model's error within its own
window, measuring the relative loss of predictive accuracy across the boundary.
The candidate with the highest combined score is the estimated change location.

Experiments compare one-direction and two-direction scoring, with and without
normalization, using VAR, MLP, RNN, and autoencoder models. We also compare against
the KMO VAR-score baseline based on [Kirch, Muhsal, and Ombao (2015)](#references),
using synthetic causal and spectral changes and seizure EEG data.

## Repository structure

```text
changepoint_detection/
├── scripts/      Run and configure experiments
├── src/cpd/      Detection methods, models, and experiment utilities
├── tests/        Automated tests
└── dataset/      EEG download script and local data
```

See the [script guide](scripts/README.md) for configuration and outputs, and the
[package guide](src/cpd/README.md) for implementation details.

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
CSVs in `dataset/seizure_eeg/raw/`. See the [download script](dataset/seizure_eeg/raw/download.sh).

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
