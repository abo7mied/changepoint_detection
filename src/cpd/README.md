# CPD package

Reusable code shared by the [experiment scripts](../../scripts/).

| Module | Role |
| --- | --- |
| `methods/` | Cross-regime detector and KMO VAR-score baseline |
| `models.py` | VAR, MLP, RNN, and autoencoder wrappers |
| `data/` | Synthetic generators and EEG loaders |
| `experiments/` | Dataset and experiment configurations |
| `design.py` | Competitor configurations and candidate grids |
| `runner.py` | Experiment execution |
| `results.py` | Result records and summaries |
| `plotting.py` | Figures and heatmaps |
| `saving.py` | Output paths and file writing |

The scripts assemble configurations and pass them to the shared runner, which
loads or generates data, evaluates detectors, and saves results.

The cross-regime detector takes a series shaped `(time_points, variables)` and
returns an estimated boundary and candidate scores. It selects the candidate with
the highest score. A boundary `tau` separates `X[:tau]` from `X[tau:]`.
