# Experiment scripts

Run scripts from the repository root after completing the [setup](../README.md#setup).
Settings are constants near the top of each script.

## Initial run

In `run_causal.py`, set:

```python
MODEL_CHOICES = ["VARModel"]
DEVICE = "cpu"
DEFAULT_SETUP_ONLY = True
RUN_FULL_REPLICATE_EXPERIMENT = False
```

Then run `python scripts/run_causal.py`. This uses the default dataset setup and
requires no neural-network library. Review window size, dataset length, and
candidate spacing before running larger experiments.

## Outputs

Output paths and save switches are configured in each script. Existing run
directories are preserved by creating numbered siblings.

The experiment runner saves score curves, sample series, and localization error
tables. Percentage error is `100 * abs(estimated_boundary - true_boundary) / T`,
where `T` is the series length. Candidate spacing limits localization resolution.

`hyperparameter_sweep.py` saves `raw_results.csv`, `ranking.csv`, and
`score_curves.png` under `outputs/model_hyperparameter_sweep/` by default,
subject to its save switches.
