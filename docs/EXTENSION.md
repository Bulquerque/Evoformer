# Offline real-data extension

This optional exploratory experiment uses the datasets distributed with statsmodels. Install statsmodels alongside the project's tested dependencies, then run from the release directory:

```bash
python -m evoformer.extension results/extension-rerun
```

The output directory must not exist. Defaults are 16 search evaluations, seeds 11, 29 and 47, and 63 diagnostic permutations. Each dataset uses a paired 70/30 random row split per seed. All five arms receive the same training and test rows. Search and diagnostics receive training data only. The test response is used solely for scoring.

| Dataset | Response | Predictors |
| --- | --- | --- |
| Engel | Food expenditure | Income |
| Fair | Measure of time spent in extramarital affairs | Remaining demographic and survey variables |
| RAND HIE | Physician visits | Remaining insurance and health variables |

The experiment compares unguided search, bandit guidance, calibrated guidance, ridge regression and extra trees. Search budgets are matched across search arms; baseline compute is not matched. Scores are held-out RMSE. The summary reports geometric mean ratios to unguided search, first across seeds within each dataset, then equally across datasets. Lower ratios indicate lower error. CPU time includes fitting and prediction.

These are small, reused public datasets with overlapping train/test rows across seeds. RAND HIE uses a fixed random sample of 1,000 rows from 20,190 with seed 2026. Its records can include repeated observations of individuals, so row splits may share individuals across training and test sets. Engel is relatively small. The visit count is evaluated with ordinary RMSE. The experiment is exploratory and cannot establish general superiority or performance on unseen benchmarks. Dataset fingerprints, dependency versions, per-run scores and search traces are recorded in the output.

## Recorded run

Geometric mean RMSE ratios to unguided search were 0.9947 for bandit, 0.9904 for calibrated, 1.0033 for ridge and 1.1091 for extra trees. These descriptive results have no independent external validation. Two scikit-learn convergence warnings occurred during fitting. See `results/extension/` for the underlying scores and traces.
