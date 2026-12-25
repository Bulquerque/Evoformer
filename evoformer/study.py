"""Paired, offline regression pilot. Test targets stay outside model selection."""
from dataclasses import replace
from pathlib import Path
from time import process_time
import argparse
import csv
import json
import platform
from importlib.metadata import version

import numpy as np
from sklearn.datasets import load_diabetes, make_friedman1
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from . import GrowthConfig, morphogenetic_search, reproducible_morphogenesis_config

TASKS = ("linear", "friedman", "threshold", "null", "diabetes")
ARMS = ("unguided", "bandit", "calibrated", "ridge", "extra_trees")


def data(task, seed):
    if task == "diabetes":
        return load_diabetes(return_X_y=True, scaled=False)
    if task == "friedman":
        return make_friedman1(440, 8, noise=1, random_state=seed)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(440, 8))
    noise = rng.normal(size=len(x))
    y = {"linear": 2*x[:, 0] - x[:, 1] + .3*noise,
         "threshold": np.where(x[:, 0] > 0, x[:, 1], -x[:, 1]) + .2*noise,
         "null": noise}[task]
    return x, y


def fit_arm(x, y, seed, arm, budget, permutations=63):
    if arm == "ridge":
        return Ridge().fit(x, y), {}
    if arm == "extra_trees":
        return ExtraTreesRegressor(n_estimators=80, random_state=seed, n_jobs=1).fit(x, y), {}
    if arm not in ARMS:
        raise ValueError(arm)
    growth = GrowthConfig(max_evaluations=budget, rounds=budget, proposals_per_round=4,
                          max_nodes=8, n_folds=2, random_state=seed,
                          bases=("ridge", "tree", "extra_tree"))
    cfg = reproducible_morphogenesis_config(growth=growth, permutations=permutations,
                                            base_seed_pool=growth.bases)
    if arm != "calibrated":
        cfg = replace(cfg, arm="random" if arm == "unguided" else "guided",
                      use_mutation_bandit=arm == "bandit", diagnostics_enabled=False,
                      diagnostic_calibration="none", contextual_override_probability=0.)
    out = morphogenetic_search(x, y, config=cfg)
    return out.model, out.to_dict()


def summarize(rows):
    """Check complete blocks before averaging log ratios within and across tasks."""
    blocks = {}
    for row in rows:
        block = blocks.setdefault((row["task"], row["seed"]), {})
        value = float(row["rmse"])
        if not np.isfinite(value) or value <= 0 or row["arm"] in block:
            raise ValueError("Invalid or duplicate score")
        block[row["arm"]] = value
    if not blocks or any(set(b) != set(ARMS) for b in blocks.values()):
        raise ValueError("Incomplete paired block")
    ratios = {}
    for task in sorted({k[0] for k in blocks}):
        scores = [v for k, v in blocks.items() if k[0] == task]
        ratios[task] = {a: float(np.exp(np.mean([np.log(v[a]/v["unguided"])
                                                for v in scores]))) for a in ARMS}
    return {"by_task": ratios, "geomean": {
        a: float(np.exp(np.mean([np.log(v[a]) for v in ratios.values()]))) for a in ARMS}}


def run(folder, budget=16, seeds=(11, 29, 47), permutations=63):
    seeds = tuple(seeds)
    if budget < 4 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use unique seeds and budget >= 4")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(python=platform.python_version(), budget=budget, seeds=seeds, permutations=permutations,
                dependencies={k: version(k) for k in
                              ("scikit-learn", "numpy", "scipy", "threadpoolctl")})
    (folder/"design.json").write_text(json.dumps(meta, indent=2))
    rows = []
    with threadpool_limits(1), (folder/"scores.csv").open("w", newline="") as f, (
            folder/"graphs.jsonl").open("w") as traces:
        for task in TASKS:
            for seed in seeds:
                x, y = data(task, seed)
                train, test = train_test_split(np.arange(len(y)), test_size=.3, random_state=seed)
                for arm in ARMS:
                    start = process_time()
                    model, record = fit_arm(x[train], y[train], seed, arm, budget, permutations)
                    pred = model.predict(x[test])
                    cost = process_time() - start
                    if pred.shape != y[test].shape or not np.isfinite(pred).all():
                        raise ValueError("Invalid predictions")
                    row = dict(task=task, seed=seed, arm=arm,
                               rmse=float(np.sqrt(np.mean((pred-y[test])**2))),
                               cpu_s=cost, graph=record.get("graph_hash", ""))
                    if not rows:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
                    if record:
                        traces.write(json.dumps(dict(task=task, seed=seed, arm=arm,
                                                     search=record), allow_nan=False)+"\n")
    (folder/"summary.json").write_text(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--permutations", type=int, default=63)
    args = parser.parse_args()
    run(args.output, args.budget, permutations=args.permutations)
