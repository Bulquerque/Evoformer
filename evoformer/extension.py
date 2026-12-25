"""Offline exploratory regression on packaged statsmodels datasets."""
import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import process_time

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .study import ARMS, fit_arm, summarize

# Explicit target names prevent accidental inclusion of the response in features.
DATASETS = {"engel": "foodexp", "fair": "affairs", "randhie": "mdvis"}


def load_dataset(name):
    import statsmodels.datasets as datasets

    target = DATASETS[name]
    frame = getattr(datasets, name).load_pandas().data
    if name == "randhie":
        indices = np.sort(np.random.default_rng(2026).choice(len(frame), 1000, replace=False))
        frame = frame.iloc[indices]
    columns = {str(c).lower(): c for c in frame.columns}
    target_col = columns[target.lower()]
    y = frame[target_col].to_numpy(dtype=float)
    features = frame.drop(columns=[target_col])
    x = features.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Nonfinite data in {name}")
    digest = hashlib.sha256(np.column_stack((x, y)).astype("<f8").tobytes()).hexdigest()
    return x, y, {"target": str(target_col), "features": list(map(str, features.columns)),
                  "n": len(y), "sha256": digest}


def run(folder, budget=16, seeds=(11, 29, 47), permutations=63):
    seeds = tuple(seeds)
    if budget < 4 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use unique seeds and budget >= 4")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    meta = {"python": platform.python_version(), "budget": budget, "seeds": seeds,
            "permutations": permutations, "test_fraction": .3, "datasets": {},
            "dependencies": {k: version(k) for k in
                             ("statsmodels", "scikit-learn", "numpy", "scipy", "threadpoolctl")}}
    rows = []
    with threadpool_limits(1), (folder / "scores.csv").open("w", newline="") as f, (
            folder / "graphs.jsonl").open("w") as traces:
        writer = csv.DictWriter(f, fieldnames=["task", "seed", "arm", "rmse", "cpu_s", "graph"])
        writer.writeheader()
        for task in DATASETS:
            x, y, info = load_dataset(task)
            meta["datasets"][task] = info
            for seed in seeds:
                train, test = train_test_split(np.arange(len(y)), test_size=.3, random_state=seed)
                for arm in ARMS:
                    start = process_time()
                    model, record = fit_arm(x[train], y[train], seed, arm, budget, permutations)
                    pred = np.asarray(model.predict(x[test]))
                    cost = process_time() - start
                    if pred.shape != y[test].shape or not np.isfinite(pred).all():
                        raise ValueError("Invalid predictions")
                    row = dict(task=task, seed=seed, arm=arm,
                               rmse=float(np.sqrt(np.mean((pred-y[test])**2))),
                               cpu_s=cost, graph=record.get("graph_hash", ""))
                    writer.writerow(row)
                    rows.append(row)
                    if record:
                        traces.write(json.dumps(dict(task=task, seed=seed, arm=arm,
                                                     search=record), allow_nan=False) + "\n")
    (folder / "design.json").write_text(json.dumps(meta, indent=2))
    (folder / "summary.json").write_text(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--permutations", type=int, default=63)
    args = parser.parse_args()
    run(args.output, args.budget, permutations=args.permutations)
