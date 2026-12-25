"""Fixed graph contrasts. No search and no test-time choice of a winner."""
import csv
from pathlib import Path
from time import process_time
import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from .graph import GraphSpec, GraphNode, GraphModel
from .study import data, TASKS


def structures():
    a = GraphNode("trend", "base", kind="ridge")
    params = {"max_depth": 5, "min_samples_leaf": 5}
    b = GraphNode("tree", "base", kind="tree", params=params)
    c = GraphNode("tree", "residual", parents=("trend",), kind="tree", params=params)
    d = GraphNode("combine", "stack", parents=("trend", "tree"))
    direct = GraphNode("tree", "base", parents=("trend",), kind="tree", params=params)
    return {name: GraphSpec(nodes, nodes[-1].id) for name, nodes in
            [("linear", (a,)), ("tree", (b,)), ("residual", (a, c)),
             ("parallel", (a, b, d)), ("augmented", (a, direct, d)), ("shared", (a, c, d))]}


def run(path):
    with threadpool_limits(1), Path(path).open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "seed", "architecture", "rmse", "cpu_s", "graph"])
        for task in TASKS:
            for seed in (11, 29, 47):
                x, y = data(task, seed)
                tr, te = train_test_split(np.arange(len(y)), test_size=.3, random_state=seed)
                for name, spec in structures().items():
                    start = process_time()
                    m = GraphModel(spec, random_state=seed, n_folds=2).fit(x[tr], y[tr])
                    p = m.predict(x[te])
                    cpu = process_time() - start
                    if p.shape != y[te].shape or not np.isfinite(p).all():
                        raise ValueError("Invalid prediction")
                    w.writerow([task, seed, name, np.sqrt(np.mean((y[te]-p)**2)),
                                cpu, spec.fingerprint()])


def contrasts(path):
    import pandas as pd
    table = pd.read_csv(path, keep_default_na=False)
    p = table.pivot(index=["task", "seed"], columns="architecture", values="rmse")
    if (len(p) != 15 or set(p.columns) != set(structures()) or
            set(p.index) != {(t, s) for t in TASKS for s in (11, 29, 47)} or
            not (p > 0).all().all() or not np.isfinite(p.values).all()):
        raise ValueError("Invalid composition experiment")
    return np.exp(np.log(p["shared"]/p["parallel"]).groupby(level="task").mean())


if __name__ == "__main__":
    import sys
    run(sys.argv[1])
    print(contrasts(sys.argv[1]))
