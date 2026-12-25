"""Read-only consistency checks for the bundled evidence."""
import csv
import json
from pathlib import Path
import numpy as np
from .study import summarize, TASKS, ARMS
from .graph import GraphSpec


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit(folder):
    design = json.loads((folder/"design.json").read_text())
    rows = read_csv(folder/"scores.csv")
    tasks = tuple(design.get("datasets", TASKS))
    keys = {(task, seed, arm) for task in tasks for seed in design["seeds"] for arm in ARMS}
    index = {(r["task"], int(r["seed"]), r["arm"]): r for r in rows}
    check(keys == set(index) and len(keys) == len(rows), "Missing/duplicate scores")
    summary = summarize(rows)
    expected = json.loads((folder/"summary.json").read_text())
    for task in tasks + ("geomean",):
        left, right = ((summary["geomean"], expected["geomean"]) if task == "geomean"
                       else (summary["by_task"][task], expected["by_task"][task]))
        for arm in ARMS:
            np.testing.assert_allclose(left[arm], right[arm], rtol=1e-12)
    pending = {k for k in index if k[-1] in ARMS[:3]}
    guided = active = routes = hints = complex_graphs = retries = same = 0
    for line in (folder/"graphs.jsonl").read_text().splitlines():
        r = json.loads(line)
        k = (r["task"], r["seed"], r["arm"])
        pending.remove(k)
        trace = r["search"]
        spec = GraphSpec.from_dict(trace["graph"])
        check(spec.fingerprint() == index[k]["graph"] == trace["graph_hash"], "Graph mismatch")
        check(trace["evaluated"] == design["budget"], "Budget incomplete")
        complex_graphs += len(spec.nodes) > 1
        if k[-1] == "calibrated":
            same += index[k]["graph"] == index[(*k[:2], "bandit")]["graph"]
        for entry in trace["history"]:
            if entry["status"] == "diagnostic_calibration":
                guided += 1
                active += entry["strength"] > 0
            if entry["status"] == "ok":
                routes += entry["contextual_route"]
                hints += entry["residual_hint"]
                retries += entry["proposal_attempts"] > 1
    check(not pending, "Missing trace")
    return dict(fits=len(rows), multi_node=complex_graphs, probes=guided, positive=active,
                contextual_routes=routes, residual_hints=hints, retried=retries,
                same_as_bandit=same)


def historical(folder):
    import pandas as pd
    ref = pd.read_csv(folder/"all_comparisons.csv", keep_default_na=False)
    for file, a, b in [("val_runs", "best_gate", "legacy"),
                       ("prospective_stress_runs", "Guarded_Evo", "Legacy_Evo")]:
        data = pd.read_csv(folder/(file+".csv"), keep_default_na=False).rename(
            columns={"model": "mode", "cpu_s": "cpu_seconds"})
        stage = "current-cycle validation" if file == "val_runs" else "new synthetic stress"
        target = ref[(ref.stage == stage) & (ref.challenger == a) & (ref.reference == b)].iloc[0]
        for col, field in [("rmse", "ratio"), ("cpu_seconds", "cpu_ratio")]:
            p = data.pivot(index=["task", "seed"], columns="mode", values=col)[[a, b]]
            check((p > 0).all().all(), "Invalid pair")
            logs = np.log(p[a]/p[b]).groupby(level="task").mean()
            check(len(logs) == target.tasks, "Task count")
            np.testing.assert_allclose(np.exp(logs.mean()), target[field], rtol=1e-10)
            print(file, field, round(np.exp(logs.mean()), 6))


if __name__ == "__main__":
    for name in ("control19", "pilot", "extension"):
        print(name, audit(Path("results")/name))
    historical(Path("results/v34"))
    from .composition import contrasts
    values = contrasts("results/composition.csv")
    print("shared / parallel", values.to_dict(), np.exp(np.log(values).mean()))
