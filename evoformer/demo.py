"""Reproducible smoke benchmark. Run: python -m evoformer.demo"""
from __future__ import annotations
import json
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.exceptions import ConvergenceWarning
from .evolution import EvoformerRegressor, EvoformerModel, SearchConfig
from .specs import Base, Wrap


def main():
    X, y = make_friedman1(n_samples=420, n_features=10, noise=1.0, random_state=2026)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=800)
    baselines = {
        "Ridge": Ridge(),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=32, max_depth=7, random_state=42, n_jobs=1),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=50, random_state=42),
        "Evoformer_manual_stack": EvoformerModel(Wrap("stack", (
            Base("ridge"), Base("extra_forest", {"n_estimators": 32}), Base("hist_boost")
        ), {"alpha": 2.0})),
        "Evoformer_evolution": EvoformerRegressor(SearchConfig(population_size=10, generations=3, max_nodes=8, max_depth=3,
                                             base_kinds=("hist_boost", "ridge", "forest", "extra_tree", "knn", "rbf", "neuron"),
                                             wrapper_kinds=("stack", "average", "blend", "bag", "boost", "residual", "chain"),
                                             random_state=77)),
    }
    outcome = {"dataset": "Friedman1", "train_rows": len(y_train), "test_rows": len(y_test),
               "test_policy": "Untouched test split; search uses training only", "results": {}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for name, model in baselines.items():
            start = time.perf_counter()
            model.fit(X_train, y_train)
            fit_time = time.perf_counter()-start
            start = time.perf_counter()
            pred = model.predict(X_test)
            predict_time = time.perf_counter()-start
            outcome["results"][name] = {"rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
                                        "r2": float(r2_score(y_test, pred)),
                                        "fit_seconds": round(fit_time, 4), "predict_seconds": round(predict_time, 5)}
    evo = baselines["Evoformer_evolution"]
    outcome["evoformer_best"] = evo.best_spec_.to_dict()
    outcome["evoformer_best_tree"] = evo.report()["best_tree"]
    outcome["evoformer_candidates_evaluated"] = len(evo.candidates_)
    dest = Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "benchmark.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    (dest / "search_log.json").write_text(json.dumps(evo.report(), indent=2), encoding="utf-8")
    print(json.dumps(outcome, indent=2))
    return outcome

if __name__ == "__main__":
    main()
