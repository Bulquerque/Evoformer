"""Replay the paper from a source checkout and compare every non-timing score."""
import argparse
import csv
from pathlib import Path
import numpy as np

from . import study, composition, extension
from .audit_study import audit, historical


def compare(actual, expected):
    def read(path):
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"Empty results in {path}")
        index = {(r["task"], r["seed"], r.get("arm", r.get("architecture"))): r for r in rows}
        if len(index) != len(rows):
            raise ValueError(f"Duplicate results in {path}")
        return index
    a, b = read(actual), read(expected)
    if a.keys() != b.keys():
        raise ValueError(f"Unpaired results in {actual}")
    for key, row in a.items():
        if row["graph"] != b[key]["graph"]:
            raise ValueError(f"Graph changed at {key}")
        x, y = float(row["rmse"]), float(b[key]["rmse"])
        if not (np.isfinite(x) and np.isfinite(y) and np.isclose(x, y, rtol=1e-10, atol=1e-12)):
            raise ValueError(f"RMSE mismatch at {key}: {x}, {y}")
    return len(a)


def replay(output, reference):
    output.mkdir(parents=True, exist_ok=False)
    total = 0
    for name, permutations in [("control19", 19), ("pilot", 63), ("extension", 63)]:
        target = output/name
        runner = extension.run if name == "extension" else study.run
        runner(target, permutations=permutations)
        print(name, audit(target), flush=True)
        total += compare(target/"scores.csv", reference/name/"scores.csv")
    composition.run(output/"composition.csv")
    total += compare(output/"composition.csv", reference/"composition.csv")
    historical(reference/"v34")
    print(f"Verified {total} paired rows. CPU times excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", default=Path("results"), type=Path)
    options = parser.parse_args()
    replay(options.output, options.reference)
