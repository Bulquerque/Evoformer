"""Rebuild the two paired comparisons from archived scores."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from evoformer.composition import contrasts
from evoformer.study import summarize

root = Path(__file__).resolve().parents[1]
with (root/"results/pilot/scores.csv").open() as f:
    search = summarize(list(csv.DictReader(f)))["by_task"]
composition = contrasts(root/"results/composition.csv")
order = ["friedman", "threshold", "linear", "diabetes", "null"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
for ax, title, vals, limits in zip(axes, ["A    Shared residual / parallel", "B    Calibrated / unguided"],
        [[composition[t] for t in order], [search[t]["calibrated"] for t in order]],
        [(-16, 8), (-10, 46)]):
    ax.axvline(0, color="#424b52", lw=1)
    ax.set_xlim(*limits)
    ax.set_title(title, loc="left", pad=15, fontsize=12)
    for i, v in enumerate(vals):
        x = 100*(v-1)
        c = "#00675b" if x < 0 else "#a74214"
        ax.plot([0, x], [i, i], color=c, lw=2)
        ax.scatter(x, i, color=c, s=45)
        ax.annotate(f"{x:+.2f}%", (x, i), xytext=(7, 6), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Relative change in test RMSE (%)", labelpad=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_yticks(range(5), ["Friedman 1", "Threshold", "Linear", "Diabetes", "Noise"])
    ax.set_ylim(4.6, -.7)
fig.subplots_adjust(left=.12, top=.8, bottom=.21, wspace=.13)
fig.text(.12,.93,"Evoformer   /   Exploratory paired comparisons",fontsize=15,weight="bold")
fig.text(.12,.045,"Three seeds per task. Negative values favor the numerator. Panels use different scales.", fontsize=10)
fig.savefig(root/"docs/comparisons.png", dpi=180)
