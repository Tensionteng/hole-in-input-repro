#!/usr/bin/env python
"""Plot fill-quality sweeps for one fixed content-preserving interface.

The S37 sweep resets the input-patch embedding before computing each clean
reference and normalises every interface by its own clean forecast. The main
figure reports six held-out datasets; --insample reports the three training
datasets with the same four-mechanism layout.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", "..", "experiments"))
SW = {}
for filename in ("own_insample.json", "own_held_a.json", "own_held_b.json", "own_held_c.json"):
    with open(os.path.join(EXP, "s37_capbreadth", filename), encoding="utf-8") as f:
        SW.update(json.load(f)["sweep"])

AL = (0.0, 0.25, 0.5, 0.75, 1.0)
DS_IN = ("ETTh1", "ETTm1", "weather")
DS_OUT = ("ETTh2", "ETTm2", "electricity", "traffic", "exchange", "illness")
MECHS = [("mcar", "scattered dropout", 0.05), ("block", "block outage", 0.1),
         ("mnar_high", "value censoring", 1.0), ("mnar_extreme", "extreme censoring", 0.5)]
RATE = 0.7
INSAMPLE = "--insample" in sys.argv
DATASETS = DS_IN if INSAMPLE else DS_OUT

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 200,
})

C_NATIVE = "#c0392b"
C_DUAL = "#2c6fad"


def curve(iface, mech):
    """Median across datasets of the within-dataset median own-clean relMSE."""
    values = []
    for alpha in AL:
        records = [SW[f"{d}|{mech}|{RATE}|{alpha}|{iface}"]["median_own"]
                   for d in DATASETS]
        assert len(records) == len(DATASETS)
        values.append(np.median(records))
    return np.array(values)


fig, axes = plt.subplots(1, len(MECHS), figsize=(7.05, 2.3),
                         sharex=True, squeeze=False)
for index, (ax, (mech, title, tick_step)) in enumerate(zip(axes[0], MECHS)):
    native = curve("native", mech)
    dual = curve("dual", mech)
    ax.axhline(1.0, color="k", ls=":", lw=0.7, zorder=1)
    l1, = ax.plot(AL, native, "-s", color=C_NATIVE, lw=1.6, ms=3.4, zorder=3)
    l2, = ax.plot(AL, dual, "-^", color=C_DUAL, lw=1.6, ms=3.6, zorder=3)
    ax.set_title(f"({chr(97 + index)}) {title}")
    ax.set_xlabel(r"imputation quality $\alpha$")
    ax.set_xticks([0, 0.5, 1.0])
    ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.margins(x=0.06)
    lo, hi = dual[-1], native[-1]
    if hi - lo > 0.02:
        ax.annotate("", xy=(1.0, hi), xytext=(1.0, lo),
                    arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.9))
        ax.text(0.94, (hi + lo) / 2, f"{100 * (hi - lo) / max(hi - 1, 1e-9):.0f}%",
                ha="right", va="center", fontsize=7.5, color="0.2",
                bbox=dict(fc="white", ec="none", pad=0.6))
axes[0][0].set_ylabel("Median relMSE vs own clean")
heading = ("Three training datasets: median across datasets" if INSAMPLE
           else "Six held-out datasets: median across datasets")
fig.suptitle(heading, fontsize=8.5, y=0.995)
fig.legend([l1, l2], ["declared path (content zeroed)", "declared path + content restored"],
           loc="lower center", ncol=2, frameon=False, handlelength=1.8,
           bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(pad=0.35, w_pad=1.1, rect=(0, 0.09, 1, 0.88))
out = os.path.join(HERE, "app_cap_full.pdf" if INSAMPLE else "fig_cap.pdf")
fig.savefig(out, format="pdf", bbox_inches="tight")
print("wrote", out)
