"""Convergence plots from the [train] lines of the GPU flow logs (one point per 100 epochs)."""
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Inputs (run logs, leaderboard CSV) live in data/; the PNGs are written next to this script.
S = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent

# Reference palette (dataviz skill, light mode).
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})

STAGE_OFFSET = {"topology_interp": 0, "sizing_interp": 2000, "sizing_prob": 4500}
LINE = re.compile(r"\[train\] (\w+) epoch +(\d+)/\d+ soft J=(\S+) setupLSE=(\S+) area=(\S+)(?: hard score=(\S+) \(best (\S+) @ (\d+)\))?")


def parse(log):
    points = []
    for line in open(log):
        m = LINE.search(line)
        if m:
            stage, epoch = m.group(1), int(m.group(2))
            points.append(dict(stage=stage, epoch=epoch, x=STAGE_OFFSET[stage] + epoch,
                               J=float(m.group(3)), lse=float(m.group(4)), area=float(m.group(5)),
                               hard=float(m.group(6)) if m.group(6) else None,
                               best=float(m.group(7)) if m.group(7) else None,
                               best_at=int(m.group(8)) if m.group(8) else None))
    text = open(log).read()
    init_area = float(re.search(r"\narea\s+(\S+)", text).group(1))
    final = re.search(r"score = (\S+)", text)
    return points, init_area, float(final.group(1)) if final else None


def rank1_scores():
    # The contest leaderboard sheet is not redistributed; without it the rank1 lines are omitted.
    if not (S / "sheet/sheet.csv").exists():
        return {}
    rows = list(csv.reader(open(S / "sheet/sheet.csv", encoding="utf-8")))
    out, rank = {}, None
    for r in rows[1:]:
        if r[19].strip():
            rank = int(r[19])
        if rank == 1 and len(r) > 20 and r[20].strip():
            v = [float(x) for x in r[21:36]]
            ratio = lambda value, initial: 1 - value / initial if initial else 0.0
            setup = ratio(v[9], v[2]) + ratio(v[8], v[1])
            hold = ratio(v[12], v[5]) + ratio(v[11], v[4])
            out[r[20]] = 0.7 * setup + 0.15 * hold + 0.15 * ratio(v[14], v[7])
    return out


old = {c: S / f"gpu_all/{c}.log" for c in ("benchmark17", "benchmark18", "testcase1", "benchmark13")}
old["benchmark19"], old["benchmark20"] = S / "b19_gpu.log", S / "b20_gpu.log"
margin = {c: S / f"exp/B_cleanup_margin/{c}.log" for c in ("benchmark17", "benchmark18", "benchmark19", "benchmark20")}
rank1 = rank1_scores()

# --- Figure 1: hard score during sizing_prob --------------------------------------------
cases = ["benchmark17", "benchmark18", "benchmark19", "benchmark20", "testcase1", "benchmark13"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), constrained_layout=True)
for ax, case in zip(axes.flat, cases):
    runs = [("old GPU run", old[case], SERIES[0])]
    if case in margin and margin[case].exists():
        runs.append(("+ margin 0.01", margin[case], SERIES[1]))
    for label, log, color in runs:
        points, _, final = parse(log)
        prob = [p for p in points if p["stage"] == "sizing_prob"]
        xs, ys = [p["epoch"] for p in prob], [p["hard"] for p in prob]
        ax.plot(xs, ys, color=color, linewidth=2, label=label)
        best = prob[-1]
        ax.plot([best["best_at"]], [best["best"]], "o", markersize=8, color=color,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
        right = best["best_at"] < 1500
        ax.annotate(f"best {best['best']:.4f}", (best["best_at"], best["best"]), textcoords="offset points",
                    xytext=(10 if right else -10, -14), ha="left" if right else "right", fontsize=9, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none"), zorder=6)
    if case in rank1:
        ax.axhline(rank1[case], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.annotate(f"rank1 {rank1[case]:.4f}", (0.99, rank1[case]), xycoords=("axes fraction", "data"),
                    textcoords="offset points", xytext=(0, 4), ha="right", fontsize=9, color=INK2)
        low, high = ax.get_ylim()
        ax.set_ylim(low, max(high, rank1[case]) + 0.25 * (max(high, rank1[case]) - low))
    ax.set_title(case, loc="left")
    ax.set_xlabel("sizing_prob epoch")
    ax.set_xlim(0, 2550)
axes.flat[0].set_ylabel("contest score of hard choices")
axes.flat[3].set_ylabel("contest score of hard choices")
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=2)
fig.suptitle("sizing_prob hard score: jumps instead of settling  (dot = kept checkpoint; line sampled every 100 epochs)",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.savefig(OUT / "1_sizing_prob_hard_score.png", dpi=130)

# --- Figure 2: soft objective terms across all three stages (old GPU runs) ---------------
large = ["benchmark17", "benchmark18", "benchmark19", "benchmark20"]
fig, (top, bottom) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, constrained_layout=True)
for case, color in zip(large, SERIES):
    points, init_area, _ = parse(old[case])
    xs = [p["x"] for p in points]
    top.plot(xs, [p["lse"] for p in points], color=color, linewidth=2, label=case)
    bottom.plot(xs, [p["area"] / init_area for p in points], color=color, linewidth=2, label=case)
for ax in (top, bottom):
    for stage, start in STAGE_OFFSET.items():
        if start:
            ax.axvline(start, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
for stage, start in STAGE_OFFSET.items():
    top.annotate(stage, (start + 40, 1.0), xycoords=("data", "axes fraction"), va="top", fontsize=9, color=INK2)
top.set_ylabel("soft setup LSE (0 = no violation)")
bottom.set_ylabel("soft area / original area")
bottom.set_xlabel("epoch (stages back to back)")
bottom.set_xlim(0, 7300)
top.legend(loc="lower right", ncol=4)
top.set_title("Soft objective: setup LSE climbs toward 0 while area falls; each stage restarts the trade-off",
              loc="left")
fig.savefig(OUT / "2_soft_terms_all_stages.png", dpi=130)

# --- Figure 3: what drives "convergence": the schedules ---------------------------------
epochs = list(range(2500))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
axes[0].plot(epochs, [0.2 * 0.998 ** e for e in epochs], color=SERIES[0], linewidth=2)
axes[0].set_title("logit learning rate (per run)", loc="left")
axes[0].annotate(f"{0.2 * 0.998 ** 2499:.4f} at the end", (2499, 0.2 * 0.998 ** 2499), textcoords="offset points",
                 xytext=(-4, 10), ha="right", fontsize=9, color=INK2)
progress = [e / 4999 for e in range(5000)]
axes[1].plot(range(5000), [0.8 * (0.1 / 0.8) ** t for t in progress], color=SERIES[0], linewidth=2)
axes[1].set_title("setup tau / |WNS0| over sizing", loc="left")
axes[1].annotate("ends at 0.1: larger than\nthe residual violations", (4999, 0.1), textcoords="offset points",
                 xytext=(-4, 14), ha="right", fontsize=9, color=INK2)
axes[2].plot(range(5000), [4 * (80 / 4) ** t for t in progress], color=SERIES[0], linewidth=2)
axes[2].set_title("soft-n sharpness K over sizing", loc="left")
for ax in axes:
    ax.set_xlabel("epoch")
fig.suptitle("The schedules: the step size is ~1% of its start after 2500 epochs, so the curves flatten by decay",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.savefig(OUT / "3_schedules.png", dpi=130)
print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
