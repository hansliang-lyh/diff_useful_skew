"""Plot gpu/diagnose.py runs: interp vs prob from the same starting point (benchmark17)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent

# fixed colors per run (identity, not rank)
RUNS = {
    "sizing": [("siz_interp", "interp (A sizing_interp)", "#2a6fdb"),
               ("siz_prob", "prob, same start", "#d9480f"),
               ("siz_A_prob", "prob after interp (A sizing_prob)", "#2b8a3e")],
    "topology": [("topo_interp", "interp (A topology_interp)", "#2a6fdb"),
                 ("topo_prob", "prob, same start", "#d9480f")],
}
PANELS = [("score", "hard contest score", None), ("swns", "hard setup WNS (ns)", None),
          ("stns", "hard setup TNS (ns)", "symlog"), ("area", "hard area / original", None),
          ("setup_lse", "soft setup LSE", None), ("churn", "nodes whose type changed / epoch", "log"),
          ("margin", "prob: top1 - top2 logit (mean)", None), ("grad", "mean |grad| of type param", "log")]


def smooth(y, w=25):
    if len(y) < w:
        return y
    k = np.ones(w) / w
    return np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


for stage, runs in RUNS.items():
    data = [(np.load(D / f"{name}.npz"), label, color) for name, label, color in runs if (D / f"{name}.npz").exists()]
    if not data:
        continue
    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    for ax, (key, title, scale) in zip(axes.flat, PANELS):
        for z, label, color in data:
            y = z[key].astype(float)
            if np.all(np.isnan(y)):
                continue
            x = np.arange(1, len(y) + 1)
            if key in ("churn", "score", "grad"):
                ax.plot(x, y, color=color, lw=0.6, alpha=0.25)
                ax.plot(x, smooth(np.nan_to_num(y)), color=color, lw=2, label=label)
            else:
                ax.plot(x, y, color=color, lw=2, label=label)
        ax.set_title(title, fontsize=11)
        if scale == "log":
            ax.set_yscale("log")
        elif scale == "symlog":
            ax.set_yscale("symlog", linthresh=1)
        ax.grid(alpha=0.25)
        ax.set_xlabel("epoch")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes.flat[0].legend(fontsize=9, frameon=False)
    fig.suptitle(f"benchmark17 {stage}: interp vs prob from the same starting point", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / f"4_diag_{stage}.png", dpi=110)
    print("wrote", OUT / f"4_diag_{stage}.png")


def figure(series, panels, title, path, vline=None):
    """series: [(label, color, dict-of-arrays)]"""
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.6))
    for ax, (key, name, scale) in zip(axes, panels):
        for label, color, z in series:
            y = np.asarray(z[key], dtype=float)
            if np.all(np.isnan(y)):
                continue
            x = np.arange(1, len(y) + 1)
            if key in ("churn", "score"):
                ax.plot(x, y, color=color, lw=0.5, alpha=0.2)
                y = smooth(np.nan_to_num(y))
            ax.plot(x, y, color=color, lw=1.8, label=label)
        if vline:
            ax.axvline(vline, color="#888", lw=1, ls="--")
        ax.set_title(name, fontsize=11)
        if scale == "log":
            ax.set_yscale("log")
        elif scale == "symlog":
            ax.set_yscale("symlog", linthresh=1)
        ax.grid(alpha=0.25)
        ax.set_xlabel("epoch")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(fontsize=8.5, frameon=False)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("wrote", path)


load = lambda n: dict(np.load(D / f"{n}.npz")) if (D / f"{n}.npz").exists() else None
P5 = [("score", "hard contest score", None), ("swns", "hard setup WNS (ns)", None),
      ("stns", "hard setup TNS (ns)", "symlog"), ("area", "hard area / original", None),
      ("churn", "type changes / epoch", "log"), ("margin", "prob: top1 - top2 logit", None)]

variants = [("interp", "#2a6fdb", "siz_interp"), ("prob bias 2 (current)", "#d9480f", "siz_prob"),
            ("prob bias 1", "#e8a33d", "siz_prob_bias1"), ("prob bias 0.5", "#2b8a3e", "siz_prob_bias05"),
            ("prob bias 0.25", "#0ca678", "siz_prob_bias025"), ("prob lr 0.05", "#862e9c", "siz_prob_lr005"),
            ("prob logit decay 0.3", "#868e96", "siz_prob_wd03")]
series = [(l, c, load(n)) for l, c, n in variants if load(n) is not None]
figure(series, P5, "benchmark17 sizing, same start, 2500 epochs: prob hyperparameters", OUT / "5_diag_prob_params.png")

a1, a2 = load("siz_interp"), load("siz_A_prob")
full = []
if a1 is not None and a2 is not None:
    full.append(("A: interp 2500 -> prob 2500", "#2a6fdb", {k: np.concatenate([a1[k], a2[k]]) for k in a1 if k != "meta"}))
for l, c, n in [("prob only, bias 2", "#d9480f", "full_prob_bias2"), ("prob only, bias 0.5", "#2b8a3e", "full_prob_bias05")]:
    if load(n) is not None:
        full.append((l, c, load(n)))
p1 = load("siz_prob")
for l, c, n in [("prob 2500 -> restart (bias 1.5) prob 2500", "#e8a33d", "restart_b15"),
                ("prob 2500 -> restart (bias 0.5) prob 2500", "#862e9c", "restart_b05")]:
    if p1 is not None and load(n) is not None:
        z = load(n)
        full.append((l, c, {k: np.concatenate([p1[k], z[k]]) for k in z if k != "meta"}))
if full:
    figure(full, P5, "benchmark17 full sizing stage (5000 epochs): two-phase A vs prob only", OUT / "6_diag_full_sizing.png",
           vline=2500)
