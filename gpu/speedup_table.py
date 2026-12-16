#!/usr/bin/env python3
"""Tables and figures for the CPU-vs-GPU speedup study (gpu/speedup.sh).

Usage: python gpu/speedup_table.py <out_dir> [--load-max 8]

Reads <out>/<phase>/<config>/<case>.r<k>.{log,meta} for whichever phases
exist and writes, next to them:
  <out>/SPEEDUP.md           markdown tables (paste into the paper notes)
  <out>/speedup_<phase>.csv  one row per run
  <out>/fig_*.png / .pdf     figures

Per-epoch time of a stage family (topology = topology_interp + topology_prob,
sizing = sizing_interp + sizing_prob) is the summed [TIME] stage time divided
by the summed epochs. On the GPU that stage time includes the trainer's
start-up and the graph export/import; the pure training loop ("loop") comes
from train.py's own "[train] <stage> done" lines and is reported separately.
Speedups use the stage time, the conservative number.
"""
import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

CASE_ORDER = ["testcase0", "testcase1", "testcase2", "testcase3", "testcase4", "benchmark3",
              "benchmark7", "benchmark13", "benchmark16", "benchmark17", "benchmark18",
              "benchmark19", "benchmark20"]
FAMILIES = {"topology": ("topology_interp", "topology_prob"),
            "sizing": ("sizing_interp", "sizing_prob")}
CPU_COLOR, GPU_COLOR = "#f47230", "#257de0"   # categorical slots 2 (orange) and 1 (blue)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

TIME_RE = re.compile(r"^\[TIME\] stage=(\S+)(.*)$")
KV_RE = re.compile(r"(\w+)=(-?[\d.]+(?:e[-+]?\d+)?)")
TRAIN_RE = re.compile(r"^\[train\] (\S+) done: ([\d.]+)s")
SCORE_RE = re.compile(r"^score = ([\d.]+)")
PATHS_RE = re.compile(r"datapaths=(\d+)")
GRAPH_RE = re.compile(r"\(stage=(\S+) epochs=\d+ G=(\d+) P=(\d+)\)")
FINAL_RE = re.compile(r"^(setup|hold)\s+(TNS|WNS)\s+(\S+)\s+(\S+)")


def parse_log(path):
    r = dict(stage={}, loop={}, graph={}, score=None, datapaths=None, final={})
    for line in path.read_text(errors="replace").splitlines():
        if m := TIME_RE.match(line):
            r["stage"][m[1]] = {k: float(v) for k, v in KV_RE.findall(m[2])}
        elif m := TRAIN_RE.match(line):
            r["loop"][m[1]] = float(m[2])
        elif m := SCORE_RE.match(line):
            r["score"] = float(m[1])
        elif r["datapaths"] is None and (m := PATHS_RE.search(line)):
            r["datapaths"] = int(m[1])
        elif m := GRAPH_RE.search(line):
            r["graph"][m[1]] = (int(m[2]), int(m[3]))
        elif m := FINAL_RE.match(line):
            r["final"][f"{m[1]}_{m[2]}"] = float(m[4])
    return r


def parse_meta(path):
    if not path.exists():
        return {}
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


def family_ms(r, fam, loop=False):
    """ms/epoch of one stage family, or None if it did not run."""
    stages = FAMILIES[fam]
    epochs = sum(r["stage"].get(s, {}).get("epochs", 0) for s in stages)
    if epochs <= 0:
        return None
    if loop:
        if not any(s in r["loop"] for s in stages):
            return None
        sec = sum(r["loop"].get(s, 0.0) for s in stages)
    else:
        sec = sum(r["stage"].get(s, {}).get("time_sec", 0.0) for s in stages)
    return 1e3 * sec / epochs


def load_runs(out, phase, load_max):
    runs = []
    for log in sorted((out / phase).glob("*/*.r*.log")):
        r = parse_log(log)
        if "total" not in r["stage"]:
            continue                      # unfinished or failed run
        meta = parse_meta(log.with_suffix(".meta"))
        case, rep = log.stem.rsplit(".r", 1)
        load = float(meta.get("load_before", "nan"))
        runs.append(dict(
            config=log.parent.name, case=case, rep=int(rep),
            device=meta.get("device", "gpu" if r["loop"] else "cpu"),
            threads=int(meta.get("threads", 0) or 0),
            busy=not (load <= load_max), load=load,
            datapaths=r["datapaths"], score=r["score"],
            total_sec=r["stage"]["total"]["time_sec"],
            topo_ms=family_ms(r, "topology"), size_ms=family_ms(r, "sizing"),
            topo_loop_ms=family_ms(r, "topology", True), size_loop_ms=family_ms(r, "sizing", True),
            topo_G=r["graph"].get("topology_interp", (None,))[0],
            size_G=r["graph"].get("sizing_interp", (None,))[0],
            setup_WNS=r["final"].get("setup_WNS"), hold_WNS=r["final"].get("hold_WNS"),
            breakdown=breakdown(r)))
    return runs


def breakdown(r):
    s = r["stage"]
    t = lambda k: s.get(k, {}).get("time_sec", 0.0)
    parts = {"load + build": t("load") + s.get("reserve", {}).get("build_sec", 0.0),
             "topology": t("topology"), "sizing": t("sizing"),
             "area recovery + cleanup": t("area_recovery") + t("timing_cleanup"),
             "write": t("finalize")}
    parts["other"] = max(0.0, t("total") - sum(parts.values()))
    return parts


def write_csv(path, runs):
    keys = [k for k in runs[0] if k != "breakdown"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys + [f"t_{k}" for k in runs[0]["breakdown"]])
        w.writeheader()
        for r in runs:
            w.writerow({**{k: r[k] for k in keys}, **{f"t_{k}": v for k, v in r["breakdown"].items()}})


# ---------------------------------------------------------------- formatting
def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def spread(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return ""
    m = statistics.median(xs)
    return f" ±{100 * (max(xs) - min(xs)) / 2 / m:.0f}%"


def f(x, nd=1):
    return "–" if x is None else f"{x:,.{nd}f}"


def ratio(a, b):
    return None if a is None or b is None or b == 0 else a / b


def geomean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def by_case(runs):
    d = defaultdict(lambda: defaultdict(list))
    for r in runs:
        d[r["case"]][r["config"]].append(r)
    return d


def case_sort(cases):
    return sorted(cases, key=lambda c: CASE_ORDER.index(c) if c in CASE_ORDER else 99)


def cpu_cfg_of(configs):
    cpu = [c for c in configs if c.startswith("cpu")]
    return cpu[0] if len(cpu) == 1 else None


# ---------------------------------------------------------------- phases
def table_threads(runs, md):
    d = by_case(runs)
    cfgs = sorted({r["config"] for r in runs}, key=lambda c: (c == "gpu", int(c[3:] or 0) if c != "gpu" else 0))
    md.append("## Thread sweep (short schedule): training ms/epoch, topology / sizing\n")
    md.append("| case | " + " | ".join(cfgs) + " |")
    md.append("|---|" + "---:|" * len(cfgs))
    totals = defaultdict(list)
    for c in case_sort(d):
        cells = []
        for cfg in cfgs:
            rs = d[c].get(cfg, [])
            t, s = med([r["topo_ms"] for r in rs]), med([r["size_ms"] for r in rs])
            busy = "*" if any(r["busy"] for r in rs) else ""
            cells.append(f"{f(t)} / {f(s)}{busy}" if rs else "")
            if rs and cfg != "gpu":
                totals[cfg].append(sum(r["total_sec"] for r in rs) / len(rs))
        md.append(f"| {c} | " + " | ".join(cells) + " |")
    if totals:
        best = min(totals, key=lambda k: sum(totals[k]))
        md.append(f"\nFastest CPU configuration over these cases (summed total time): **{best}** "
                  f"-> use `CPU_THREADS={best[3:]}` for the throughput and full phases.\n")
    return cfgs


def table_throughput(runs, md):
    d = by_case(runs)
    cpu = cpu_cfg_of({r["config"] for r in runs})
    md.append(f"## Training throughput (short schedule, median of repeats): {cpu} vs GPU\n")
    md.append("| case | datapaths | topo G | CPU topo ms/ep | GPU topo ms/ep (loop) | topo speedup "
              "| CPU sizing ms/ep | GPU sizing ms/ep (loop) | sizing speedup |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    rows = []
    for c in case_sort(d):
        cr, gr = d[c].get(cpu, []), d[c].get("gpu", [])
        if not cr or not gr:
            continue
        row = dict(case=c, datapaths=gr[0]["datapaths"], G=gr[0]["topo_G"],
                   ct=med([r["topo_ms"] for r in cr]), gt=med([r["topo_ms"] for r in gr]),
                   gtl=med([r["topo_loop_ms"] for r in gr]),
                   cs=med([r["size_ms"] for r in cr]), gs=med([r["size_ms"] for r in gr]),
                   gsl=med([r["size_loop_ms"] for r in gr]),
                   busy=any(r["busy"] for r in cr + gr))
        row["st"], row["ss"] = ratio(row["ct"], row["gt"]), ratio(row["cs"], row["gs"])
        rows.append(row)
        md.append(f"| {c}{'*' if row['busy'] else ''} | {row['datapaths']:,} | {f(row['G'], 0)} "
                  f"| {f(row['ct'])}{spread([r['topo_ms'] for r in cr])} "
                  f"| {f(row['gt'])}{spread([r['topo_ms'] for r in gr])} ({f(row['gtl'])}) | {f(row['st'], 2)}x "
                  f"| {f(row['cs'])}{spread([r['size_ms'] for r in cr])} "
                  f"| {f(row['gs'])}{spread([r['size_ms'] for r in gr])} ({f(row['gsl'])}) | {f(row['ss'], 2)}x |")
    if rows:
        md.append(f"\nGeometric-mean speedup: topology {f(geomean([r['st'] for r in rows]), 2)}x, "
                  f"sizing {f(geomean([r['ss'] for r in rows]), 2)}x. "
                  "± is half the min-max range over repeats.\n")
    return rows


def table_full(runs, md):
    d = by_case(runs)
    cpu = cpu_cfg_of({r["config"] for r in runs})
    md.append(f"## End to end (full schedule, research mode): {cpu} vs GPU\n")
    md.append("| case | CPU total s | GPU total s | speedup | CPU score | GPU score | Δ score "
              "| CPU setup WNS | GPU setup WNS |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    rows, sc, sg = [], 0.0, 0.0
    for c in case_sort(d):
        cr, gr = d[c].get(cpu, []), d[c].get("gpu", [])
        if not cr or not gr:
            continue
        a, b = cr[0], gr[0]
        rows.append((c, a, b))
        sc += a["score"] or 0
        sg += b["score"] or 0
        busy = "*" if a["busy"] or b["busy"] else ""
        md.append(f"| {c}{busy} | {f(a['total_sec'], 0)} | {f(b['total_sec'], 0)} "
                  f"| {f(ratio(a['total_sec'], b['total_sec']), 2)}x | {f(a['score'], 4)} | {f(b['score'], 4)} "
                  f"| {f((b['score'] or 0) - (a['score'] or 0), 4)} | {a['setup_WNS']} | {b['setup_WNS']} |")
    if rows:
        tc, tg = sum(a["total_sec"] for _, a, _ in rows), sum(b["total_sec"] for _, _, b in rows)
        md.append(f"| **total** | **{f(tc, 0)}** | **{f(tg, 0)}** | **{f(tc / tg, 2)}x** "
                  f"| **{sc:.4f}** | **{sg:.4f}** | **{sg - sc:+.4f}** | | |")
        md.append("\nCPU and GPU run the same schedule on the same graph. Score differences are not "
                  "explained here; see paper_experiments/README.md for the cases where they were traced.\n")
        md.append("### Runtime breakdown (s, summed over cases)\n")
        keys = list(rows[0][1]["breakdown"])
        md.append("| | " + " | ".join(keys) + " |")
        md.append("|---|" + "---:|" * len(keys))
        for name, idx in (("CPU", 1), ("GPU", 2)):
            md.append(f"| {name} | " + " | ".join(f(sum(r[idx]["breakdown"][k] for r in rows), 0)
                                                  for k in keys) + " |")
    return rows


# ---------------------------------------------------------------- figures
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def fig_threads(runs, out, plt):
    d = by_case(runs)
    cases = case_sort(d)
    fig, axes = plt.subplots(1, len(cases), figsize=(3.2 * len(cases), 2.8), squeeze=False)
    for ax, c in zip(axes[0], cases):
        pts = sorted((r["threads"], r["topo_ms"]) for cfg, rs in d[c].items() if cfg != "gpu"
                     for r in rs if r["topo_ms"] and r["threads"] > 0)
        if pts:
            ax.plot(*zip(*pts), color=CPU_COLOR, linewidth=2, marker="o", markersize=5, label="CPU (C++/OpenMP)")
        g = med([r["topo_ms"] for r in d[c].get("gpu", [])])
        if g:
            ax.axhline(g, color=GPU_COLOR, linewidth=2, linestyle="--", label="GPU (PyTorch)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(c, fontsize=9, color=INK)
        ax.set_xlabel("CPU threads", fontsize=8, color=INK2)
        style(ax)
    axes[0][0].set_ylabel("topology ms / epoch", fontsize=8, color=INK2)
    axes[0][0].legend(fontsize=7, frameon=False)
    save(fig, out, "fig_threads")
    plt.close(fig)


def fig_throughput(rows, out, plt):
    rows = [r for r in rows if r["datapaths"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3))
    x = [r["datapaths"] for r in rows]
    for key, color, label in (("ct", CPU_COLOR, "CPU"), ("gt", GPU_COLOR, "GPU")):
        a1.plot(x, [r[key] for r in rows], "o", color=color, markersize=6, label=label,
                markeredgecolor="white", markeredgewidth=1)
    a1.set_xscale("log"); a1.set_yscale("log")
    a1.set_xlabel("timing paths", fontsize=8, color=INK2)
    a1.set_ylabel("topology ms / epoch", fontsize=8, color=INK2)
    a1.legend(fontsize=7, frameon=False)
    a2.plot(x, [r["st"] for r in rows], "o", color=GPU_COLOR, markersize=6,
            markeredgecolor="white", markeredgewidth=1)
    a2.set_xscale("log"); a2.set_yscale("log")
    a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}x"))
    a2.set_xlabel("timing paths", fontsize=8, color=INK2)
    a2.set_ylabel("GPU speedup (topology)", fontsize=8, color=INK2)
    a2.axhline(1, color=INK2, linewidth=0.8)
    for ax in (a1, a2):
        style(ax)
    fig.tight_layout()
    save(fig, out, "fig_throughput")
    plt.close(fig)


def fig_breakdown(rows, out, plt):
    keys = list(rows[0][1]["breakdown"])
    shades = ["#cfcfcf", GPU_COLOR, "#84b9f3", "#9c9c9c", "#6b6b6b", "#e6e6e6"]
    fig, ax = plt.subplots(figsize=(6, 1.8))
    for y, (name, idx) in enumerate((("GPU", 2), ("CPU", 1))):
        left = 0.0
        for k, col in zip(keys, shades):
            v = sum(r[idx]["breakdown"][k] for r in rows)
            ax.barh(y, v, left=left, color=col, edgecolor="white", linewidth=2, height=0.6,
                    label=k if y == 0 else None)
            left += v
        ax.text(left, y, f"  {left:,.0f} s", va="center", fontsize=8, color=INK)
    ax.set_yticks([0, 1], ["GPU", "CPU"])
    ax.set_xlabel("total runtime over all cases (s)", fontsize=8, color=INK2)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    save(fig, out, "fig_breakdown")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--load-max", type=float, default=8.0)
    args = ap.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    md = ["# CPU vs GPU speedup\n",
          f"`*` = run started with load average above {args.load_max:g}: timing not trustworthy.\n"]
    found = False
    for phase in ("threads", "throughput", "full"):
        runs = load_runs(args.out, phase, args.load_max)
        if not runs:
            continue
        found = True
        write_csv(args.out / f"speedup_{phase}.csv", runs)
        meta = parse_meta(next((args.out / phase).glob("*/*.meta"), Path("/nonexistent")))
        if phase == "threads":
            table_threads(runs, md)
            if plt:
                fig_threads(runs, args.out, plt)
        elif phase == "throughput":
            rows = table_throughput(runs, md)
            if plt and rows:
                fig_throughput(rows, args.out, plt)
        else:
            rows = table_full(runs, md)
            if plt and rows:
                fig_breakdown(rows, args.out, plt)
        if meta:
            md.append(f"Machine: {meta.get('cpu', '?')}, GPU {meta.get('gpu', '?')}, "
                      f"host {meta.get('host', '?')}, git {meta.get('git', '?')}.\n")
    if not found:
        raise SystemExit(f"no finished runs under {args.out}")
    (args.out / "SPEEDUP.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
