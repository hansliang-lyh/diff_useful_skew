"""Tabulate gpu/ablation.sh logs: contest score per configuration and case.

Usage: python gpu/ablation_table.py <out_dir>

The score is the contest formula against each case's original tree (the "init"
column of the log). "no_cleanup" is derived from the full logs: cleanup is the
last stage and its summary line gives the exact change it made.
"""
import argparse
import re
from pathlib import Path

CASES = ["testcase0", "testcase1", "testcase2", "testcase3", "testcase4", "benchmark3",
         "benchmark7", "benchmark13", "benchmark16", "benchmark17", "benchmark18",
         "benchmark19", "benchmark20"]
LARGE = {"benchmark17", "benchmark18", "benchmark19", "benchmark20"}
CONFIGS = ["full", "no_cleanup", "retype_only", "no_area_recovery", "no_sizing_prob",
           "prob_only", "no_topology", "pruned", "cpu_epochs"]
KEYS = [("stns", "setup TNS"), ("swns", "setup WNS"), ("htns", r"hold  TNS"),
        ("hwns", r"hold  WNS"), ("area", r"\narea")]
RANK1_TOTAL = 23.2176   # leaderboard rank1 over the same 13 cases (gpu/RESULTS.md)


def parse(path):
    text = path.read_text()
    if "stage=total" not in text:
        return None
    init, final = {}, {}
    for key, label in KEYS:
        a, b = re.search(label + r"\s+(\S+)\s+(\S+)", text).groups()
        init[key], final[key] = float(a), float(b)
    final["time"] = float(re.findall(r"stage=total status=\S+ time_sec=(\S+)", text)[-1])
    cleanup = re.search(r"\[timing-cleanup\] accepted=.*setup\(TNS=(\S+) WNS=(\S+)\) "
                        r"hold\(TNS=(\S+) WNS=(\S+)\) area=(\S+)", text)
    before = dict(final)
    if cleanup:
        for key, delta in zip(("stns", "swns", "htns", "hwns", "area"), cleanup.groups()):
            before[key] = final[key] - float(delta)
    return init, final, before


def score(init, x):
    q = lambda v, v0: 1 - v / v0 if v0 else 0.0
    setup = 0.7 * (q(x["stns"], init["stns"]) + q(x["swns"], init["swns"]))
    hold = 0.15 * (q(x["htns"], init["htns"]) + q(x["hwns"], init["hwns"]))
    return setup + hold + 0.15 * q(x["area"], init["area"])


def collect(out):
    table = {}   # (config, case) -> dict(score, wns, area_ratio, time)
    for case in CASES:
        full = Path(out, "full", f"{case}.log")
        parsed = parse(full) if full.exists() else None
        for cfg in CONFIGS:
            if cfg == "no_cleanup":
                if parsed is None:
                    continue
                init, _, x = parsed
            else:
                # cpu_epochs only changes the large cases; elsewhere it is the full run.
                src = cfg if not (cfg == "cpu_epochs" and case not in LARGE) else "full"
                path = Path(out, src, f"{case}.log")
                p = parse(path) if path.exists() else None
                if p is None:
                    continue
                init, x, _ = p
            table[cfg, case] = dict(score=score(init, x), wns=x["swns"], tns=x["stns"],
                                    hwns=x["hwns"], ratio=x["area"] / init["area"],
                                    time=x.get("time"))
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    args = parser.parse_args()
    t = collect(args.out)
    configs = [c for c in CONFIGS if any((c, k) in t for k in CASES)]

    # Summary: total score, Δ vs full, cases with setup violations, mean area ratio.
    print("| configuration | total score | Δ vs full | vs rank1 | cases with WNS<0 | mean area ratio | complete |")
    print("|---|---:|---:|---:|---:|---:|---|")
    full_total = sum(t["full", k]["score"] for k in CASES if ("full", k) in t)
    for c in configs:
        rows = [t[c, k] for k in CASES if (c, k) in t]
        total = sum(r["score"] for r in rows)
        ref = sum(t["full", k]["score"] for k in CASES if (c, k) in t and ("full", k) in t)
        bad = sum(r["wns"] < 0 or r["hwns"] < 0 for r in rows)
        done = "yes" if len(rows) == len(CASES) else f"{len(rows)}/{len(CASES)}"
        vs_r1 = f"{total - RANK1_TOTAL:+.4f}" if len(rows) == len(CASES) else ""
        print(f"| {c} | {total:.4f} | {total - ref:+.4f} | {vs_r1} | {bad} | "
              f"{sum(r['ratio'] for r in rows) / len(rows):.4f} | {done} |")

    # Per case: Δ score vs full (full row is absolute).
    print()
    print("| case | " + " | ".join(configs) + " |")
    print("|---|" + "---:|" * len(configs))
    for k in CASES:
        cells = []
        for c in configs:
            if (c, k) not in t:
                cells.append("")
            elif c == "full":
                cells.append(f"{t[c, k]['score']:.4f}")
            else:
                cells.append(f"{t[c, k]['score'] - t['full', k]['score']:+.4f}" if ("full", k) in t else "")
        print(f"| {k} | " + " | ".join(cells) + " |")

    # Per case detail: setup WNS / area ratio.
    print()
    print("| case | " + " | ".join(configs) + " |")
    print("|---|" + "---|" * len(configs))
    for k in CASES:
        cells = [f"{t[c, k]['wns']:.4f} / {t[c, k]['ratio']:.4f}" if (c, k) in t else "" for c in configs]
        print(f"| {k} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
