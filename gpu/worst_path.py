"""What blocks the worst setup path? (hard tree of a stage checkpoint)

For the worst setup path L -> C it walks both clock branches up to their
common ancestor. Delaying a capture-branch node v by d helps this path by d
but also shifts every other path that crosses v's subtree boundary:
  setup of paths launched inside v and captured outside   -d
  hold  of paths captured inside v and launched outside   -d (FF corner)
Speeding up a launch-branch node u is the mirror image. The tightest of
those other slacks is the "blocker" of that node: the path can be helped at
most by about (blocker - worst)/2 there before the blocker becomes worse.

Usage: python gpu/worst_path.py <stage_dir> [--best] [--top 5]
"""
import argparse

import numpy as np
import torch

from model import PARAMETER_NAMES, forward
from timing_export import load_export, to_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--best", action="store_true", help="use best_<group>.npy")
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()
    snap = load_export(args.directory)
    if args.best:
        for name in PARAMETER_NAMES:
            snap.a[f"param_{name}"] = snap.a[f"best_{name}"]
    g, cfg, p, order = to_model(snap, torch.device("cuda"))
    with torch.no_grad():
        out = forward(g, p, cfg, hard=True)
    setup = out["setup"].cpu().numpy()
    hold = out["hold"].cpu().numpy()
    arrival = out["arrival"].cpu().numpy() if "arrival" in out else None
    delay = out["delay"].cpu().numpy()
    n_eff = out["n_eff"].cpu().numpy()
    launch, capture = g.launch.cpu().numpy(), g.capture.cpu().numpy()

    # hard parent of every node
    K = g.cand.shape[1]
    logits = p["membership_logits"].masked_fill(~g.cand_mask, -1e30)
    choice = logits.argmax(1)
    parent = g.cand.gather(1, choice[:, None]).squeeze(1).cpu().numpy()
    has_parent = g.cand_mask.any(1).cpu().numpy()
    parent[~has_parent] = -1
    G = len(parent)

    # Euler tour (iterative) for O(1) subtree tests
    children = [[] for _ in range(G)]
    for v in np.nonzero(parent >= 0)[0]:
        children[parent[v]].append(v)
    tin, tout = np.zeros(G, np.int64), np.zeros(G, np.int64)
    t = 0
    for root in np.nonzero(parent < 0)[0]:
        stack = [(root, 0)]
        while stack:
            v, i = stack.pop()
            if i == 0:
                tin[v] = t; t += 1
            if i < len(children[v]):
                stack.append((v, i + 1))
                stack.append((children[v][i], 0))
            else:
                tout[v] = t
    inside = lambda v, x: (tin[x] >= tin[v]) & (tin[x] < tout[v])

    def chain(x):
        out = []
        while x >= 0:
            out.append(x); x = parent[x]
        return out

    worst = np.argsort(setup)[: args.top]
    print(f"paths={len(setup)} setup WNS={setup.min():.4f} TNS={setup[setup < 0].sum():.2f} "
          f"violating={int((setup < 0).sum())}; hold WNS={hold.min():.4f}")
    print("worst setup paths:", ", ".join(f"{i}:{setup[i]:.4f}" for i in worst))
    for rank, w in enumerate(worst[:3]):
        L, C = launch[w], capture[w]
        cl, cc = chain(L), chain(C)
        common = set(cl) & set(cc)
        lca = next(v for v in cc if v in common)
        cap_branch = [v for v in cc if v not in common]
        lau_branch = [v for v in cl if v not in common]
        print(f"\n#{rank} path {w}: setup {setup[w]:.4f}  launch depth {len(cl)} capture depth {len(cc)} "
              f"shared {len(common)}  exclusive capture {len(cap_branch)} launch {len(lau_branch)}")
        # reverse path: does C launch a path captured at L?  (a loop fixes the sum of slacks)
        back = np.nonzero((launch == C) & (capture == L))[0]
        if len(back):
            print(f"   loop: C->L path {back[0]} setup {setup[back[0]]:.4f}  sum {setup[w] + setup[back[0]]:.4f}")
        for name, branch, sign in (("capture(+delay)", cap_branch, +1), ("launch(-delay)", lau_branch, -1)):
            for v in branch[:12]:
                li, ci = inside(v, launch), inside(v, capture)
                if sign > 0:   # delaying v
                    s_block = setup[li & ~ci]; h_block = hold[ci & ~li]
                else:          # speeding v up
                    s_block = setup[ci & ~li]; h_block = hold[li & ~ci]
                sb = s_block.min() if len(s_block) else np.inf
                hb = h_block.min() if len(h_block) else np.inf
                kind = "leaf" if g.is_leaf[v] else "node"
                print(f"   {name:<16}{kind} {v:>8} n={n_eff[v]:.0f} delaySS={delay[v, 0]:.4f} "
                      f"blocker setup={sb:+.4f} ({len(s_block)} paths) hold={hb:+.4f} ({len(h_block)})")


if __name__ == "__main__":
    main()
