#!/usr/bin/env python3
"""Independent PyTorch reference for the differentiable timing forward/backward.

Parses a testcase, rebuilds the exact same forward model in torch, lets autograd
produce the gradients, and compares them against the C++ analytic dump
(`./cadd0000 <dir> /tmp/o --dump`).

Usage: python verify_torch.py <testcaseDir> <cpp_dump.txt>
"""
import sys
import re
import math
import torch

torch.set_default_dtype(torch.float64)


def parse_lib(path):
    types = {}
    name = None
    cur = {}
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.strip()
        m = re.match(r"cell\s*\(\s*(\S+?)\s*\)", line)
        if m:
            name = m.group(1)
            cur = {}
            continue
        if line.startswith("SIZE"):
            t = line.split()
            cur["area"] = float(t[1]) * float(t[3])
        elif line.startswith("SS_DELAY"):
            cur["ss"] = [float(x) for x in line.split()[1:]]
        elif line.startswith("FF_DELAY"):
            cur["ff"] = [float(x) for x in line.split()[1:]]
        elif line.startswith("}"):
            if name is not None:
                types[name] = cur
            name = None
    return types


def parse_tree(path):
    """Returns list of nodes: dict(name, kind, type, parent, children)."""
    nodes = {}
    order = []
    last_at_level = {}
    root = None
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.rstrip("\r\n")
        if line.strip() == "":
            continue
        if line.startswith("Root:"):
            root = line.split(":", 1)[1].strip()
            nodes[root] = dict(name=root, kind="root", type=None, parent=None, children=[])
            order.append(root)
            last_at_level[0] = root
            continue
        m = re.search(r"\[(\d+)\]\s+(\S+)\s+\((\S+?)\)", line)
        level = int(m.group(1))
        nm = m.group(2)
        typ = m.group(3)
        kind = "dff" if "(SINK)" in line else "buffer"
        parent = last_at_level[level - 1]
        nodes[nm] = dict(name=nm, kind=kind, type=(None if kind == "dff" else typ),
                         parent=parent, children=[])
        nodes[parent]["children"].append(nm)
        order.append(nm)
        last_at_level[level] = nm
    return root, nodes, order


def parse_report(path):
    period = None
    paths = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        if line.startswith("Clock Period"):
            period = float(line.split(":")[1])
            continue
        if line.lstrip().startswith("#") or "->" not in line:
            continue
        tok = line.split()
        a = tok.index("->")
        paths.append((tok[a - 1], tok[a + 1], float(tok[-1])))
    return period, paths


def interp(table, f):
    """Piecewise-linear delay at continuous fanout f (table[k-1] = delay@k)."""
    M = len(table)
    if M == 1:
        return table[0]
    fv = float(f.detach()) if torch.is_tensor(f) else float(f)  # index only; grad flows via (f-lo)
    lo = max(1, min(int(math.floor(fv)), M - 1))
    a, b = table[lo - 1], table[lo]
    return a + (f - lo) * (b - a)


def main():
    tdir, dump = sys.argv[1], sys.argv[2]
    if not tdir.endswith("/"):
        tdir += "/"
    types = parse_lib(tdir + "buf.lib")
    root, nodes, order = parse_tree(tdir + "clk_tree.structure")
    pss, ss_paths = parse_report(tdir + "SS_delay.rpt")
    pff, ff_paths = parse_report(tdir + "FF_delay.rpt")

    lib = sorted(types.keys())                       # sorted-name order (matches C++ dump)
    L = len(lib)
    maxfan = {t: len(types[t]["ss"]) for t in types}
    area_t = torch.tensor([types[t]["area"] for t in lib])
    ss_tab = [torch.tensor(types[t]["ss"]) for t in lib]
    ff_tab = [torch.tensor(types[t]["ff"]) for t in lib]

    # weights from dump
    wST = wSW = wHT = wHW = wA = 0.0
    for line in open(dump):
        if line.startswith("WEIGHTS"):
            _, wST, wSW, wHT, wHW, wA = line.split()
            wST, wSW, wHT, wHW, wA = map(float, (wST, wSW, wHT, wHW, wA))

    # read the n pattern that the C++ dump used (so both sides match exactly)
    cpp_n = {}
    for line in open(dump):
        t = line.split()
        if t and t[0] == "NODE":
            cpp_n[t[1]] = float(t[3])

    # parameters per node: logits and n are leaves; fanout is COMPUTED bottom-up.
    logit = {}
    nval = {}
    for nm in order:
        logit[nm] = torch.tensor([0.1 * (i + 1) for i in range(L)], requires_grad=True)
        nval[nm] = torch.tensor(cpp_n[nm], requires_grad=True)

    # fanout via reverse BFS:  load(c) = min(n_c,1) + max(1-n_c,0)*fanout_c.
    # Sinks are the constant base case (1 load); kept as a leaf so gradFanout is
    # comparable. Internal-node fanout is an intermediate (retain_grad).
    fan = {}
    for nm in reversed(order):
        ch = nodes[nm]["children"]
        if not ch:
            fan[nm] = torch.tensor(1.0, requires_grad=True)
        else:
            f = 0
            for c in ch:
                f = f + torch.clamp(nval[c], max=1.0) + torch.clamp(1.0 - nval[c], min=0.0) * fan[c]
            fan[nm] = f
            fan[nm].retain_grad()

    def seg_delay(nm, tab):
        # split delay: the last buffer drives the real fanout, the other (n-1)
        # buffers are chained and each drives a single load (fanout 1):
        #   delay = max(n-1,0)*E[delay@1] + min(n,1)*E[delay@fanout]
        f = fan[nm]
        n = nval[nm]
        z = logit[nm] - logit[nm].max()
        e = torch.exp(z)
        U = e / e.sum()
        d1 = sum(U[i] * interp(tab[i], 1.0) for i in range(L))
        df = sum(U[i] * interp(tab[i], f) for i in range(L))
        return torch.clamp(n - 1.0, min=0.0) * d1 + torch.clamp(n, max=1.0) * df

    # arrivals (BFS order guarantees parent before child)
    arr_ss, arr_ff = {}, {}
    for nm in order:
        nd = nodes[nm]
        if nd["parent"] is None:
            arr_ss[nm] = seg_delay(nm, ss_tab)
            arr_ff[nm] = seg_delay(nm, ff_tab)
        else:
            arr_ss[nm] = arr_ss[nd["parent"]] + seg_delay(nm, ss_tab)
            arr_ff[nm] = arr_ff[nd["parent"]] + seg_delay(nm, ff_tab)

    Tsetup = 0.08 * pss
    Thold = 0.05 * pff
    setupTNS = torch.tensor(0.0)
    holdTNS = torch.tensor(0.0)
    setup_slacks, hold_slacks = [], []
    for (l, c, d) in ss_paths:
        s = pss - Tsetup - d + (arr_ss[c] - arr_ss[l])
        setup_slacks.append(s)
    for (l, c, d) in ff_paths:
        s = d - Thold - (arr_ff[c] - arr_ff[l])
        hold_slacks.append(s)
    setup_slacks = torch.stack(setup_slacks)
    hold_slacks = torch.stack(hold_slacks)
    setupTNS = torch.clamp(setup_slacks, max=0).sum()
    holdTNS = torch.clamp(hold_slacks, max=0).sum()
    setupWNS = torch.clamp(setup_slacks.min(), max=0)
    holdWNS = torch.clamp(hold_slacks.min(), max=0)

    def softU(nm):
        e = torch.exp(logit[nm] - logit[nm].max())
        return e / e.sum()
    area = sum(nval[nm] * (softU(nm) * area_t).sum() for nm in order)

    J = wST * setupTNS + wSW * setupWNS + wHT * holdTNS + wHW * holdWNS - wA * area
    J.backward()

    # ---- compare to C++ dump ----
    cpp = {}
    fwd = {}
    for line in open(dump):
        t = line.split()
        if t[0] == "FWD":
            for k in range(1, len(t), 2):
                fwd[t[k]] = float(t[k + 1])
        elif t[0] == "NODE":
            nm = t[1]
            d = dict(n=float(t[3]), fanout=float(t[5]), gradN=float(t[7]), gradFanout=float(t[9]))
            gl = {}
            i = 10
            while i < len(t):
                if t[i] == "GL":
                    gl[t[i + 1]] = float(t[i + 2])
                    i += 3
                else:
                    i += 1
            d["GL"] = gl
            cpp[nm] = d

    def rel(a, b):
        return abs(a - b) / (abs(b) + 1e-12)

    print("== forward scalars (torch vs cpp) ==")
    tor = dict(J=J.item(), setupTNS=setupTNS.item(), setupWNS=setupWNS.item(),
               holdTNS=holdTNS.item(), holdWNS=holdWNS.item(), area=area.item())
    fmax = 0.0
    for k in ["J", "setupTNS", "setupWNS", "holdTNS", "holdWNS", "area"]:
        r = rel(tor[k], fwd[k])
        fmax = max(fmax, r)
        print(f"  {k:10s} torch={tor[k]: .8f}  cpp={fwd[k]: .8f}  rel={r:.2e}")

    print("== gradients (max rel.err over all nodes) ==")
    gmaxN = gmaxF = gmaxL = 0.0
    for nm in order:
        if nm not in cpp:
            continue
        gN = nval[nm].grad.item() if nval[nm].grad is not None else 0.0
        gF = fan[nm].grad.item() if fan[nm].grad is not None else 0.0
        gmaxN = max(gmaxN, rel(gN, cpp[nm]["gradN"]))
        gmaxF = max(gmaxF, rel(gF, cpp[nm]["gradFanout"]))
        gL = logit[nm].grad
        for i, tname in enumerate(lib):
            gmaxL = max(gmaxL, rel(gL[i].item(), cpp[nm]["GL"][tname]))
    print(f"  gradN      max rel.err = {gmaxN:.2e}")
    print(f"  gradFanout max rel.err = {gmaxF:.2e}")
    print(f"  gradLogits max rel.err = {gmaxL:.2e}")
    print(f"  forward    max rel.err = {fmax:.2e}")

    ok = max(fmax, gmaxN, gmaxF, gmaxL) < 1e-6
    print("\nRESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
