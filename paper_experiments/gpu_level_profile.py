"""Per-level profile, GPU side. Times one training epoch of gpu/model.py on an exported CPU state.

Does not change gpu/model.py: forward() is copied here with timing hooks, and the copy is checked
against model.forward (objective bit-identical) before measuring. Modes:
  plain     no sync inside the epoch (what training does), total per epoch only
  sections  torch.cuda.synchronize() at section borders
  levels    plus synchronize() after every level of the two sweeps
  kernels   torch.profiler: CUDA kernel count and summed kernel time per epoch (separate, few epochs)
Schedule constants (tau, softK, lr) stay at the exported epoch-0 values. Usage:
  gpu_level_profile.py <export_dir> <case> <stage> <out_csv> [--epochs 40] [--warm 10]
"""
import argparse, csv, os, sys, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu"))
import numpy as np, torch
import model as M
from timing_export import load_export, to_model
from train import hard_result

def sync(): torch.cuda.synchronize()

def forward_timed(g, p, cfg, tm, levels):
    U = M.cell_weights(g, p, cfg); P = M.parent_weights(g, p); n = M.effective_n(p["n"], cfg, False)
    below = n < 1
    driver = torch.where(below, n, torch.ones_like(n))
    spare = torch.where(below, 1 - n, torch.zeros_like(n))
    serial = torch.where(below, torch.zeros_like(n), n - 1)
    edge_weight = P[g.edge_child, g.edge_slot]
    tm("weights")
    fanouts, loads, deeper = [], [], None
    for l in reversed(range(g.depth)):
        s, e = g.level_ptr[l], g.level_ptr[l + 1]
        edges, parent_local, child_below = g.up[l]
        fanout = g.is_leaf[s:e]
        if len(edges):
            fanout = fanout.index_add(0, parent_local, edge_weight[edges] * deeper[child_below])
        uncapped = driver[s:e] + spare[s:e] * fanout
        load = torch.where(uncapped <= fanout, uncapped, fanout)
        fanouts.insert(0, fanout); loads.insert(0, load); deeper = torch.cat(loads)
        if levels: tm("fanout_level", l)
    fanout, load = torch.cat(fanouts), deeper
    tm("fanout_rest" if levels else "fanout_sweep")
    driven = (U[:, :, None] * M.type_delays(g, fanout)).sum(1)
    delay = serial[:, None] * (U @ g.lib_unit_delay) + driver[:, None] * driven
    tm("delay")
    arrivals, above = [], None
    for l in range(g.depth):
        s, e = g.level_ptr[l], g.level_ptr[l + 1]
        edges, child_local, parent = g.down[l]
        a = delay[s:e]
        if len(edges):
            a = a.index_add(0, child_local, edge_weight[edges, None] * above[parent])
        arrivals.append(a); above = torch.cat(arrivals)
        if levels: tm("tree_level", l)
    arrival = above
    tm("tree_rest" if levels else "tree_sweep")
    skew_ss = arrival[g.capture, 0] - arrival[g.launch, 0]
    skew_ff = arrival[g.capture, 1] - arrival[g.launch, 1]
    setup = g.period_ss - 0.08 * g.period_ss - g.data_ss + skew_ss
    hold = g.data_ff - 0.05 * g.period_ff - skew_ff
    area = (n * (U @ g.lib_area)).sum()
    sl = M.violation_lse(setup - cfg.setup_margin, cfg.tau_setup)
    hl = M.violation_lse(hold - cfg.hold_margin, cfg.tau_hold)
    obj = cfg.w_setup * sl + cfg.w_hold * hl - cfg.w_area * area
    tm("paths_lse")
    return obj

class Timer:
    def __init__(self, on): self.on, self.acc, self.last = on, {}, 0.0
    def start(self):
        if self.on: sync(); self.last = time.perf_counter()
    def __call__(self, name, level=-1):
        if not self.on: return
        sync(); t = time.perf_counter()
        a = self.acc.setdefault((name, level), []); a.append(1e3 * (t - self.last)); self.last = time.perf_counter()

def run(g, cfg, start, m, mode, epochs, warm, hard, device):
    p = {k: v.detach().clone() for k, v in start.items()}
    names = M.active_parameters(cfg, m["n_lr"])
    for k in M.PARAMETER_NAMES: p[k].requires_grad_(k in names)
    opt = torch.optim.Adam([{"params": [p[k]], "lr": m["n_lr"] if k == "n" else m["logit_lr"]} for k in names],
                           betas=(m["adam_beta1"], m["adam_beta2"]), eps=m["adam_eps"], maximize=True)
    tm = Timer(mode in ("sections", "levels"))
    per_epoch = []
    prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) if mode == "kernels" else None
    for e in range(warm + epochs):
        if prof and e == warm: sync(); prof.start()
        if e == warm: tm.acc = {}
        sync(); t0 = time.perf_counter(); tm.start()
        for t in p.values(): t.grad = None
        if mode == "plain" or mode == "kernels": obj = M.forward(g, p, cfg)["objective"]
        else: obj = forward_timed(g, p, cfg, tm, mode == "levels")
        obj.backward(); tm("backward")
        M.mask_gradients(g, p); opt.step(); M.apply_bounds(g, p, m["n_upper"]); tm("adam_bounds")
        if hard: hard_result(g, p, cfg); tm("hard_forward")
        sync()
        if e >= warm: per_epoch.append(1e3 * (time.perf_counter() - t0))
    if prof:
        sync(); prof.stop()
        ev = [x for x in prof.events() if x.device_type == torch.autograd.DeviceType.CUDA]
        k = sum(x.device_time_total for x in ev) / 1e3 / epochs
        return per_epoch, dict(kernels=len(ev) / epochs, kernel_ms=k)
    return per_epoch, tm.acc

def main():
    ap = argparse.ArgumentParser()
    for a in ("export", "case", "stage", "out"): ap.add_argument(a)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--nondeterministic", action="store_true")
    a = ap.parse_args()
    torch.use_deterministic_algorithms(not a.nondeterministic)
    dev = torch.device("cuda")
    snap = load_export(a.export); m = snap.meta
    g, cfg, params, _ = to_model(snap, dev); cfg.soft_n = True
    hard = a.stage == "sizing_prob"
    # copy check: same objective as model.forward
    with torch.no_grad():
        q = {k: v.detach().clone() for k, v in params.items()}
        o1 = M.forward(g, q, cfg)["objective"].item()
        o2 = forward_timed(g, q, cfg, lambda *x: None, False).item()
        assert o1 == o2, (o1, o2)
    rows, totals = [], {}
    for mode in ("plain", "sections", "levels", "kernels"):
        epochs = 5 if mode == "kernels" else a.epochs
        pe, acc = run(g, cfg, params, m, mode, epochs, a.warm, hard, dev)
        pe.sort(); med = pe[len(pe) // 2]; totals[mode] = med
        if mode == "kernels":
            print(f"[GPU_PROF] {a.case} {a.stage} kernels/epoch={acc['kernels']:.0f} kernel_ms={acc['kernel_ms']:.3f} plain_ms={totals['plain']:.3f}", flush=True)
            rows.append([a.case, a.stage, "gpu", "kernel_count_and_ms", -1, 0, 0, acc["kernels"], acc["kernel_ms"], "profiler", epochs])
            continue
        print(f"[GPU_PROF] {a.case} {a.stage} mode={mode} epoch_ms median={med:.3f} min={pe[0]:.3f} max={pe[-1]:.3f} n={len(pe)}", flush=True)
        rows.append([a.case, a.stage, "gpu", "epoch_total_" + mode, -1, 0, 0, med, min(pe), max(pe), len(pe)])
        if mode == "plain": continue
        for (name, l), v in sorted(acc.items()):
            v.sort(); w = g.level_ptr[l + 1] - g.level_ptr[l] if l >= 0 else 0
            ed = (len(g.up[l][0]) if name == "fanout_level" else len(g.down[l][0])) if l >= 0 else 0
            rows.append([a.case, a.stage, "gpu", mode + ":" + name, l, w, ed, v[len(v) // 2], v[0], v[-1], len(v)])
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow("case,stage,device,item,level,width,edges,median_ms,min_ms,max_ms,n".split(","))
        w.writerows(rows)

main()
