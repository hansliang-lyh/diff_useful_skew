#!/usr/bin/env python3
"""Epoch-by-epoch CPU (C++) vs GPU (train.py) comparison of one training run.

Input: TIMING_EXPORT_DIR snapshots of one stage at several epochs, the first
at epoch 0. Three things are measured at every snapshot epoch:
  one-step    GPU forward/backward/Adam restarted from the CPU state: the error
              the GPU adds in a single epoch (a trainer bug shows up here)
  trajectory  the GPU's own free run from the epoch-0 state, against the CPU
  control     the same Python trainer run on --control-device (default cpu),
              against the GPU run: same code, different summation order
one-step is also done without pinning zero-slack ties ("raw"): the LSE gradient
jumps at slack 0, so a tie can make a real one-epoch difference.
If one-step stays near rounding and trajectory grows like the control, the
difference is amplified rounding; a one-step jump means the trainers differ.

Usage: python gpu/compare_trajectory.py <export_dir> <stage> [--out x.csv]
"""
import argparse
import csv
import re
from pathlib import Path

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from model import PARAMETER_NAMES, active_parameters, apply_bounds, forward, mask_gradients
from test_golden import adam_step, pin_ties
from timing_export import load_export, to_model
from train import schedule


class Run:
    """The epoch loop of train.py, one step at a time (no checkpointing)."""

    def __init__(self, snapshot, device, full_meta):
        self.m = full_meta
        self.graph, self.cfg, self.params, self.order = to_model(snapshot, device)
        self.cfg.soft_n = True
        names = active_parameters(self.cfg, self.m["n_lr_base"])
        self.names = names
        for k in PARAMETER_NAMES:
            self.params[k].requires_grad_(k in names)
        self.opt = torch.optim.Adam(
            [{"params": [self.params[k]], "lr": 0.0, "name": k} for k in names],
            betas=(self.m["adam_beta1"], self.m["adam_beta2"]), eps=self.m["adam_eps"], maximize=True)

    def hyper(self, epoch):
        return schedule(self.m, epoch)

    def step(self, epoch):
        h = self.hyper(epoch)
        self.cfg.soft_n_k, self.cfg.tau_setup, self.cfg.tau_hold = h["soft_n_k"], h["tau_setup"], h["tau_hold"]
        for g in self.opt.param_groups:
            g["lr"] = h["n_lr"] if g["name"] == "n" else h["logit_lr"]
        for t in self.params.values():
            t.grad = None
        forward_out = forward(self.graph, self.params, self.cfg)
        forward_out["objective"].backward()
        mask_gradients(self.graph, self.params)
        self.opt.step()
        apply_bounds(self.graph, self.params, self.m["n_upper"])
        return float(forward_out["objective"].detach())


def diff(a, b):
    """max |a-b| over parameters (padding logits of -1e30 are skipped)."""
    out = {}
    for k in a:
        d = (a[k] - b[k]).abs()
        d = torch.where(a[k].abs() > 1e20, torch.zeros_like(d), d)
        out[k] = float(d.max()) if d.numel() else 0.0
    return out


def flips(a, b, graph, interp):
    n = {}
    real = graph.cand_mask
    score = lambda x: torch.where(real, x["membership_logits"], torch.full_like(x["membership_logits"], -1e31))
    n["parent"] = int((score(a).argmax(1) != score(b).argmax(1)).sum())
    key = "family_logits" if interp else "logits"
    n["type"] = int((a[key].argmax(1) != b[key].argmax(1)).sum())
    n["n"] = int((torch.floor(a["n"] + .5) != torch.floor(b["n"] + .5)).sum())
    return n


def model_order(snap, order, prefix, device):
    return {k: torch.as_tensor(np.ascontiguousarray(snap[prefix + k][order]), device=device)
            for k in PARAMETER_NAMES if prefix + k in snap.a}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("stage")
    ap.add_argument("--run-meta", type=Path, required=True,
                    help="meta.json train.py received for this stage (schedule)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--control-device", default="cpu")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    import json
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    snaps = {int(re.search(r"_e(\d+)$", p.name)[1]): p
             for p in args.export_dir.glob(args.stage + "_e*") if re.search(r"_e\d+$", p.name)}
    epochs = sorted(snaps)
    assert epochs[0] == 0, "need an epoch-0 snapshot"
    run_meta = json.loads(args.run_meta.read_text())
    first = load_export(snaps[0])
    for k in ("P",):   # G of a later stage depends on the topology result
        assert first.meta[k] == run_meta[k], f"{k}: export {first.meta[k]} vs run {run_meta[k]}"
    a, b = Run(first, device, run_meta), Run(first, torch.device(args.control_device), run_meta)
    rows, done = [], 0
    print(f"{args.stage}: G={first.meta['G']:.0f} P={first.meta['P']:.0f} interp={a.cfg.type_interp} "
          f"params={a.names} snapshots={len(epochs)}")
    for e in epochs:
        while done < e:
            a.step(done)
            b.step(done)
            done += 1
        snap = load_export(snaps[e])
        m = snap.meta
        cpu = {k: v for k, v in model_order(snap, a.order, "param_", device).items() if k in a.names}
        A = {k: a.params[k].detach().reshape(cpu[k].shape) for k in cpu}
        B = {k: b.params[k].detach().to(device).reshape(cpu[k].shape) for k in cpu}
        h = a.hyper(e)
        sched = max(abs(h[k1] - m[k2]) / abs(m[k2]) for k1, k2 in
                    (("logit_lr", "logit_lr"), ("soft_n_k", "soft_n_k"),
                     ("tau_setup", "setup_lse_tau"), ("tau_hold", "hold_lse_tau")) if m[k2])
        # one GPU epoch from the CPU state
        graph, cfg, params, order = to_model(snap, device)
        cfg.soft_n = True
        arr = {k: (v[order] if v.shape[:1] == (int(m["G"]),) else v) for k, v in snap.a.items()}
        out = forward(graph, params, cfg)
        ties = pin_ties(out["setup"], arr["fwd_setup_slack"], arr["grad_setup_slack"]) \
            + pin_ties(out["hold"], arr["fwd_hold_slack"], arr["grad_hold_slack"])
        fwd = abs(float(out["objective"].detach()) - m["objective"])
        cells = int((out["cell"].cpu().numpy() != arr["fwd_cell_idx"]).sum())
        out["objective"].backward()
        grad = max(float((params[k].grad.reshape(-1).cpu() -
                          torch.as_tensor(arr["grad_" + k]).reshape(-1)).abs().max())
                   for k in a.names)
        adam_step(graph, cfg, params, arr, m)
        post = model_order(snap, a.order, "post_", device)
        one = max(diff({k: params[k].detach().reshape(post[k].shape) for k in a.names},
                       {k: post[k] for k in a.names}).values())
        # the same step without pinning ties
        graph, cfg, params, order = to_model(snap, device)
        cfg.soft_n = True
        raw_out = forward(graph, params, cfg)
        raw_out["objective"].backward()
        adam_step(graph, cfg, params, arr, m)
        raw = diff({k: params[k].detach().reshape(post[k].shape) for k in a.names},
                   {k: post[k] for k in a.names})
        raw_max = max(raw.values())
        worst = max(raw, key=raw.get)
        row = dict(epoch=e, raw_param=raw_max, raw_group=worst, sched_rel=sched, onestep_obj=fwd, onestep_cells=cells, ties=ties,
                   onestep_grad=grad, onestep_param=one,
                   traj=max(diff(A, cpu).values()), control=max(diff(B, A).values()))
        full = lambda x: {k: (x[k] if k in x else a.params[k].detach()) for k in PARAMETER_NAMES}
        for k, v in flips(full(A), full(cpu), a.graph, a.cfg.type_interp).items():
            row["traj_flip_" + k] = v
        for k, v in flips(full(B), full(A), a.graph, a.cfg.type_interp).items():
            row["ctrl_flip_" + k] = v
        rows.append(row)
        print("e%4d sched=%.0e | one-step obj=%.1e cells=%d ties=%d grad=%.1e param=%.1e raw=%.1e(%s) | traj=%.1e "
              "flips p/t/n=%d/%d/%d | control=%.1e flips %d/%d/%d" % (
                  e, sched, fwd, cells, ties, grad, one, raw_max, worst, row["traj"], row["traj_flip_parent"],
                  row["traj_flip_type"], row["traj_flip_n"], row["control"], row["ctrl_flip_parent"],
                  row["ctrl_flip_type"], row["ctrl_flip_n"]), flush=True)
    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
