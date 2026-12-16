"""Replay one exported stage with per-epoch diagnostics (for convergence studies).

Same loop as train.py, but it can switch the type model and the hyperparameters
from the command line and records, every epoch:
  soft objective / setup LSE / hold LSE / soft area,
  hard setup WNS/TNS, hold WNS/TNS, area and contest score,
  type churn (nodes whose hard type changed this step) and mean |size step|,
  confidence of the type choice (top-1 minus top-2 logit, prob mode),
  mean absolute gradient of the type parameters.

Usage:
  python gpu/diagnose.py <stage_dir> <out.npz> [--type-model interp|prob]
      [--epochs N] [--lr X] [--decay X] [--bias X] [--device cuda]
"""
import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from model import PARAMETER_NAMES, active_parameters, apply_bounds, forward, mask_gradients
from timing_export import load_export, to_model
from train import contest_score, hard_result, schedule


def hard_type(g, p, cfg):
    """Index of the chosen type per node (position along the size order of type_families)."""
    if cfg.type_interp:
        family = p["family_logits"].argmax(1)
        rows = torch.arange(len(family), device=family.device)
        last = g.family_size[family] - 1
        position = torch.minimum(torch.floor(p["family_indices"][rows, family] + 0.5).long().clamp(min=0), last)
        return g.family_cells[family, position]
    return p["logits"].argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("out")
    ap.add_argument("--type-model", choices=["interp", "prob", "export"], default="export")
    ap.add_argument("--epochs", type=int, default=0, help="0: run_epochs from meta")
    ap.add_argument("--lr", type=float, default=0.0, help="logit lr base (0: from meta)")
    ap.add_argument("--decay", type=float, default=0.0, help="lr decay per epoch (0: from meta)")
    ap.add_argument("--bias", type=float, default=0.0,
                    help="prob mode: re-seed logits with this bias on the current type (0: keep export)")
    ap.add_argument("--cap", type=float, default=0.0,
                    help="prob mode: keep every logit within this distance of the row max (0: off)")
    ap.add_argument("--wd", type=float, default=0.0,
                    help="prob mode: decoupled decay of the logits toward their row mean (bounds the margin ~1/wd)")
    ap.add_argument("--init", default="", help="start from parameters saved with --save (same graph)")
    ap.add_argument("--from-best", action="store_true",
                    help="start from best_<group>.npy in the stage dir (the checkpoint the flow kept)")
    ap.add_argument("--final-phase", action="store_true",
                    help="hold soft_k / tau at their end-of-stage values for the whole run")
    ap.add_argument("--w-setup", type=float, default=1.0, help="scale the setup LSE weight")
    ap.add_argument("--w-area", type=float, default=1.0, help="scale the area weight")
    ap.add_argument("--tau-setup", type=float, default=1.0, help="scale the setup tau schedule")
    ap.add_argument("--save", default="", help="torch.save the final parameters here")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)

    snapshot = load_export(args.directory)
    if args.from_best:
        for name in PARAMETER_NAMES:
            snapshot.a[f"param_{name}"] = snapshot.a[f"best_{name}"]
    m = dict(snapshot.meta)
    if args.final_phase:
        for key in ("soft_k", "setup_tau", "hold_tau"):
            m[f"{key}_start"] = m[f"{key}_end"]
    m["setup_tau_start"] *= args.tau_setup
    m["setup_tau_end"] *= args.tau_setup
    g, cfg, p, order = to_model(snapshot, torch.device(args.device))
    cfg.soft_n = True
    cfg.w_setup *= args.w_setup
    cfg.w_area *= args.w_area
    if args.type_model != "export":
        cfg.type_interp = args.type_model == "interp"
    if args.epochs:
        m["run_epochs"] = args.epochs
    if args.lr:
        m["logit_lr_base"] = args.lr
    if args.decay:
        m["lr_decay"] = args.decay
    if args.init:
        for k, v in torch.load(args.init).items():
            p[k] = v.to(p[k].device)
    if not cfg.type_interp and args.bias:
        current = p["logits"].argmax(1)
        p["logits"] = torch.zeros_like(p["logits"])
        p["logits"][torch.arange(len(current), device=current.device), current] = args.bias

    names = active_parameters(cfg, m["n_lr_base"])
    for name in PARAMETER_NAMES:
        p[name].requires_grad_(name in names)
    groups = [{"params": [p[n]], "lr": 0.0, "name": n} for n in names]
    opt = torch.optim.Adam(groups, betas=(m["adam_beta1"], m["adam_beta2"]), eps=m["adam_eps"], maximize=True)

    # position of each type in the (single) size order, for |size step|
    rank = torch.empty(g.num_types, dtype=torch.long, device=g.cand.device)
    rank[g.family_cells[0, : g.family_size[0]]] = torch.arange(int(g.family_size[0]), device=rank.device)
    mask = g.trainable
    keys = ["J", "setup_lse", "hold_lse", "area_soft", "score", "swns", "stns", "hwns", "htns", "area",
            "churn", "step", "margin", "grad", "lr"]
    rec = {k: [] for k in keys}
    epochs = int(m["run_epochs"])
    print(f"[diag] {m['stage']} interp={cfg.type_interp} epochs={epochs} lr={m['logit_lr_base']} "
          f"decay={m['lr_decay']} params={names}", flush=True)
    with torch.no_grad():
        prev = hard_type(g, p, cfg)
    for e in range(epochs):
        h = schedule(m, e)
        cfg.soft_n_k, cfg.tau_setup, cfg.tau_hold = h["soft_n_k"], h["tau_setup"], h["tau_hold"]
        for grp in groups:
            grp["lr"] = h["n_lr"] if grp["name"] == "n" else h["logit_lr"]
        for t in p.values():
            t.grad = None
        out = forward(g, p, cfg)
        out["objective"].backward()
        mask_gradients(g, p)
        type_param = "family_indices" if cfg.type_interp else "logits"
        grad = p[type_param].grad.abs()[mask].mean().item()
        opt.step()
        apply_bounds(g, p, m["n_upper"])
        with torch.no_grad():
            if args.wd and not cfg.type_interp:
                logits = p["logits"]
                logits.sub_(h["logit_lr"] * args.wd * (logits - logits.mean(1, keepdim=True)) * mask[:, None])
            if args.cap and not cfg.type_interp:
                logits = p["logits"]
                logits.sub_(logits.max(1, keepdim=True).values).clamp_(min=-args.cap)
            r = hard_result(g, p, cfg)
            cur = hard_type(g, p, cfg)
            changed = (cur != prev) & mask
            churn = changed.sum().item()
            step = (rank[cur] - rank[prev]).abs()[changed].float().mean().item() if churn else 0.0
            prev = cur
            if cfg.type_interp:
                margin = float("nan")
            else:
                top2 = p["logits"][mask].topk(2, dim=1).values
                margin = (top2[:, 0] - top2[:, 1]).mean().item()
        vals = dict(J=out["objective"].item(), setup_lse=out["setup_lse"].item(),
                    hold_lse=out["hold_lse"].item(), area_soft=out["area"].item(),
                    score=contest_score(m, r), swns=r["setup_wns"], stns=r["setup_tns"],
                    hwns=r["hold_wns"], htns=r["hold_tns"], area=r["area"] / m["baseline_area"],
                    churn=churn, step=step, margin=margin, grad=grad, lr=h["logit_lr"])
        for k in keys:
            rec[k].append(vals[k])
        if (e + 1) % 250 == 0:
            print(f"[diag] {e + 1:5d} score={vals['score']:.4f} wns={r['setup_wns']:.4f} "
                  f"tns={r['setup_tns']:.2f} area={vals['area']:.4f} churn={churn} step={step:.2f}", flush=True)
    if args.save:
        torch.save({k: v.detach().cpu() for k, v in p.items()}, args.save)
    np.savez(args.out, **{k: np.array(v) for k, v in rec.items()},
             meta=np.array(str(dict(stage=m["stage"], interp=cfg.type_interp, **{k: m[k] for k in
                            ("logit_lr_base", "lr_decay", "run_epochs")}))))


if __name__ == "__main__":
    main()
