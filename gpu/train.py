"""External trainer for the C++ flow: one DifferentiableFlow::run() on the GPU.

The C++ binary calls `GPU_TRAINER <dir>` (see src/diff_flow/timing_export.h)
for every optimization stage. <dir> holds the graph, the starting parameters
and the stage schedule; this script runs the epochs and writes
best_<group>.npy back in the C++ graph order.

Per local epoch e it replays the C++ schedule exactly:
  rate  = base * decay^e
  progress = (stage_epoch_offset + e) / max(1, stage_epochs - 1)
  softK, tau_setup, tau_hold go geometrically from start to end
then does one soft forward/backward and an Adam step (fresh Adam per run,
as in C++). With hard_checkpoint it also evaluates the hard choices every
epoch and keeps the parameters with the best contest score; otherwise the
final parameters are the result.

Usage: python gpu/train.py <dir> [--device cuda] [--log-every 100]
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

# Deterministic mode (on by default) needs this set before CUDA initializes.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from model import PARAMETER_NAMES, active_parameters, apply_bounds, forward, mask_gradients
from timing_export import load_export, to_model


def schedule(m, epoch):
    progress = (m["stage_epoch_offset"] + epoch) / max(1, m["stage_epochs"] - 1)
    geometric = lambda start, end, t: start * (end / start) ** t
    decay = m["lr_decay"] ** epoch
    return dict(
        logit_lr=m["logit_lr_base"] * decay,
        n_lr=m["n_lr_base"] * decay,
        soft_n_k=geometric(m["soft_k_start"], m["soft_k_end"], min(max(progress, 0.0), 1.0)),
        tau_setup=geometric(m["setup_tau_start"], m["setup_tau_end"], progress),
        tau_hold=geometric(m["hold_tau_start"], m["hold_tau_end"], progress),
    )


@torch.no_grad()
def hard_result(graph, params, cfg):
    """TNS/WNS/area of the hard choices (TimingEngine::forward(true))."""
    out = forward(graph, params, cfg, hard=True)
    setup, hold = out["setup"], out["hold"]
    values = torch.stack([out["area"], setup.clamp(max=0).sum(), setup.min().clamp(max=0),
                          hold.clamp(max=0).sum(), hold.min().clamp(max=0)]).tolist()
    return dict(zip(("area", "setup_tns", "setup_wns", "hold_tns", "hold_wns"), values))


def contest_score(m, r):
    ratio = lambda value, initial: 1.0 - value / initial if initial != 0 else 0.0
    setup = ratio(r["setup_tns"], m["baseline_setup_tns"]) + ratio(r["setup_wns"], m["baseline_setup_wns"])
    hold = ratio(r["hold_tns"], m["baseline_hold_tns"]) + ratio(r["hold_wns"], m["baseline_hold_wns"])
    area = ratio(r["area"], m["baseline_area"])
    return m["contest_alpha"] * setup + m["contest_beta"] * hold + m["contest_gamma"] * area


def train(directory, device, log_every, setup_margin=0.0, hold_margin=0.0):
    directory = Path(directory)
    snapshot = load_export(directory)
    m = snapshot.meta
    if m["adam_beta1_power_pre"] != 1.0:
        raise ValueError("expected a fresh Adam at the start of a run")
    graph, cfg, params, order = to_model(snapshot, device)
    cfg.soft_n = True   # run() optimizes the soft-n model; hard checkpoints round n
    cfg.setup_margin, cfg.hold_margin = setup_margin, hold_margin
    names = active_parameters(cfg, m["n_lr_base"])
    for name in PARAMETER_NAMES:
        params[name].requires_grad_(name in names)
    groups = [{"params": [params[name]], "lr": 0.0, "name": name} for name in names]
    optimizer = torch.optim.Adam(groups, betas=(m["adam_beta1"], m["adam_beta2"]),
                                 eps=m["adam_eps"], maximize=True)

    epochs, hard_checkpoint = int(m["run_epochs"]), bool(m["hard_checkpoint"])
    deadline = float(m.get("deadline_unix", 0.0))
    print(f"[train] {m['stage']}: epochs={epochs} G={m['G']} P={m['P']} depth={graph.depth} "
          f"interp={cfg.type_interp} hard_checkpoint={hard_checkpoint} device={device} "
          f"margin(setup={cfg.setup_margin:g}, hold={cfg.hold_margin:g}) "
          f"budget={deadline - time.time() if deadline else math.inf:.1f}s", flush=True)
    best, best_score, best_epoch = None, -math.inf, -1
    started = time.perf_counter()

    # Deadline: the schedule is replayed on a "virtual" epoch axis. When the
    # measured speed says the requested epochs will not fit, each real epoch
    # advances the schedule by `stride` > 1, so lr decay / tau / softK still
    # run start to end, just in fewer steps. Re-planned every REPLAN epochs.
    REPLAN, WRITE_RESERVE = 50, 3.0
    virtual, stride, epoch, mark = 0.0, 1.0, 0, (time.time(), 0)
    while True:
        if deadline and epoch and epoch % REPLAN == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.time()
            per_epoch = (now - mark[0]) / (epoch - mark[1])
            mark = (now, epoch)
            capacity = (deadline - WRITE_RESERVE - now) / per_epoch    # real epochs that still fit
            stride = max(1.0, (epochs - 1 - virtual) / max(capacity - 1.0, 1.0))
        if deadline and time.time() + WRITE_RESERVE > deadline:
            print(f"[train] {m['stage']}: deadline reached at epoch {epoch} "
                  f"(schedule position {virtual:.0f}/{epochs})", flush=True)
            break
        h = schedule(m, virtual)
        cfg.soft_n_k, cfg.tau_setup, cfg.tau_hold = h["soft_n_k"], h["tau_setup"], h["tau_hold"]
        for group in groups:
            group["lr"] = h["n_lr"] if group["name"] == "n" else h["logit_lr"]

        for tensor in params.values():
            tensor.grad = None
        out = forward(graph, params, cfg)
        out["objective"].backward()
        mask_gradients(graph, params)
        optimizer.step()
        apply_bounds(graph, params, m["n_upper"])

        score = None
        if hard_checkpoint:
            result = hard_result(graph, params, cfg)
            score = contest_score(m, result)
            if score > best_score:
                best_score, best_epoch = score, epoch
                best = {name: tensor.detach().clone() for name, tensor in params.items()}

        last = virtual >= epochs - 1
        if log_every and ((epoch + 1) % log_every == 0 or last):
            position = f" (schedule {virtual + 1:.0f})" if stride > 1 else ""
            line = (f"[train] {m['stage']} epoch {epoch + 1:5d}/{epochs}{position} "
                    f"soft J={out['objective'].item(): .6f} "
                    f"setupLSE={out['setup_lse'].item(): .5f} area={out['area'].item():.1f}")
            if score is not None:
                line += f" hard score={score:.5f} (best {best_score:.5f} @ {best_epoch + 1})"
            print(f"{line}  {time.perf_counter() - started:.1f}s", flush=True)
        epoch += 1
        if last:
            break
        virtual = min(virtual + stride, epochs - 1.0)

    if best is None:
        best = {name: tensor.detach().clone() for name, tensor in params.items()}
    for name in PARAMETER_NAMES:
        values = best[name].cpu().numpy()
        in_cpp_order = np.empty_like(values)
        in_cpp_order[order] = values
        np.save(directory / f"best_{name}.npy", np.ascontiguousarray(in_cpp_order, dtype=np.float64))
    seconds = time.perf_counter() - started
    summary = dict(stage=m["stage"], epochs=epoch, requested_epochs=epochs, seconds=seconds,
                   ms_per_epoch=1e3 * seconds / max(epoch, 1),
                   hard_checkpoint=hard_checkpoint, best_score=best_score if hard_checkpoint else None,
                   best_epoch=best_epoch + 1 if hard_checkpoint else None)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[train] {m['stage']} done: {seconds:.1f}s ({summary['ms_per_epoch']:.1f} ms/epoch)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--setup-margin", type=float, default=0.0,
                        help="optimize setup slack against this margin (ns) instead of 0")
    parser.add_argument("--hold-margin", type=float, default=0.0,
                        help="optimize hold slack against this margin (ns) instead of 0")
    parser.add_argument("--nondeterministic", action="store_true",
                        help="allow nondeterministic CUDA kernels (~15%% faster); fp64 atomics in "
                             "index_add then reorder between runs and large cases diverge after a "
                             "few hundred epochs")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(not args.nondeterministic)
    train(args.directory, torch.device(args.device), args.log_every,
          args.setup_margin, args.hold_margin)
