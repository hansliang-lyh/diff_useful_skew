"""Step 1 golden test: gpu/model.py against the C++ engine, one epoch per snapshot.

For each TIMING_EXPORT_DIR snapshot: run the PyTorch forward on the exported
pre-step parameters, compare every forward value, backpropagate, compare
every gradient the C++ backward produced, then take one Adam step from the
exported Adam state and compare the post-step parameters.

Usage: python gpu/test_golden.py [--device cuda|cpu] <snapshot_dir> [...]
"""
import argparse
import math
import sys
import time

import numpy as np
import torch

from model import active_parameters, apply_bounds, forward, mask_gradients
from timing_export import load_export, to_model

TOLERANCE = 1e-10  # max |error| relative to max(|reference|, 1)


class Report:
    def __init__(self):
        self.failures = 0

    def close(self, label, got, want):
        got = got.detach().cpu().numpy() if torch.is_tensor(got) else np.asarray(got)
        want = np.asarray(want)
        got, want = got.astype(np.float64).reshape(want.shape), want.astype(np.float64)
        error = float(np.max(np.abs(got - want))) if want.size else 0.0
        scale = float(np.max(np.abs(want))) if want.size else 0.0
        ok = error <= TOLERANCE * max(scale, 1.0)
        self.failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {label:<26} max_abs_err={error:.2e}  scale={scale:.2e}")

    def equal(self, label, got, want):
        got = got.detach().cpu().numpy()
        mismatches = int(np.sum(got != want))
        self.failures += mismatches != 0
        print(f"  {'ok  ' if mismatches == 0 else 'FAIL'} {label:<26} mismatches={mismatches}")


def adam_step(graph, cfg, params, a, m):
    """One torch.optim.Adam step (maximize) starting from the C++ Adam state."""
    steps = round(math.log(m["adam_beta1_power_pre"]) / math.log(m["adam_beta1"]))
    groups = []
    names = active_parameters(cfg, m["n_lr"])
    for name in names:
        rate = m["n_lr"] if name == "n" else m["logit_lr"]
        groups.append({"params": [params[name]], "lr": rate})
    optimizer = torch.optim.Adam(groups, betas=(m["adam_beta1"], m["adam_beta2"]),
                                 eps=m["adam_eps"], maximize=True)
    for name in names:
        tensor = params[name]
        # maximize=True makes torch keep the first moment of the NEGATED gradient.
        optimizer.state[tensor] = {
            "step": torch.tensor(float(steps), dtype=torch.float64),
            "exp_avg": -torch.as_tensor(a["adam_m_" + name], device=tensor.device).reshape(tensor.shape).clone(),
            "exp_avg_sq": torch.as_tensor(a["adam_v_" + name], device=tensor.device).reshape(tensor.shape).clone(),
        }
    for name in params:
        if name not in names:
            params[name].grad = None
    mask_gradients(graph, params)
    optimizer.step()
    apply_bounds(graph, params, m["n_upper"])


def pin_ties(slack, reference_slack, reference_grad):
    """Paths whose slack is ~0 can land on opposite sides of 0 in the two
    engines (summation order moves the last bit), and the LSE gradient jumps
    there. Give those paths the C++ gradient so the rest stays comparable."""
    reference_slack = torch.as_tensor(reference_slack, device=slack.device)
    ties = ((slack.detach() < 0) != (reference_slack < 0)) & (slack.detach().abs() < 1e-12) \
        & (reference_slack.abs() < 1e-12)
    if ties.any():
        pinned = torch.as_tensor(reference_grad, device=slack.device)
        slack.register_hook(lambda grad: torch.where(ties, pinned, grad))
    return int(ties.sum())


def check(path, device):
    snapshot = load_export(path)
    m = snapshot.meta
    graph, cfg, params, order = to_model(snapshot, device)
    position = np.empty_like(order)
    position[order] = np.arange(len(order))
    # C++ arrays in model node order; path arrays are unchanged.
    a = {name: (value[order] if value.shape[:1] == (m["G"],) else value)
         for name, value in snapshot.a.items()}
    a["fwd_arg_parent"] = np.where(a["fwd_arg_parent"] >= 0,
                                   position[np.maximum(a["fwd_arg_parent"], 0)], -1)
    print(f"{path}: stage={m['stage']} epoch={m['epoch']} G={m['G']} P={m['P']} "
          f"depth={graph.depth} K={m['K']} interp={cfg.type_interp} device={device}")
    r = Report()

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    out = forward(graph, params, cfg)
    ties = pin_ties(out["setup"], a["fwd_setup_slack"], a["grad_setup_slack"]) \
        + pin_ties(out["hold"], a["fwd_hold_slack"], a["grad_hold_slack"])
    for name in ("U", "setup", "hold"):
        out[name].retain_grad()
    out["objective"].backward()
    if ties:
        print(f"  note: {ties} path(s) with slack ~0 on opposite sides of 0; pinned to the C++ gradient")
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    r.equal("cell index", out["cell"], a["fwd_cell_idx"])
    r.equal("arg parent", out["parent"], a["fwd_arg_parent"])
    r.close("U (one-hot)", out["U"], a["fwd_U"])
    r.close("fanout", out["fanout"], a["fwd_fanout"])
    r.close("load", out["load"], a["fwd_load"])
    r.close("delay", out["delay"], a["fwd_delay"])
    r.close("arrival", out["arrival"], a["fwd_arrival"])
    r.close("setup slack", out["setup"], a["fwd_setup_slack"])
    r.close("hold slack", out["hold"], a["fwd_hold_slack"])
    r.close("area", out["area"], m["result_area"])
    r.close("setup LSE", out["setup_lse"], m["setup_lse"])
    r.close("hold LSE", out["hold_lse"], m["hold_lse"])
    r.close("objective", out["objective"], m["objective"])

    r.close("d/d setup slack", out["setup"].grad, a["grad_setup_slack"])
    r.close("d/d hold slack", out["hold"].grad, a["grad_hold_slack"])
    r.close("d/d U", out["U"].grad, a["grad_U"])
    r.close("d/d n", params["n"].grad, a["grad_n"])
    r.close("d/d membership logits", params["membership_logits"].grad, a["grad_membership_logits"])
    if cfg.type_interp:
        r.close("d/d family logits", params["family_logits"].grad, a["grad_family_logits"])
        r.close("d/d family indices", params["family_indices"].grad, a["grad_family_indices"])
    else:
        r.close("d/d logits", params["logits"].grad, a["grad_logits"])

    adam_step(graph, cfg, params, a, m)
    for name in active_parameters(cfg, m["n_lr"]):
        r.close(f"Adam step: {name}", params[name], a["post_" + name])

    print(f"  forward+backward {elapsed * 1e3:.1f} ms (first call includes warm-up)")
    print(f"  -> {'PASS' if r.failures == 0 else f'{r.failures} FAILED'}\n")
    return r.failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("snapshots", nargs="+")
    args = parser.parse_args()
    device = torch.device(args.device)
    failures = sum(check(path, device) for path in args.snapshots)
    sys.exit(1 if failures else 0)
