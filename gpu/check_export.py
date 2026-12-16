"""Self-consistency checks for a timing export (step 0 of the GPU prototype).

Rebuilds, in plain numpy, every part of one epoch whose semantics the GPU
model will rely on, and compares with the C++ values in the export:
graph structure, forward (delay, load/fanout, arrival, slack, area, LSE,
objective), the slack/arrival/membership gradients, and the Adam step.
The remaining backward pieces (gradFanout, gradN, gradU, type decoding)
are left to the reference model in step 1.

Usage: python gpu/check_export.py <snapshot_dir> [<snapshot_dir> ...]
"""
import sys

import numpy as np

from timing_export import load_export

TOLERANCE = 1e-9  # relative to the array's scale


class Report:
    def __init__(self):
        self.failures = 0

    def close(self, label, got, want):
        got = np.asarray(got, dtype=np.float64)
        want = np.asarray(want, dtype=np.float64)
        error = float(np.max(np.abs(got - want))) if got.size else 0.0
        scale = max(float(np.max(np.abs(want))) if want.size else 0.0, 1e-300)
        ok = error <= TOLERANCE * max(scale, 1.0)
        self.failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {label:<34} max_abs_err={error:.3e} scale={scale:.3e}")

    def true(self, label, condition):
        self.failures += not condition
        print(f"  {'ok  ' if condition else 'FAIL'} {label}")


def n_effective(n, meta):
    if not meta["soft_n"]:
        return np.floor(n + 0.5)  # std::round for n >= 0
    fraction = n - np.floor(n)
    step = 1.0 / (1.0 + np.exp(-meta["soft_n_k"] * (fraction - 0.5)))
    return np.floor(n) + step


def interp_delay(table, length, fanout):
    """interpDelayRaw over rows: table[N, L], length[N], fanout[N]."""
    out = np.zeros_like(fanout)
    single = length == 1
    out[single] = table[single, 0]
    multi = length >= 2
    lower = np.clip(np.floor(fanout[multi]).astype(np.int64), 1, length[multi] - 1)
    rows = np.nonzero(multi)[0]
    low = table[rows, lower - 1]
    high = table[rows, lower]
    out[multi] = low + (fanout[multi] - lower) * (high - low)
    return out


def anchored_log_a(slack, tau):
    x = -slack[slack < 0.0] / tau
    if x.size == 0:
        return 0.0
    top = x.max()
    if top < 50.0:
        return float(np.log1p(np.sum(np.expm1(x))))
    return float(top + np.log(np.exp(-top) + np.sum(np.exp(x - top) - np.exp(-top))))


def check(path):
    s = load_export(path)
    m, a = s.meta, s.a
    G, P = m["G"], m["P"]
    print(f"{path}: stage={m['stage']} epoch={m['epoch']} G={G} P={P} "
          f"T={m['T']} F={m['F']} K={m['K']} levels={a['level'].max() + 1}")
    r = Report()

    # --- structure -------------------------------------------------------
    cand, count, level = a["cand"], a["cand_count"], a["level"]
    valid = np.arange(m["K"])[None, :] < count[:, None]
    r.true("cand padding is -1 exactly past count", np.all((cand >= 0) == valid))
    parent_level = np.where(valid, level[np.clip(cand, 0, None)], -1)
    r.true("every candidate parent is on a lower level", np.all(parent_level < level[:, None]))
    r.true("only the root has no candidates", np.all((count == 0) == (a["node_kind"] == 0)))
    r.true("arg_parent is one of the candidates",
           np.all((a["fwd_arg_parent"] == -1) | np.any(cand == a["fwd_arg_parent"][:, None], axis=1)))

    # --- forward ---------------------------------------------------------
    n_eff = n_effective(a["param_n"], m)
    cell = a["fwd_cell_idx"]
    fanout, load = a["fwd_fanout"], a["fwd_load"]
    parent = a["fwd_arg_parent"]
    has_parent = parent >= 0

    fanout_rebuilt = a["is_leaf"].astype(np.float64)
    np.add.at(fanout_rebuilt, parent[has_parent], load[has_parent])
    r.close("fanout = leaf + sum(child load)", fanout_rebuilt, fanout)
    load_rebuilt = np.minimum(np.minimum(n_eff, 1.0) + np.maximum(1.0 - n_eff, 0.0) * fanout, fanout)
    r.close("load", load_rebuilt, load)

    delay_rebuilt = np.zeros((G, 2))
    for corner in range(2):
        table = a["lib_delay"][cell, corner]
        length = a["lib_delay_len"][cell, corner]
        delay_rebuilt[:, corner] = (np.maximum(n_eff - 1.0, 0.0) * a["lib_unit_delay"][cell, corner]
                                    + np.minimum(n_eff, 1.0) * interp_delay(table, length, fanout))
    r.close("delay", delay_rebuilt, a["fwd_delay"])

    arrival = a["fwd_arrival"]
    parent_arrival = np.where(has_parent[:, None], arrival[np.clip(parent, 0, None)], 0.0)
    r.close("arrival = delay + parent arrival", a["fwd_delay"] + parent_arrival, arrival)

    launch, capture = a["path_launch"], a["path_capture"]
    period_ss, period_ff = m["period_ss"], m["period_ff"]
    setup = (period_ss - 0.08 * period_ss - a["path_data_ss"]
             + arrival[capture, 0] - arrival[launch, 0])
    hold = a["path_data_ff"] - 0.05 * period_ff - (arrival[capture, 1] - arrival[launch, 1])
    r.close("setup slack", setup, a["fwd_setup_slack"])
    r.close("hold slack", hold, a["fwd_hold_slack"])
    setup, hold = a["fwd_setup_slack"], a["fwd_hold_slack"]
    r.close("setup TNS", setup[setup < 0].sum(), m["result_setup_tns"])
    r.close("hold TNS", hold[hold < 0].sum(), m["result_hold_tns"])
    r.close("area", np.sum(n_eff * a["lib_area"][cell]), m["result_area"])

    log_a_setup = anchored_log_a(setup, m["setup_lse_tau"])
    log_a_hold = anchored_log_a(hold, m["hold_lse_tau"])
    r.close("setup LSE", -m["setup_lse_tau"] * log_a_setup, m["setup_lse"])
    r.close("hold LSE", -m["hold_lse_tau"] * log_a_hold, m["hold_lse"])
    objective = (m["w_setup_lse"] * m["setup_lse"] + m["w_hold_lse"] * m["hold_lse"]
                 - m["w_area"] * m["result_area"] - m["w_fanout"] * m["result_fanout_penalty"])
    r.close("objective", objective, m["objective"])

    # --- backward (slack -> arrival -> membership) ------------------------
    grad_setup = np.where(setup < 0, m["w_setup_lse"]
                          * np.exp(-setup / m["setup_lse_tau"] - log_a_setup), 0.0)
    grad_hold = np.where(hold < 0, m["w_hold_lse"]
                         * np.exp(-hold / m["hold_lse_tau"] - log_a_hold), 0.0)
    r.close("grad setup slack", grad_setup, a["grad_setup_slack"])
    r.close("grad hold slack", grad_hold, a["grad_hold_slack"])

    grad_arrival = np.zeros((G, 2))
    np.add.at(grad_arrival[:, 0], launch, -a["grad_setup_slack"])
    np.add.at(grad_arrival[:, 1], launch, a["grad_hold_slack"])
    np.add.at(grad_arrival[:, 0], capture, a["grad_setup_slack"])
    np.add.at(grad_arrival[:, 1], capture, -a["grad_hold_slack"])
    prob = a["fwd_prob"]
    for current in range(level.max(), 0, -1):
        rows = np.nonzero(level == current)[0]
        for k in range(m["K"]):
            use = rows[valid[rows, k]]
            for corner in range(2):
                np.add.at(grad_arrival[:, corner], cand[use, k],
                          grad_arrival[use, corner] * prob[use, k])
    r.close("grad arrival (bottom-up)", grad_arrival, a["grad_arrival"])
    r.close("grad delay == grad arrival", a["grad_delay"], a["grad_arrival"])

    soft = a["fwd_prob_soft"]
    grad_prob = a["grad_membership_prob"]
    weighted = np.sum(grad_prob * soft, axis=1, keepdims=True)
    r.close("membership logits = softmax Jacobian", soft * (grad_prob - weighted),
            a["grad_membership_logits"])

    # --- Adam step -------------------------------------------------------
    beta1, beta2, eps = m["adam_beta1"], m["adam_beta2"], m["adam_eps"]
    correction1 = 1.0 - m["adam_beta1_power_pre"] * beta1
    correction2 = 1.0 - m["adam_beta2_power_pre"] * beta2
    trainable = a["trainable"].astype(bool)

    def adam(group, grad, rate, mask):
        param, moment1, moment2 = a["param_" + group], a["adam_m_" + group], a["adam_v_" + group]
        moment1 = beta1 * moment1 + (1 - beta1) * grad
        moment2 = beta2 * moment2 + (1 - beta2) * grad * grad
        stepped = param + rate * (moment1 / correction1) / (np.sqrt(moment2 / correction2) + eps)
        mask = mask.reshape(mask.shape + (1,) * (param.ndim - mask.ndim))
        return np.where(mask, stepped, param)

    family_size = a["type_family_size"].astype(np.float64)
    if m["type_interp"]:
        r.close("adam family logits", adam("family_logits", a["grad_family_logits"],
                                           m["logit_lr"], trainable), a["post_family_logits"])
        indices = np.clip(adam("family_indices", a["grad_family_indices"], m["logit_lr"], trainable),
                          0.0, family_size - 1.0)
        r.close("adam family indices (clamped)", indices, a["post_family_indices"])
    else:
        r.close("adam logits", adam("logits", a["grad_logits"], m["logit_lr"], trainable),
                a["post_logits"])
    member_mask = trainable[:, None] & valid
    r.close("adam membership logits", adam("membership_logits", a["grad_membership_logits"],
                                           m["logit_lr"], member_mask), a["post_membership_logits"])
    n_mask = trainable & a["trainable_n"].astype(bool) & (m["n_lr"] != 0.0)
    n_post = adam("n", a["grad_n"], m["n_lr"], n_mask)
    n_post = np.where(n_mask, np.clip(n_post, a["n_min"], m["n_upper"]), n_post)
    r.close("adam n (clamped)", n_post, a["post_n"])

    print(f"  -> {'PASS' if r.failures == 0 else f'{r.failures} FAILED'}\n")
    return r.failures


if __name__ == "__main__":
    failures = sum(check(path) for path in sys.argv[1:])
    sys.exit(1 if failures else 0)
