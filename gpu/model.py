"""Differentiable clock-tree timing model -- the plain PyTorch reference.

The same model as src/diff_flow (forward.cpp + backward.cpp), written as
ordinary autograd code:

* Every hard choice (buffer type, parent) uses the straight-through
  estimator `hard + (soft - soft.detach())`: the forward pass sees the
  one-hot choice, the backward pass sees the softmax. That is exactly what
  the hand-written C++ backward computes, so no backward code is needed.
* Nodes are sorted by dependency level, so every level is a contiguous
  slice. The two tree recurrences (fanout bottom-up, arrival top-down) loop
  over levels and touch each edge once; the values computed so far are kept
  as a list of per-level tensors and concatenated, so autograd never sees an
  in-place write.

Shapes: G graph nodes, K candidate parents per node, T buffer types,
F type families of up to S cells, L delay-table entries, P timing paths.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

PADDING_LOGIT = -1e30  # exp() underflows to exactly 0, unlike -inf it never makes NaN


@dataclass
class Graph:
    level: torch.Tensor           # [G] long, dependency level, non-decreasing
    cand: torch.Tensor            # [G, K] long, candidate parents (padding -> 0)
    cand_mask: torch.Tensor       # [G, K] bool
    is_leaf: torch.Tensor         # [G] float, 1 for DFF sinks
    trainable: torch.Tensor       # [G] bool, False only for the root
    trainable_n: torch.Tensor     # [G] bool
    n_min: torch.Tensor           # [G]
    lib_delay: torch.Tensor       # [T, 2, L] delay at fanout 1..L, SS and FF corner
    lib_delay_len: torch.Tensor   # [T, 2] long, real table length
    lib_unit_delay: torch.Tensor  # [T, 2] delay at fanout 1
    lib_area: torch.Tensor        # [T]
    family_cells: torch.Tensor    # [F, S] long, cells by family (padding -> 0)
    family_size: torch.Tensor     # [F] long
    launch: torch.Tensor          # [P] long
    capture: torch.Tensor         # [P] long
    data_ss: torch.Tensor         # [P]
    data_ff: torch.Tensor         # [P]
    period_ss: float
    period_ff: float

    def __post_init__(self):
        assert bool((self.level[1:] >= self.level[:-1]).all()), "nodes must be sorted by level"
        ptr = torch.cat([self.level.new_zeros(1), torch.bincount(self.level).cumsum(0)])
        self.level_ptr = ptr.tolist()   # level l is nodes level_ptr[l] : level_ptr[l + 1]

        # One entry per (child, candidate parent) edge, grouped two ways:
        #   down[l]: edges whose child is on level l    (arrival, top-down)
        #   up[l]:   edges whose parent is on level l   (fanout, bottom-up)
        # Indices are pre-shifted to what each sweep indexes into.
        child, slot = self.cand_mask.nonzero(as_tuple=True)   # sorted by child
        parent = self.cand[child, slot]
        self.edge_child, self.edge_slot = child, slot
        by_child = torch.searchsorted(child, ptr).tolist()
        order = torch.argsort(parent, stable=True)
        by_parent = torch.searchsorted(parent[order], ptr).tolist()
        self.down, self.up = [], []
        for l in range(self.depth):
            start, end = self.level_ptr[l], self.level_ptr[l + 1]
            edges = torch.arange(by_child[l], by_child[l + 1], device=child.device)
            # child local to level l; parent global (always on a lower level)
            self.down.append((edges, child[edges] - start, parent[edges]))
            edges = order[by_parent[l]:by_parent[l + 1]]
            # parent local to level l; child relative to the first node below level l
            self.up.append((edges, parent[edges] - start, child[edges] - end))

    @property
    def depth(self):
        return len(self.level_ptr) - 1

    @property
    def num_types(self):
        return self.lib_area.shape[0]


@dataclass
class Config:
    w_setup: float
    w_hold: float
    w_area: float
    tau_setup: float
    tau_hold: float
    soft_n: bool
    soft_n_k: float
    type_interp: bool    # True: family logits + continuous index; False: plain type logits
    # The LSE penalizes slack below these margins instead of below 0, so the
    # soft optimum keeps paths slightly positive and rounding to hard choices
    # is less likely to push them negative. 0 reproduces the C++ objective.
    setup_margin: float = 0.0
    hold_margin: float = 0.0


# Parameters are a dict of [G, ...] tensors:
#   logits [G, T], family_logits [G, F], family_indices [G, F],
#   membership_logits [G, K], n [G]
PARAMETER_NAMES = ("logits", "family_logits", "family_indices", "membership_logits", "n")


def straight_through(hard, soft):
    return hard + (soft - soft.detach())


def effective_n(n, cfg, hard):
    """Buffer count as the model sees it (TimingEngine::nEffFwd / nEffGrad)."""
    if hard or not cfg.soft_n:
        return straight_through(torch.floor(n + 0.5), n)  # std::round, gradient 1
    fraction = n - torch.floor(n)
    return torch.floor(n) + torch.sigmoid(cfg.soft_n_k * (fraction - 0.5))


def cell_weights(g, p, cfg):
    """[G, T] one-hot buffer type per node, straight-through to the type parameters."""
    T = g.num_types
    if not cfg.type_interp:
        soft = torch.softmax(p["logits"], dim=1)
        return straight_through(F.one_hot(soft.argmax(1), T).to(soft.dtype), soft)

    # Each family proposes the cell at its rounded index; the family logits
    # pick one family. Gradients: softmax over families, and a central
    # difference along the selected family's cell order for the index.
    rows = torch.arange(p["family_logits"].shape[0], device=g.cand.device)
    prob = torch.softmax(p["family_logits"], dim=1)                         # [G, F]
    last = (g.family_size - 1)[None, :]
    position = torch.minimum(torch.floor(p["family_indices"].detach() + 0.5).long().clamp(min=0), last)
    proposal = g.family_cells[torch.arange(len(g.family_size), device=rows.device)[None, :], position]
    family = p["family_logits"].argmax(1)                                   # [G]
    dtype = prob.dtype

    weights = F.one_hot(proposal[rows, family], T).to(dtype)
    weights = weights + ((prob - prob.detach())[:, :, None] * F.one_hot(proposal, T).to(dtype)).sum(1)

    size = g.family_size[family]
    center = position[rows, family]
    lower = (center - 1).clamp(min=0)
    upper = torch.minimum(center + 1, size - 1)
    span = (upper - lower).clamp(min=1).to(dtype)
    direction = (F.one_hot(g.family_cells[family, upper], T) - F.one_hot(g.family_cells[family, lower], T)).to(dtype)
    direction = direction * ((size >= 2).to(dtype) / span)[:, None]
    index = p["family_indices"][rows, family]
    return weights + (index - index.detach())[:, None] * direction


def parent_weights(g, p):
    """[G, K] one-hot parent per node (zero for the root), straight-through to the membership logits."""
    logits = p["membership_logits"].masked_fill(~g.cand_mask, PADDING_LOGIT)
    soft = torch.softmax(logits, dim=1) * g.cand_mask
    hard = F.one_hot(soft.argmax(1), g.cand.shape[1]).to(soft.dtype) * g.cand_mask
    return straight_through(hard, soft)


def type_delays(g, fanout):
    """[G, T, 2] delay of every buffer type driving `fanout` (interpDelayRaw)."""
    length = g.lib_delay_len[None]                                   # [1, T, 2]
    f = fanout[:, None, None]                                        # [G, 1, 1]
    lower = torch.minimum(torch.floor(f).clamp(min=1), (length - 1).clamp(min=1).to(f.dtype))
    low_index = lower.long() - 1
    high_index = torch.minimum(lower.long(), length - 1)
    table = g.lib_delay[None].expand(fanout.shape[0], -1, -1, -1)  # [G, T, 2, L]
    low = table.gather(3, low_index[..., None]).squeeze(3)
    high = table.gather(3, high_index[..., None]).squeeze(3)
    return low + (f - lower) * (high - low)


def violation_lse(slack, tau):
    """Smooth sum of negative slacks (anchoredViolationLse): -tau * log(1 + sum expm1(-s/tau))."""
    x = torch.where(slack < 0, -slack / tau, torch.zeros_like(slack))
    top = x.detach().max()
    if top < 50.0:
        log_a = torch.log1p(torch.expm1(x).sum())
    else:  # shift by the max so nothing overflows
        floor = torch.exp(-top)
        log_a = top + torch.log(floor + (torch.where(slack < 0, torch.exp(x - top), floor) - floor).sum())
    return -tau * log_a


def forward(g, p, cfg, hard=False):
    """One timing evaluation. Returns the objective (to maximize) and every intermediate."""
    U = cell_weights(g, p, cfg)                       # [G, T]
    P = parent_weights(g, p)                          # [G, K]
    n = effective_n(p["n"], cfg, hard)                # [G]

    # n < 1 drives the node's fanout with a fraction n of a buffer; n >= 1 adds
    # n - 1 chained buffers in front of one driver. Branches match the C++ ties.
    below = n < 1
    driver = torch.where(below, n, torch.ones_like(n))
    spare = torch.where(below, 1 - n, torch.zeros_like(n))
    serial = torch.where(below, torch.zeros_like(n), n - 1)

    edge_weight = P[g.edge_child, g.edge_slot]

    # Bottom-up: a node's fanout is the P-weighted load of its candidate
    # children, which all sit on deeper levels. `deeper` holds the loads of
    # every level below the current one, deepest last.
    fanouts, loads, deeper = [], [], None
    for l in reversed(range(g.depth)):
        start, end = g.level_ptr[l], g.level_ptr[l + 1]
        edges, parent_local, child_below = g.up[l]
        fanout = g.is_leaf[start:end]
        if len(edges):
            fanout = fanout.index_add(0, parent_local, edge_weight[edges] * deeper[child_below])
        uncapped = driver[start:end] + spare[start:end] * fanout
        load = torch.where(uncapped <= fanout, uncapped, fanout)
        fanouts.insert(0, fanout)
        loads.insert(0, load)
        deeper = torch.cat(loads)
    fanout, load = torch.cat(fanouts), deeper

    driven = (U[:, :, None] * type_delays(g, fanout)).sum(1)          # [G, 2]
    delay = serial[:, None] * (U @ g.lib_unit_delay) + driver[:, None] * driven

    # Top-down: arrival = delay + P-weighted arrival of the candidate parents,
    # which all sit on shallower levels. `above` holds every level so far.
    arrivals, above = [], None
    for l in range(g.depth):
        start, end = g.level_ptr[l], g.level_ptr[l + 1]
        edges, child_local, parent = g.down[l]
        arrival = delay[start:end]
        if len(edges):
            arrival = arrival.index_add(0, child_local, edge_weight[edges, None] * above[parent])
        arrivals.append(arrival)
        above = torch.cat(arrivals)
    arrival = above

    skew_ss = arrival[g.capture, 0] - arrival[g.launch, 0]
    skew_ff = arrival[g.capture, 1] - arrival[g.launch, 1]
    setup = g.period_ss - 0.08 * g.period_ss - g.data_ss + skew_ss
    hold = g.data_ff - 0.05 * g.period_ff - skew_ff

    area = (n * (U @ g.lib_area)).sum()
    setup_lse = violation_lse(setup - cfg.setup_margin, cfg.tau_setup)
    hold_lse = violation_lse(hold - cfg.hold_margin, cfg.tau_hold)
    objective = cfg.w_setup * setup_lse + cfg.w_hold * hold_lse - cfg.w_area * area

    return dict(objective=objective, U=U, P=P, n_eff=n, fanout=fanout, load=load,
                delay=delay, arrival=arrival, setup=setup, hold=hold, area=area,
                setup_lse=setup_lse, hold_lse=hold_lse,
                cell=U.detach().argmax(1), parent=torch.where(
                    g.cand_mask.any(1), g.cand.gather(1, P.detach().argmax(1, keepdim=True)).squeeze(1),
                    torch.full_like(g.cand[:, 0], -1)))


def active_parameters(cfg, n_lr):
    """Names of the parameter groups one optimizer step updates."""
    names = ["family_logits", "family_indices"] if cfg.type_interp else ["logits"]
    names.append("membership_logits")
    if n_lr != 0.0:
        names.append("n")
    return names


def mask_gradients(g, p):
    """Zero the gradients of entries that are not optimized (root, frozen n)."""
    for name, tensor in p.items():
        if tensor.grad is None:
            continue
        mask = g.trainable & g.trainable_n if name == "n" else g.trainable
        tensor.grad.mul_(mask.reshape(mask.shape + (1,) * (tensor.dim() - 1)))


@torch.no_grad()
def apply_bounds(g, p, n_upper):
    p["family_indices"].copy_(torch.minimum(p["family_indices"].clamp(min=0),
                                            (g.family_size - 1).to(p["family_indices"].dtype)[None, :]))
    frozen = ~(g.trainable & g.trainable_n)
    clamped = torch.minimum(torch.maximum(p["n"], g.n_min), torch.full_like(p["n"], n_upper))
    p["n"].copy_(torch.where(frozen, p["n"], clamped))
