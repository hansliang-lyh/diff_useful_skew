"""Load one TIMING_EXPORT_DIR snapshot written by src/diff_flow/timing_export.cpp.

All node arrays are in TimingEngine::graph order (G rows). Padding conventions:
  cand[G, K]            -1 past cand_count
  membership arrays     0 past cand_count
  type_families[F, S]   -1 past type_family_size
  lib_delay[T, 2, L]    repeats the last entry past lib_delay_len
node_kind: 0 root, 1 buffer, 2 DFF sink, 3 auxiliary slot.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

# Per-node scalars the C++ side writes as [G, 1]; F can also be 1, so the
# squeeze is by name rather than by shape.
_NODE_SCALARS = {
    "param_n", "post_n", "adam_m_n", "adam_v_n",
    "fwd_fanout", "fwd_load", "grad_n", "grad_fanout",
}


@dataclass
class Snapshot:
    meta: dict
    a: dict          # name -> np.ndarray
    names: list      # one per graph node

    def __getitem__(self, key):
        return self.a[key]


def to_model(snapshot, device, dtype=torch.float64):
    """(Graph, Config, params, order) for gpu/model.py from one snapshot.

    The model wants nodes sorted by level: model node i is export node
    order[i]. params hold the pre-step values in model order.
    """
    from model import Config, Graph, PARAMETER_NAMES

    a, m = snapshot.a, snapshot.meta
    order = np.argsort(a["level"], kind="stable")
    position = np.empty_like(order)
    position[order] = np.arange(len(order))
    node = lambda name: a[name][order]
    renumber = lambda index: np.where(index >= 0, position[np.maximum(index, 0)], -1)

    tensor = lambda x, kind=dtype: torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=kind)
    cand = renumber(node("cand"))
    graph = Graph(
        level=tensor(node("level"), torch.long),
        cand=tensor(np.maximum(cand, 0), torch.long),
        cand_mask=tensor(cand >= 0, torch.bool),
        is_leaf=tensor(node("is_leaf")),
        trainable=tensor(node("trainable"), torch.bool),
        trainable_n=tensor(node("trainable_n"), torch.bool),
        n_min=tensor(node("n_min")),
        lib_delay=tensor(a["lib_delay"]),
        lib_delay_len=tensor(a["lib_delay_len"], torch.long),
        lib_unit_delay=tensor(a["lib_unit_delay"]),
        lib_area=tensor(a["lib_area"]),
        family_cells=tensor(np.maximum(a["type_families"], 0), torch.long),
        family_size=tensor(a["type_family_size"], torch.long),
        launch=tensor(position[a["path_launch"]], torch.long),
        capture=tensor(position[a["path_capture"]], torch.long),
        data_ss=tensor(a["path_data_ss"]),
        data_ff=tensor(a["path_data_ff"]),
        period_ss=m["period_ss"],
        period_ff=m["period_ff"],
    )
    config = Config(
        w_setup=m["w_setup_lse"], w_hold=m["w_hold_lse"], w_area=m["w_area"],
        tau_setup=m["setup_lse_tau"], tau_hold=m["hold_lse_tau"],
        soft_n=bool(m["soft_n"]), soft_n_k=m["soft_n_k"], type_interp=bool(m["type_interp"]),
    )
    params = {name: tensor(node("param_" + name)).requires_grad_() for name in PARAMETER_NAMES}
    return graph, config, params, order


def load_export(path):
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    arrays = {}
    for file in sorted(path.glob("*.npy")):
        array = np.load(file)
        if file.stem in _NODE_SCALARS:
            array = array.reshape(-1)
        arrays[file.stem] = array
    names = (path / "names.txt").read_text().splitlines()
    return Snapshot(meta, arrays, names)
