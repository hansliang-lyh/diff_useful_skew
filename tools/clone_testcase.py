#!/usr/bin/env python3
"""Clone a contest testcase into independent timing regions."""

import argparse
import random
import re
import shutil
from pathlib import Path

STRUCTURE_RE = re.compile(
    r"^\s*\[(?P<level>\d+)\]\s+(?P<name>\S+)\s+"
    r"\((?P<type>[^)]+)\)(?P<sink>\s+\(SINK\))?\s*$"
)
PATH_RE = re.compile(
    r"^Path\d+\s*:\s*(?P<launch>\S+)\s+->\s+"
    r"(?P<capture>\S+)\s+(?P<delay>[-+0-9.eE]+)\s*$"
)
CELL_RE = re.compile(r"^\s*cell\s*\(\s*([^)\s]+)\s*\)")
SS_DELAY_RE = re.compile(r"^\s*SS_DELAY\s+(.+?)\s*$")


def arguments():
    parser = argparse.ArgumentParser(
        description="Clone a testcase into independent timing regions."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--copies", type=int, default=10)
    parser.add_argument("--distribution-buffer")
    parser.add_argument(
        "--delay-jitter", type=float, default=0.0, metavar="FRACTION",
        help="optional independent delay jitter, e.g. 0.03",
    )
    parser.add_argument("--seed", type=int, default=777)
    return parser.parse_args()


def required(directory, name):
    path = directory / name
    if not path.is_file():
        raise SystemExit(f"missing required input: {path}")
    return path.read_text(encoding="utf-8")


def liberty_cells(text):
    names, fanouts, current = [], {}, None
    for line in text.splitlines():
        cell = CELL_RE.match(line)
        if cell:
            current = cell.group(1)
            names.append(current)
            continue
        delay = SS_DELAY_RE.match(line)
        if delay and current:
            fanouts[current] = len(delay.group(1).split())
    if not names or any(name not in fanouts for name in names):
        raise SystemExit("could not parse buf.lib cells and SS_DELAY tables")
    return names, fanouts


def structure_cells(text):
    cells, saw_root = [], False
    for line in text.splitlines():
        if line.startswith("Root:"):
            saw_root = True
            continue
        if not line.strip():
            continue
        match = STRUCTURE_RE.match(line)
        if not match:
            raise SystemExit(f"unsupported structure line: {line!r}")
        cells.append((
            int(match.group("level")), match.group("name"),
            match.group("type"), match.group("sink") is not None,
        ))
    if not saw_root or not cells:
        raise SystemExit("source clock tree is empty or has no Root line")
    if len({cell[1] for cell in cells}) != len(cells):
        raise SystemExit("source structure contains duplicate cell names")
    return cells


def render_structure(cells, copies, buffer_type, max_fanout):
    groups = (copies + max_fanout - 1) // max_fanout
    top_groups = (groups + max_fanout - 1) // max_fanout
    if top_groups > max_fanout:
        raise SystemExit(
            f"{copies} copies exceed the three-level limit {max_fanout ** 3}"
        )

    lines = ["Root: ROOT_CLK"]
    dffs = sum(cell[3] for cell in cells)
    buffers = len(cells) - dffs
    extra_buffers = groups + copies
    level_offset = 2

    if groups > max_fanout:
        extra_buffers += top_groups
        level_offset = 3
        for top_group in range(top_groups):
            lines.append(f"\t[1] DIST_T{top_group} ({buffer_type})")
            group_begin = top_group * max_fanout
            group_end = min(group_begin + max_fanout, groups)
            for group in range(group_begin, group_end):
                lines.append(f"\t\t[2] DIST_G{group} ({buffer_type})")
                begin = group * max_fanout
                end = min(begin + max_fanout, copies)
                for region in range(begin, end):
                    prefix = f"R{region}_"
                    lines.append(
                        f"\t\t\t[3] {prefix}ROOT_BUF ({buffer_type})"
                    )
                    for level, name, cell_type, sink in cells:
                        suffix = " (SINK)" if sink else ""
                        lines.append(
                            f"{chr(9) * (level + level_offset)}"
                            f"[{level + level_offset}] {prefix}{name} "
                            f"({cell_type}){suffix}"
                        )
    else:
        for group in range(groups):
            lines.append(f"\t[1] DIST_G{group} ({buffer_type})")
            begin = group * max_fanout
            end = min((group + 1) * max_fanout, copies)
            for region in range(begin, end):
                prefix = f"R{region}_"
                lines.append(f"\t\t[2] {prefix}ROOT_BUF ({buffer_type})")
                for level, name, cell_type, sink in cells:
                    suffix = " (SINK)" if sink else ""
                    lines.append(
                        f"{chr(9) * (level + level_offset)}"
                        f"[{level + level_offset}] {prefix}{name} "
                        f"({cell_type}){suffix}"
                    )

    return (
        "\n".join(lines) + "\n",
        buffers * copies + extra_buffers,
        dffs * copies,
    )


def report_paths(text):
    period, paths = None, []
    for line in text.splitlines():
        if line.startswith("Clock Period"):
            period = line.split(":", 1)[1].strip()
        match = PATH_RE.match(line)
        if match:
            paths.append((
                match.group("launch"), match.group("capture"),
                float(match.group("delay")),
            ))
    if period is None or not paths:
        raise SystemExit("timing report has no clock period or paths")
    return period, paths


def render_report(text, copies, jitter, rng):
    period, paths = report_paths(text)
    lines = [
        f"Clock Period : {period}",
        "#Path       launch DFF    ->  capture DFF      data path delay",
        "----------------------------------------------------------------------------",
    ]
    index = 1
    for region in range(copies):
        prefix = f"R{region}_"
        for launch, capture, delay in paths:
            value = delay * (1.0 + rng.uniform(-jitter, jitter))
            lines.append(
                f"Path{index} :\t{prefix}{launch} ->  "
                f"{prefix}{capture}\t{value:.6f}"
            )
            index += 1
    return "\n".join(lines) + "\n", len(paths) * copies


def main():
    args = arguments()
    if args.copies < 1:
        raise SystemExit("--copies must be positive")
    if not 0.0 <= args.delay_jitter <= 0.25:
        raise SystemExit("--delay-jitter must be between 0 and 0.25")

    structure = required(args.source, "clk_tree.structure")
    liberty = required(args.source, "buf.lib")
    ss = required(args.source, "SS_delay.rpt")
    ff = required(args.source, "FF_delay.rpt")
    cell_names, fanouts = liberty_cells(liberty)
    buffer_type = args.distribution_buffer or cell_names[-1]
    if buffer_type not in fanouts:
        raise SystemExit(f"unknown distribution buffer: {buffer_type}")

    tree, buffers, dffs = render_structure(
        structure_cells(structure), args.copies,
        buffer_type, fanouts[buffer_type],
    )
    ss_out, ss_count = render_report(
        ss, args.copies, args.delay_jitter, random.Random(args.seed)
    )
    ff_out, ff_count = render_report(
        ff, args.copies, args.delay_jitter, random.Random(args.seed + 1)
    )
    if ss_count != ff_count:
        raise SystemExit("SS and FF reports have different path counts")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "clk_tree.structure").write_text(tree, encoding="utf-8")
    (args.out / "SS_delay.rpt").write_text(ss_out, encoding="utf-8")
    (args.out / "FF_delay.rpt").write_text(ff_out, encoding="utf-8")
    shutil.copyfile(args.source / "buf.lib", args.out / "buf.lib")
    print(f"generated {args.out}")
    print(
        f"  copies={args.copies}, buffer={buffer_type}, "
        f"max_fanout={fanouts[buffer_type]}"
    )
    print(f"  buffers={buffers}, DFFs={dffs}, paths/corner={ss_count}")


if __name__ == "__main__":
    main()
