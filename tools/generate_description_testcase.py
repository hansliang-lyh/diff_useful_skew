#!/usr/bin/env python3
"""Generate the testcase shown in the ICCAD 2026 Contest D description."""

from __future__ import annotations

import argparse
from pathlib import Path


CLK_TREE = \
"""
Root: ROOT_CLK
    [1] BUF_0 (REALBUF_X8)
        [2] BUF_4 (REALBUF_X4)
            [3] FF_37 (FIFO) (SINK)
            [3] FF_12 (FIFO) (SINK)
        [2] BUF_81 (REALBUF_X8)
            [3] BUF_51 (REALBUF_X2)
                [4] FF_47 (FIFO) (SINK)
            [3] FF_5 (FIFO) (SINK)
        [2] FF_24 (FIFO) (SINK)
"""


BUF_LIB = \
"""
cell (REALBUF_X2) {
SIZE 0.5 BY 0.5
SS_DELAY 0.051 0.062 0.085 0.108
FF_DELAY 0.020 0.029 0.039 0.05
}
cell (REALBUF_X4) {
SIZE 0.9 BY 0.5
SS_DELAY 0.030 0.041 0.049 0.082
FF_DELAY 0.013 0.016 0.029 0.042
}
cell (REALBUF_X8) {
SIZE 2 BY 0.5
SS_DELAY 0.015 0.022 0.032 0.05 0.076
FF_DELAY 0.006 0.0098 0.0152 0.0247 0.0372
}
"""


LATE_DELAY_RPT = \
"""
Clock Period : 0.3
#Path   launch DFF  capture DFF data path delay
-----------------------------------------------------------------------------------------------------------
Path1 : FF_5    ->  FF_12   0.162
Path2 : FF_37   ->  FF_47   0.207
"""

EARLY_DELAY_RPT = \
"""
Clock Period : 0.3
#Path   launch DFF  capture DFF data path delay
-----------------------------------------------------------------------------------------------------------
Path1 : FF_5    ->  FF_12   0.023
Path2 : FF_37   ->  FF_47   0.054
"""

EXPECTED_MODIFIED_CLK_TREE = \
"""
Root: ROOT_CLK
    [1] BUF_0 (REALBUF_X8)
        [2] BUF_4 (REALBUF_X4)
            [3] FF_37 (FIFO) (SINK)
            [3] FF_12 (FIFO) (SINK)
        [2] BUF_81 (REALBUF_X4)
            [3] BUF_51 (REALBUF_X2)
                [4] FF_47 (FIFO) (SINK)
            [3] NEW_BUF_0 (REALBUF_X2)
                [4] FF_5 (FIFO) (SINK)
        [2] FF_24 (FIFO) (SINK)
"""


def write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the testcase from the contest description PDF."
    )
    parser.add_argument(
        "--out",
        default="testcase0",
        help="Output testcase directory. Existing testcase files are overwritten.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    write(out_dir / "clk_tree.structure", CLK_TREE)
    write(out_dir / "buf.lib", BUF_LIB)
    write(out_dir / "SS_delay.rpt", EARLY_DELAY_RPT)
    write(out_dir / "FF_delay.rpt", LATE_DELAY_RPT)
    write(out_dir / "expected_modified_clk_tree.structure", EXPECTED_MODIFIED_CLK_TREE)


if __name__ == "__main__":
    main()
