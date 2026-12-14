"""Train every cell of the chosen groups on a local GPU, one after the other (the Modal app does the same in parallel).

    python -m repro.run_grid --groups table1,batch_rescue,batch_curve,slices --output-dir outputs/local

A cell whose `cell_summary.json` already exists is skipped, so an interrupted run can be resumed.
"""

import argparse
from pathlib import Path

import torch

from repro.analysis.collect import CELL_SUMMARY_FILE
from repro.grid import CellGroup, build_grid
from repro.run_cell import run_cell


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", default=",".join(group.value for group in CellGroup))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/local"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=None, help="smoke tests only: override the 20 000 steps")
    arguments = parser.parse_args()
    wanted_groups = {CellGroup(name) for name in arguments.groups.split(",")}
    cells = [cell for cell in build_grid() if cell.group in wanted_groups]
    cells_dir = arguments.output_dir / "cells"
    for position, cell in enumerate(cells, start=1):
        if (cells_dir / cell.name / CELL_SUMMARY_FILE).exists():
            print(f"[{position}/{len(cells)}] {cell.name}: already done")
            continue
        summary = run_cell(cell, cells_dir, arguments.device, arguments.steps)
        selected = summary.candidates[summary.selected_candidate_index]
        print(f"[{position}/{len(cells)}] {cell.name}: R2(h->z) {selected.paper_protocol_metrics['r2_hz']:.6f}")


if __name__ == "__main__":
    main()
