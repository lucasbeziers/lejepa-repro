"""Render Table 1 and Tables 6-8 with the authors' own script, `experiments/analysis/make_table_scaling.py`.

The script reads one upstream `result.json` per (N, mode, seed) from a flat directory. We give it the selected
candidate of each batch-256 Table 1 cell, with the evaluation metrics replaced by the 8N-point ones when
N > 1250 (paper App. H.10); everything else is the file upstream wrote.
"""

import json
import subprocess
import sys
from pathlib import Path

from repro.analysis.collect import paper_protocol_metrics
from repro.grid import DEFAULT_BATCH_SIZE, DEFAULT_SIGREG_SLICES, CellGroup

AUTHOR_TABLE_SCRIPT = Path("analysis/make_table_scaling.py")  # relative to the upstream `experiments` directory


def write_author_inputs(summary_paths: list[Path], inputs_dir: Path) -> int:
    """Write the selected `result.json` of every batch-256 Table 1 cell under its upstream file name."""
    inputs_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for summary_path in summary_paths:
        summary = json.loads(summary_path.read_text())
        if (
            summary["group"] != CellGroup.TABLE1.value
            or summary["batch_size"] != DEFAULT_BATCH_SIZE
            or summary["sigreg_slices"] != DEFAULT_SIGREG_SLICES
        ):
            continue
        selected_index = summary["selected_candidate_index"]
        result_path = summary_path.parent / f"candidate_{selected_index}" / "result.json"
        result = json.loads(result_path.read_text())
        result |= paper_protocol_metrics(summary["candidates"][selected_index], summary["latent_dim"])
        result.pop("log")
        upstream_name = f"N={summary['latent_dim']}_{summary['objective']}_seed={summary['seed']}.json"
        (inputs_dir / upstream_name).write_text(json.dumps(result, indent=1))
        written += 1
    return written


def render_author_tables(experiments_dir: Path, inputs_dir: Path) -> str:
    """Run the authors' table script on `inputs_dir` and return its LaTeX output."""
    completed = subprocess.run(
        [sys.executable, str(AUTHOR_TABLE_SCRIPT), "--results_dir", str(inputs_dir.resolve())],
        cwd=experiments_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout
