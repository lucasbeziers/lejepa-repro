"""Read the cell summaries written by `repro.run_cell` and pick the numbers each table uses."""

import json
from dataclasses import dataclass
from pathlib import Path

from repro.grid import EVAL_GROWTH_THRESHOLD, Objective

CELL_SUMMARY_FILE = "cell_summary.json"
RESULT_FILE = "result.json"
# Upstream result keys of each objective's own regularizer loss (make_table_scaling.py, METHOD_SPECS).
REGULARIZER_LOSS_KEYS = {
    Objective.SIGREG: "final_sigreg",
    Objective.VICREG: "final_whiten",
    Objective.INFONCE: "final_loss",
}


@dataclass(frozen=True)
class CellResult:
    """The selected candidate of one cell, with the values the tables report.

    `r2_*` and `orthogonality_error` follow the paper's protocol: the authors' own evaluation up to N = 1250,
    the 8N-point re-evaluation above (App. H.10). Both come from the authors' `compute_all_metrics`.
    """

    group: str
    latent_dim: int
    objective: Objective
    seed: int
    batch_size: int
    sigreg_slices: int
    r2_h_to_z: float
    r2_h_to_z_upstream_eval: float
    r2_x_to_z: float
    r2_z_to_h: float
    orthogonality_error: float
    final_alignment: float
    final_regularizer: float
    selected_result_path: Path

    @property
    def key(self) -> tuple[str, int, Objective, int, int]:
        """Everything but the seed: the cells that are averaged together."""
        return (self.group, self.latent_dim, self.objective, self.batch_size, self.sigreg_slices)


def find_cell_summaries(runs_dirs: list[Path]) -> list[Path]:
    """Every `cell_summary.json` below the given run directories, sorted."""
    return sorted(path for runs_dir in runs_dirs for path in runs_dir.rglob(CELL_SUMMARY_FILE))


def paper_protocol_metrics(candidate: dict, latent_dim: int) -> dict[str, float]:
    """Upstream evaluation up to N = 1250, 8N-point re-evaluation above, as the paper describes."""
    if latent_dim > EVAL_GROWTH_THRESHOLD:
        return candidate["paper_protocol_metrics"]
    return candidate["upstream_metrics"]


def read_cell_result(summary_path: Path) -> CellResult:
    """Build the `CellResult` of the candidate the upstream rule selected."""
    summary = json.loads(summary_path.read_text())
    selected_index = summary["selected_candidate_index"]
    selected = summary["candidates"][selected_index]
    objective = Objective(summary["objective"])
    metrics = paper_protocol_metrics(selected, summary["latent_dim"])
    upstream = selected["upstream_metrics"]
    regularizer_key = REGULARIZER_LOSS_KEYS[objective]
    return CellResult(
        group=summary["group"],
        latent_dim=summary["latent_dim"],
        objective=objective,
        seed=summary["seed"],
        batch_size=summary["batch_size"],
        sigreg_slices=summary["sigreg_slices"],
        r2_h_to_z=metrics["r2_hz"],
        r2_h_to_z_upstream_eval=upstream["r2_hz"],
        r2_x_to_z=metrics["r2_xz"],
        r2_z_to_h=metrics["r2_zh"],
        orthogonality_error=metrics["orth_err_normalized"],
        final_alignment=upstream["final_align"],
        final_regularizer=selected["final_loss"] if objective is Objective.INFONCE else upstream[regularizer_key],
        selected_result_path=summary_path.parent / f"candidate_{selected_index}" / RESULT_FILE,
    )
