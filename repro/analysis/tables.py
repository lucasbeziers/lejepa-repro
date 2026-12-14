"""Aggregate cell results into Table 1, Table 9 and the batch-budget curves, next to the paper's numbers.

Aggregation follows the authors' `make_table_scaling.py`: mean and `np.std` (ddof = 0) over seeds; the
mixing column pools the runs of all three objectives.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from repro.analysis.collect import CellResult
from repro.grid import (
    BATCH_CURVE_LATENT_DIMS,
    BATCH_CURVE_SIZES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_SIGREG_SLICES,
    RESCUE_BATCH_SIZE,
    RESCUE_LATENT_DIM,
    TABLE1_LATENT_DIMS,
    THREE_SEEDS,
    CellGroup,
    Objective,
)


@dataclass(frozen=True)
class SeedStatistics:
    """Mean and population standard deviation over seeds, with the per-seed values."""

    mean: float
    std: float
    seeds: tuple[int, ...]
    values: tuple[float, ...]


@dataclass(frozen=True)
class PaperValue:
    """A number printed in the paper (std is None where the paper prints none)."""

    mean: float
    std: float | None


@dataclass(frozen=True)
class Comparison:
    """Obtained statistics next to the paper's number for one table cell."""

    obtained: SeedStatistics
    paper: PaperValue | None


@dataclass(frozen=True)
class Table1Row:
    """One row of Table 1: mixing R2(x -> z) and R2(h -> z) for each objective."""

    latent_dim: int
    batch_size: int
    mixing_r2_x_to_z: Comparison
    r2_h_to_z: tuple[tuple[Objective, Comparison], ...]


@dataclass(frozen=True)
class Table9Row:
    """One row of Table 9 (N = 4096): batch size and number of SIGReg slices."""

    objective: Objective
    batch_size: int
    sigreg_slices: int
    r2_h_to_z: Comparison
    orthogonality_error: Comparison
    final_alignment: Comparison


@dataclass(frozen=True)
class BatchCurvePoint:
    """R2(h -> z) at one (N, objective, batch size), over the three seeds shared by every batch size."""

    latent_dim: int
    objective: Objective
    batch_size: int
    r2_h_to_z: SeedStatistics


def seed_statistics(results: Iterable[CellResult], metric: str) -> SeedStatistics:
    """Mean and `np.std` (ddof = 0) of one metric, seeds in increasing order."""
    ordered = sorted(results, key=lambda result: result.seed)
    values = tuple(float(getattr(result, metric)) for result in ordered)
    if not values:
        raise ValueError(f"no result for metric {metric}")
    return SeedStatistics(
        mean=float(np.mean(values)),
        std=float(np.std(values)),
        seeds=tuple(result.seed for result in ordered),
        values=values,
    )


def build_table1(results: list[CellResult], paper_numbers: dict) -> tuple[Table1Row, ...]:
    """Table 1 at batch 256, plus the N = 4096 SIGReg batch-1024 rescue row printed by the paper."""
    by_key = _group_by_key(results)
    paper_rows = {row["latent_dim"]: row for row in paper_numbers["table1"]}
    rows: list[Table1Row] = []
    for latent_dim in TABLE1_LATENT_DIMS:
        paper_row = paper_rows[latent_dim]
        cells_by_objective = {
            objective: by_key[
                (CellGroup.TABLE1.value, latent_dim, objective, DEFAULT_BATCH_SIZE, DEFAULT_SIGREG_SLICES)
            ]
            for objective in Objective
        }
        pooled = [result for cells in cells_by_objective.values() for result in cells]
        rows.append(
            Table1Row(
                latent_dim=latent_dim,
                batch_size=DEFAULT_BATCH_SIZE,
                mixing_r2_x_to_z=Comparison(
                    seed_statistics(pooled, "r2_x_to_z"), _paper_value(paper_row["mixing_r2_x_to_z"])
                ),
                r2_h_to_z=tuple(
                    (
                        objective,
                        Comparison(
                            seed_statistics(cells, "r2_h_to_z"),
                            _paper_value(paper_row["r2_h_to_z"][objective.paper_name]),
                        ),
                    )
                    for objective, cells in cells_by_objective.items()
                ),
            )
        )
    rescue = paper_numbers["table1_rescue"]
    rescue_cells = by_key[
        (CellGroup.BATCH_RESCUE.value, RESCUE_LATENT_DIM, Objective.SIGREG, RESCUE_BATCH_SIZE, DEFAULT_SIGREG_SLICES)
    ]
    rows.append(
        Table1Row(
            latent_dim=RESCUE_LATENT_DIM,
            batch_size=RESCUE_BATCH_SIZE,
            mixing_r2_x_to_z=Comparison(seed_statistics(rescue_cells, "r2_x_to_z"), paper=None),
            r2_h_to_z=(
                (
                    Objective.SIGREG,
                    Comparison(seed_statistics(rescue_cells, "r2_h_to_z"), _paper_value(rescue["r2_h_to_z"])),
                ),
            ),
        )
    )
    return tuple(rows)


def build_table9(results: list[CellResult], paper_numbers: dict) -> tuple[Table9Row, ...]:
    """Table 9 rows (N = 4096), each from the runs of the same batch size and slice count."""
    by_setting: dict[tuple[Objective, int, int], list[CellResult]] = defaultdict(list)
    for result in results:
        if result.latent_dim != RESCUE_LATENT_DIM or result.group == CellGroup.BATCH_CURVE.value:
            continue
        by_setting[(result.objective, result.batch_size, result.sigreg_slices)].append(result)
    rows: list[Table9Row] = []
    for paper_row in paper_numbers["table9"]:
        objective = next(objective for objective in Objective if objective.paper_name == paper_row["objective"])
        slices = paper_row["sigreg_slices"] or DEFAULT_SIGREG_SLICES
        cells = by_setting[(objective, paper_row["batch_size"], slices)]
        rows.append(
            Table9Row(
                objective=objective,
                batch_size=paper_row["batch_size"],
                sigreg_slices=slices,
                r2_h_to_z=Comparison(seed_statistics(cells, "r2_h_to_z"), _paper_value(paper_row["r2_h_to_z"])),
                orthogonality_error=Comparison(
                    seed_statistics(cells, "orthogonality_error"), _paper_value(paper_row["orthogonality_error"])
                ),
                final_alignment=Comparison(
                    seed_statistics(cells, "final_alignment"), PaperValue(paper_row["final_alignment"], None)
                ),
            )
        )
    return tuple(rows)


def build_batch_curves(results: list[CellResult]) -> tuple[BatchCurvePoint, ...]:
    """R2(h -> z) against batch size at N = 2048 and 4096, on seeds 0, 1, 2 at every batch size.

    Batch 256 comes from the Table 1 runs (restricted to the same three seeds), batch 1024 at N = 4096 for SIGReg
    from the rescue runs, the other points from the batch-curve runs.
    """
    curve_groups = {CellGroup.TABLE1.value, CellGroup.BATCH_CURVE.value, CellGroup.BATCH_RESCUE.value}
    by_point: dict[tuple[int, Objective, int], list[CellResult]] = defaultdict(list)
    for result in results:
        if (
            result.group in curve_groups
            and result.latent_dim in BATCH_CURVE_LATENT_DIMS
            and result.sigreg_slices == DEFAULT_SIGREG_SLICES
            and result.seed in THREE_SEEDS
        ):
            by_point[(result.latent_dim, result.objective, result.batch_size)].append(result)
    batch_sizes = (DEFAULT_BATCH_SIZE, *BATCH_CURVE_SIZES)
    return tuple(
        BatchCurvePoint(latent_dim, objective, batch_size, seed_statistics(by_point[point], "r2_h_to_z"))
        for latent_dim in BATCH_CURVE_LATENT_DIMS
        for objective in Objective
        for batch_size in batch_sizes
        if (point := (latent_dim, objective, batch_size)) in by_point
    )


def _group_by_key(results: list[CellResult]) -> dict[tuple[str, int, Objective, int, int], list[CellResult]]:
    grouped: dict[tuple[str, int, Objective, int, int], list[CellResult]] = defaultdict(list)
    for result in results:
        grouped[result.key].append(result)
    return grouped


def _paper_value(entry: dict) -> PaperValue:
    return PaperValue(mean=entry["mean"], std=entry["std"])
