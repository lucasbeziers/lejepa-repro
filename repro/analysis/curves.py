"""Objective curves: losses and R2 logged by the upstream engine during training, averaged over seeds."""

import json
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from repro.analysis.collect import CellResult
from repro.grid import DEFAULT_BATCH_SIZE, DEFAULT_SIGREG_SLICES, CellGroup, Objective

# Series of the upstream `log` dict shown on the curves. InfoNCE's own loss is the total (not alignment + regularizer).
LOGGED_SERIES = ("align", "sigreg", "whiten", "total", "r2_hz", "r2_zh")


@dataclass(frozen=True)
class ObjectiveCurve:
    """Seed-mean training curves of one (N, objective) at batch 256."""

    latent_dim: int
    objective: Objective
    seeds: tuple[int, ...]
    steps: tuple[int, ...]
    series: tuple[tuple[str, tuple[float, ...]], ...]


def build_objective_curves(results: list[CellResult]) -> tuple[ObjectiveCurve, ...]:
    """One curve per (N, objective) of the Table 1 runs, from the selected candidate of each seed."""
    by_setting: dict[tuple[int, Objective], list[CellResult]] = defaultdict(list)
    for result in results:
        if (
            result.group == CellGroup.TABLE1.value
            and result.batch_size == DEFAULT_BATCH_SIZE
            and result.sigreg_slices == DEFAULT_SIGREG_SLICES
        ):
            by_setting[(result.latent_dim, result.objective)].append(result)
    curves: list[ObjectiveCurve] = []
    for (latent_dim, objective), cells in sorted(by_setting.items(), key=lambda item: (item[0][0], item[0][1].value)):
        ordered = sorted(cells, key=lambda result: result.seed)
        logs = [json.loads(result.selected_result_path.read_text())["log"] for result in ordered]
        steps = logs[0]["step"]
        if any(log["step"] != steps for log in logs):
            raise ValueError(f"seeds of N={latent_dim} {objective.paper_name} were logged at different steps")
        curves.append(
            ObjectiveCurve(
                latent_dim=latent_dim,
                objective=objective,
                seeds=tuple(result.seed for result in ordered),
                steps=tuple(steps),
                series=tuple(
                    (name, tuple(float(value) for value in np.mean([log[name] for log in logs], axis=0)))
                    for name in LOGGED_SERIES
                ),
            )
        )
    return tuple(curves)
