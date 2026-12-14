"""Rough A100 time estimates (from the GPU probe of 2026-12-06, docs/PLAN.md section 3 bis) to pack cells into
containers. Only used for scheduling and budget checks, never for results."""

from collections.abc import Sequence

from repro.grid import Objective, RunCell

UPSTREAM_STEPS = 20_000
UPSTREAM_EVALUATIONS = 49  # engine.py logs at steps 0, 100, ..., 900 and every 500 steps up to 20 000
PYTHON_OVERHEAD_MS_PER_STEP = 4.0
REFERENCE_LATENT_DIM = 4096
REFERENCE_BATCH_SIZE = 256
# Extra milliseconds per step at N = 4096, batch 256, measured on an A100 40 GB (rounded up).
EXTRA_MS_AT_REFERENCE = {Objective.SIGREG: 5.0, Objective.VICREG: 7.0, Objective.INFONCE: 14.0}
EVAL_SECONDS_AT_REFERENCE = 2.8  # 10 000 points at N = 4096
MIN_EVAL_SECONDS = 0.05
PROBE_SECONDS_AT_REFERENCE = 120.0  # float64 probe on CPU, 32 768 points at N = 4096
CANDIDATE_OVERHEAD_SECONDS = 15.0


def estimated_minutes(cell: RunCell, steps_override: int | None = None) -> float:
    """Estimated A100 minutes to train and evaluate every candidate of `cell`."""
    steps = steps_override or UPSTREAM_STEPS
    dim_ratio = cell.latent_dim / REFERENCE_LATENT_DIM
    batch_ratio = cell.batch_size / REFERENCE_BATCH_SIZE
    if cell.objective is Objective.INFONCE:
        extra_ms = EXTRA_MS_AT_REFERENCE[cell.objective] * dim_ratio * batch_ratio**2
    else:
        extra_ms = EXTRA_MS_AT_REFERENCE[cell.objective] * dim_ratio**2 * batch_ratio
    training_seconds = steps * (PYTHON_OVERHEAD_MS_PER_STEP + extra_ms) / 1000
    evaluation_count = UPSTREAM_EVALUATIONS * steps / UPSTREAM_STEPS
    evaluation_seconds = evaluation_count * max(MIN_EVAL_SECONDS, EVAL_SECONDS_AT_REFERENCE * dim_ratio**2)
    probe_seconds = PROBE_SECONDS_AT_REFERENCE * dim_ratio**2 * cell.paper_eval_points / (8 * REFERENCE_LATENT_DIM)
    candidate_seconds = training_seconds + evaluation_seconds + probe_seconds + CANDIDATE_OVERHEAD_SECONDS
    return cell.candidate_count * candidate_seconds / 60


def pack_cells(cells: Sequence[RunCell], target_minutes: float, steps_override: int | None = None) -> list[list[str]]:
    """Group cell names into container batches of about `target_minutes` (first fit, longest cells first)."""
    batches: list[list[str]] = []
    batch_minutes: list[float] = []
    for cell in sorted(cells, key=lambda cell: estimated_minutes(cell, steps_override), reverse=True):
        minutes = estimated_minutes(cell, steps_override)
        for index, used_minutes in enumerate(batch_minutes):
            if used_minutes + minutes <= target_minutes:
                batches[index].append(cell.name)
                batch_minutes[index] += minutes
                break
        else:
            batches.append([cell.name])
            batch_minutes.append(minutes)
    return batches
