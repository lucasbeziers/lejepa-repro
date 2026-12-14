"""The run grid: every training cell needed for Table 1, the batch-budget curves and Table 9."""

from dataclasses import dataclass
from enum import Enum


class Objective(Enum):
    """Training objective. The value is the upstream `--mode` name."""

    SIGREG = "lejepa"
    VICREG = "whiten"
    INFONCE = "infonce"

    @property
    def paper_name(self) -> str:
        return {"lejepa": "SIGReg", "whiten": "VICReg", "infonce": "InfoNCE"}[self.value]


class CellGroup(Enum):
    """Why a cell is in the grid."""

    TABLE1 = "table1"
    BATCH_RESCUE = "batch_rescue"
    BATCH_CURVE = "batch_curve"
    SLICES = "slices"


TABLE1_LATENT_DIMS = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
TABLE1_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_BATCH_SIZE = 256
DEFAULT_SIGREG_SLICES = 256
# Seeds of the 3-seed runs (batch 1024 rescue, batch curves): not given by the paper or the code (PLAN section 10).
THREE_SEEDS = (0, 1, 2)
RESCUE_LATENT_DIM = 4096
RESCUE_BATCH_SIZE = 1024
BATCH_CURVE_LATENT_DIMS = (2048, 4096)
BATCH_CURVE_SIZES = (512, 1024, 2048)
# InfoNCE builds a batch x batch x N distance tensor: batch 1024 at N=4096 runs out of memory on an A100 40 GB.
INFONCE_BATCH_CURVE_SIZES = (512,)
# Table 9 "1024 slices" rows: one seed each, at batch 256 and batch 1024.
MANY_SLICES = 1024
SLICES_SEED = 0
# Upstream run.py trains K encoders per seed and keeps the lowest final loss when N <= 32 (paper App. H.10).
SELECTION_MAX_LATENT_DIM = 32
CANDIDATES_PER_SEED = 3
# Paper App. H.10: "for N > 1250 the evaluation set grows to 8N points" (the pinned code always uses 10 000).
EVAL_GROWTH_THRESHOLD = 1250
EVAL_POINTS_PER_DIM = 8
UPSTREAM_EVAL_POINTS = 10_000


@dataclass(frozen=True)
class RunCell:
    """One (group, N, objective, batch size, slices, seed) training cell."""

    group: CellGroup
    latent_dim: int
    objective: Objective
    seed: int
    batch_size: int = DEFAULT_BATCH_SIZE
    sigreg_slices: int = DEFAULT_SIGREG_SLICES

    @property
    def candidate_count(self) -> int:
        return CANDIDATES_PER_SEED if self.latent_dim <= SELECTION_MAX_LATENT_DIM else 1

    @property
    def paper_eval_points(self) -> int:
        """Evaluation set size described by the paper for this N."""
        if self.latent_dim > EVAL_GROWTH_THRESHOLD:
            return EVAL_POINTS_PER_DIM * self.latent_dim
        return UPSTREAM_EVAL_POINTS

    @property
    def name(self) -> str:
        """Unique, filesystem-safe name. Unlike upstream file names, it includes the batch size and slices."""
        return (
            f"{self.group.value}/N={self.latent_dim}_{self.objective.value}"
            f"_batch={self.batch_size}_slices={self.sigreg_slices}_seed={self.seed}"
        )


def build_grid() -> tuple[RunCell, ...]:
    """Return every cell of the validated plan, without duplicates."""
    cells: list[RunCell] = [
        RunCell(CellGroup.TABLE1, latent_dim, objective, seed)
        for latent_dim in TABLE1_LATENT_DIMS
        for objective in Objective
        for seed in TABLE1_SEEDS
    ]
    cells += [
        RunCell(CellGroup.BATCH_RESCUE, RESCUE_LATENT_DIM, Objective.SIGREG, seed, batch_size=RESCUE_BATCH_SIZE)
        for seed in THREE_SEEDS
    ]
    rescue_keys = {(RESCUE_LATENT_DIM, Objective.SIGREG, RESCUE_BATCH_SIZE)}
    for latent_dim in BATCH_CURVE_LATENT_DIMS:
        for objective in Objective:
            sizes = INFONCE_BATCH_CURVE_SIZES if objective is Objective.INFONCE else BATCH_CURVE_SIZES
            cells += [
                RunCell(CellGroup.BATCH_CURVE, latent_dim, objective, seed, batch_size=batch_size)
                for batch_size in sizes
                if (latent_dim, objective, batch_size) not in rescue_keys
                for seed in THREE_SEEDS
            ]
    cells += [
        RunCell(
            CellGroup.SLICES,
            RESCUE_LATENT_DIM,
            Objective.SIGREG,
            SLICES_SEED,
            batch_size=batch_size,
            sigreg_slices=MANY_SLICES,
        )
        for batch_size in (DEFAULT_BATCH_SIZE, RESCUE_BATCH_SIZE)
    ]
    return tuple(cells)
