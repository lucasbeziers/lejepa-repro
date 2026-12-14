import json
from pathlib import Path

import numpy as np
import pytest

from repro.analysis.collect import CellResult
from repro.analysis.contract_audit import ContractAudit, PairContract, ProbeContract, SelectionContract
from repro.analysis.tables import build_batch_curves, build_table1, seed_statistics
from repro.analysis.verdict import Verdict, evaluate_criteria
from repro.grid import (
    BATCH_CURVE_LATENT_DIMS,
    RESCUE_BATCH_SIZE,
    RESCUE_LATENT_DIM,
    TABLE1_LATENT_DIMS,
    TABLE1_SEEDS,
    THREE_SEEDS,
    CellGroup,
    Objective,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def make_result(
    latent_dim: int,
    objective: Objective,
    seed: int,
    r2_h_to_z: float,
    group: CellGroup = CellGroup.TABLE1,
    batch_size: int = 256,
) -> CellResult:
    return CellResult(
        group=group.value,
        latent_dim=latent_dim,
        objective=objective,
        seed=seed,
        batch_size=batch_size,
        sigreg_slices=256,
        r2_h_to_z=r2_h_to_z,
        r2_h_to_z_upstream_eval=r2_h_to_z,
        r2_x_to_z=0.75,
        r2_z_to_h=r2_h_to_z,
        orthogonality_error=0.1,
        final_alignment=0.05,
        final_regularizer=1.0,
        selected_result_path=Path("unused"),
    )


def paper_like_results() -> list[CellResult]:
    """Seed values that pass every criterion, shaped like the paper's Table 1."""
    results: list[CellResult] = []
    for latent_dim in TABLE1_LATENT_DIMS:
        for seed in TABLE1_SEEDS:
            regularized = 0.66 if latent_dim == RESCUE_LATENT_DIM else 0.9995
            infonce = 0.9999 if latent_dim == 16 else 0.7
            results += [
                make_result(latent_dim, Objective.SIGREG, seed, regularized),
                make_result(latent_dim, Objective.VICREG, seed, regularized),
                make_result(latent_dim, Objective.INFONCE, seed, infonce),
            ]
    results += [
        make_result(RESCUE_LATENT_DIM, Objective.SIGREG, seed, 0.99945, CellGroup.BATCH_RESCUE, RESCUE_BATCH_SIZE)
        for seed in THREE_SEEDS
    ]
    return results


def passing_contracts() -> ContractAudit:
    return ContractAudit(
        pair=PairContract(0.95, 0.9025, 0.95, 1.0, 1e-3, True, True, True, True, True),
        selection=SelectionContract(30, 30, 0, 0.0),
        probe=ProbeContract(10, 10, 1e-8, 1e-6, ()),
    )


def test_seed_statistics_use_population_std_like_the_authors() -> None:
    results = [make_result(4, Objective.SIGREG, seed, value) for seed, value in [(1, 0.2), (0, 0.4), (2, 0.9)]]
    statistics = seed_statistics(results, "r2_h_to_z")
    assert statistics.seeds == (0, 1, 2)
    assert statistics.values == (0.4, 0.2, 0.9)
    assert statistics.std == pytest.approx(np.std([0.2, 0.4, 0.9], ddof=0))


def test_table1_pools_the_three_objectives_for_the_mixing_column() -> None:
    paper_numbers = json.loads((CONFIG_DIR / "paper_numbers.json").read_text())
    table1 = build_table1(paper_like_results(), paper_numbers)
    assert [row.latent_dim for row in table1] == [*TABLE1_LATENT_DIMS, RESCUE_LATENT_DIM]
    assert len(table1[0].mixing_r2_x_to_z.obtained.values) == len(Objective) * len(TABLE1_SEEDS)
    rescue_row = table1[-1]
    assert rescue_row.batch_size == RESCUE_BATCH_SIZE
    assert rescue_row.mixing_r2_x_to_z.paper is None


def test_batch_curves_use_the_same_three_seeds_at_every_batch_size() -> None:
    points = build_batch_curves(paper_like_results())
    assert {point.latent_dim for point in points} == set(BATCH_CURVE_LATENT_DIMS)
    assert all(point.r2_h_to_z.seeds == THREE_SEEDS for point in points)


def test_paper_like_results_are_verified() -> None:
    paper_numbers = json.loads((CONFIG_DIR / "paper_numbers.json").read_text())
    criteria = json.loads((CONFIG_DIR / "criteria.json").read_text())
    table1 = build_table1(paper_like_results(), paper_numbers)
    verdict, checks = evaluate_criteria(criteria, table1, passing_contracts())
    assert [check.criterion_id for check in checks] == ["V0", "V1", "V2", "V3"]
    assert verdict is Verdict.VERIFIED


def test_a_regularizer_below_threshold_at_2048_is_not_verified() -> None:
    paper_numbers = json.loads((CONFIG_DIR / "paper_numbers.json").read_text())
    criteria = json.loads((CONFIG_DIR / "criteria.json").read_text())
    results = [
        make_result(2048, Objective.SIGREG, result.seed, 0.998)
        if (result.latent_dim, result.objective, result.group) == (2048, Objective.SIGREG, CellGroup.TABLE1.value)
        else result
        for result in paper_like_results()
    ]
    verdict, checks = evaluate_criteria(criteria, build_table1(results, paper_numbers), passing_contracts())
    assert verdict is Verdict.INCONCLUSIVE
    assert not checks[1].is_passing
