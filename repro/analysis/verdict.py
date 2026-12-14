"""Apply the validated criteria V0-V3 (`repro/config/criteria.json`) to the aggregated results."""

import math
from dataclasses import dataclass
from enum import Enum

from repro.analysis.contract_audit import ContractAudit
from repro.analysis.tables import Table1Row
from repro.grid import Objective

R2_DECIMAL_FACTOR = 10**6


class Verdict(Enum):
    VERIFIED = "verified"
    FALSIFIED = "falsified"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class CriterionCheck:
    """One criterion, the obtained values it looked at, and whether it holds."""

    criterion_id: str
    statement: str
    is_passing: bool
    evidence: tuple[str, ...]


def _truncated(value: float) -> str:
    """Six decimals, truncated (not rounded) like the paper's tables."""
    return f"{math.floor(value * R2_DECIMAL_FACTOR) / R2_DECIMAL_FACTOR:.6f}"


def _objective(paper_name: str) -> Objective:
    return next(objective for objective in Objective if objective.paper_name == paper_name)


def _seed_mean(row: Table1Row, objective: Objective) -> float:
    return dict(row.r2_h_to_z)[objective].obtained.mean


def check_v0(criterion: dict, contracts: ContractAudit) -> CriterionCheck:
    return CriterionCheck(
        criterion["id"],
        criterion["statement"],
        contracts.is_passing,
        (
            f"pairs: {contracts.pair.is_passing}",
            f"selection: {contracts.selection.consistent_cells}/{contracts.selection.audited_cells} cells consistent",
            f"probe: {contracts.probe.agreeing_encoders}/{contracts.probe.audited_encoders} encoders within "
            f"{criterion['probe_agreement_tolerance']:g} (largest difference "
            f"{contracts.probe.largest_difference_to_upstream:.2e})",
        ),
    )


def check_v1(criterion: dict, table1: tuple[Table1Row, ...]) -> CriterionCheck:
    objectives = [_objective(name) for name in criterion["objectives"]]
    rows = [
        row
        for row in table1
        if row.latent_dim <= criterion["max_latent_dim"] and row.batch_size == criterion["batch_size"]
    ]
    failures = [
        f"N={row.latent_dim} {objective.paper_name} {_truncated(_seed_mean(row, objective))}"
        for row in rows
        for objective in objectives
        if _seed_mean(row, objective) <= criterion["min_r2"]
    ]
    lowest = min(
        (_seed_mean(row, objective), row.latent_dim, objective.paper_name) for row in rows for objective in objectives
    )
    evidence = (f"lowest seed mean: {_truncated(lowest[0])} ({lowest[2]}, N={lowest[1]})", *failures)
    return CriterionCheck(criterion["id"], criterion["statement"], not failures, evidence)


def check_v2(criterion: dict, table1: tuple[Table1Row, ...]) -> CriterionCheck:
    objective = _objective(criterion["objective"])
    rows = [row for row in table1 if row.batch_size == criterion["batch_size"]]
    matching = next(row for row in rows if row.latent_dim == criterion["matching_latent_dim"])
    matching_r2 = _seed_mean(matching, objective)
    degraded = [row for row in rows if row.latent_dim >= criterion["degraded_min_latent_dim"]]
    highest_degraded = max(degraded, key=lambda row: _seed_mean(row, objective))
    highest_degraded_r2 = _seed_mean(highest_degraded, objective)
    is_passing = matching_r2 >= criterion["matching_min_r2"] and highest_degraded_r2 < criterion["degraded_max_r2"]
    evidence = (
        f"N={criterion['matching_latent_dim']}: {_truncated(matching_r2)}",
        f"highest for N >= {criterion['degraded_min_latent_dim']}: {_truncated(highest_degraded_r2)} "
        f"(N={highest_degraded.latent_dim})",
    )
    return CriterionCheck(criterion["id"], criterion["statement"], is_passing, evidence)


def check_v3(criterion: dict, table1: tuple[Table1Row, ...]) -> CriterionCheck:
    rows = [row for row in table1 if row.latent_dim == criterion["latent_dim"]]
    failing_row = next(row for row in rows if row.batch_size == criterion["failing_batch_size"])
    rescue_row = next(row for row in rows if row.batch_size == criterion["rescue_batch_size"])
    threshold = criterion["threshold_r2"]
    failing = {name: _seed_mean(failing_row, _objective(name)) for name in criterion["failing_objectives"]}
    rescued = _seed_mean(rescue_row, _objective(criterion["rescue_objective"]))
    is_passing = all(value < threshold for value in failing.values()) and rescued > threshold
    evidence = (
        *(f"batch {failing_row.batch_size} {name}: {_truncated(value)}" for name, value in failing.items()),
        f"batch {rescue_row.batch_size} {criterion['rescue_objective']}: {_truncated(rescued)}",
    )
    return CriterionCheck(criterion["id"], criterion["statement"], is_passing, evidence)


def decide(checks: tuple[CriterionCheck, ...]) -> Verdict:
    """Verified if every criterion holds. A failing criterion is reported as falsified only after a person has
    judged the failure clear (criteria.json, verdict_rule); the automatic decision is then inconclusive."""
    if all(check.is_passing for check in checks):
        return Verdict.VERIFIED
    return Verdict.INCONCLUSIVE


def evaluate_criteria(
    criteria: dict, table1: tuple[Table1Row, ...], contracts: ContractAudit
) -> tuple[Verdict, tuple[CriterionCheck, ...]]:
    """Run V0-V3 in the order of `criteria.json`."""
    by_id = {criterion["id"]: criterion for criterion in criteria["criteria"]}
    checks = (
        check_v0(by_id["V0"], contracts),
        check_v1(by_id["V1"], table1),
        check_v2(by_id["V2"], table1),
        check_v3(by_id["V3"], table1),
    )
    return decide(checks), checks
