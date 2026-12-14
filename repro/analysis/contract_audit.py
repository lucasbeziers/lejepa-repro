"""Gather the pair, selection and probe contracts over every cell of a run (criterion V0)."""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from repro.contracts.pairs import OuAugmentCall, measure_pair_statistics, record_engine_pairing
from repro.contracts.probe import ProbeReport
from repro.contracts.selection import SelectionReport
from repro.grid import DEFAULT_BATCH_SIZE, UPSTREAM_EVAL_POINTS, CellGroup, Objective

# scaling.yaml: rho = 0.95. The pair measurement uses enough samples for a 5-standard-error band of ~3e-4.
PAIR_RHO = 0.95
PAIR_LATENT_DIM = 64
PAIR_SAMPLE_SIZE = 50_000
PAIR_SEED = 0
PAIR_RECORDING_LATENT_DIM = 4


@dataclass(frozen=True)
class PairContract:
    """What the upstream engine trains and evaluates on, measured with the upstream sampling code."""

    rho: float
    training_view_correlation: float
    evaluation_pair_correlation: float
    training_view_variance: float
    tolerance: float
    is_training_correlation_rho_squared: bool
    is_evaluation_correlation_rho: bool
    has_unit_variance: bool
    is_engine_training_on_two_views: bool
    is_engine_evaluating_on_one_partner: bool

    @property
    def is_passing(self) -> bool:
        return (
            self.is_training_correlation_rho_squared
            and self.is_evaluation_correlation_rho
            and self.has_unit_variance
            and self.is_engine_training_on_two_views
            and self.is_engine_evaluating_on_one_partner
        )


@dataclass(frozen=True)
class SelectionContract:
    """Best-of-K audit over every cell with N <= 32."""

    audited_cells: int
    consistent_cells: int
    cells_where_selection_missed_best_r2: int
    largest_r2_gap_to_best_candidate: float

    @property
    def is_passing(self) -> bool:
        return self.audited_cells > 0 and self.consistent_cells == self.audited_cells


@dataclass(frozen=True)
class HeldOutComparison:
    """R2(h -> z) of the Table 1 encoders (batch 256, selected candidates) scored on the points the affine map was
    fitted on, as the paper does, and on a fresh held-out set of the same size. Seed means."""

    latent_dim: int
    objective: Objective
    encoders: int
    same_set_r2_h_to_z: float
    held_out_r2_h_to_z: float


@dataclass(frozen=True)
class ProbeContract:
    """Independent float64 probe against the upstream R2, over every trained encoder."""

    audited_encoders: int
    agreeing_encoders: int
    largest_difference_to_upstream: float
    agreement_tolerance: float
    held_out: tuple[HeldOutComparison, ...]

    @property
    def is_passing(self) -> bool:
        return self.audited_encoders > 0 and self.agreeing_encoders == self.audited_encoders


@dataclass(frozen=True)
class ContractAudit:
    pair: PairContract
    selection: SelectionContract
    probe: ProbeContract

    @property
    def is_passing(self) -> bool:
        return self.pair.is_passing and self.selection.is_passing and self.probe.is_passing

    def to_json(self) -> dict:
        return {
            "pair": asdict(self.pair) | {"is_passing": self.pair.is_passing},
            "selection": asdict(self.selection) | {"is_passing": self.selection.is_passing},
            "probe": asdict(self.probe) | {"is_passing": self.probe.is_passing},
            "is_passing": self.is_passing,
        }


def audit_pairs() -> PairContract:
    """Measure the pairs with the upstream code (needs the upstream `experiments` directory on the import path)."""
    statistics = measure_pair_statistics(PAIR_RHO, PAIR_LATENT_DIM, PAIR_SAMPLE_SIZE, PAIR_SEED)
    calls = record_engine_pairing(PAIR_RECORDING_LATENT_DIM, DEFAULT_BATCH_SIZE, UPSTREAM_EVAL_POINTS, PAIR_RHO)
    return PairContract(
        rho=statistics.rho,
        training_view_correlation=statistics.training_view_correlation,
        evaluation_pair_correlation=statistics.evaluation_pair_correlation,
        training_view_variance=statistics.training_view_variance,
        tolerance=statistics.tolerance,
        is_training_correlation_rho_squared=statistics.is_training_correlation_rho_squared,
        is_evaluation_correlation_rho=statistics.is_evaluation_correlation_rho,
        has_unit_variance=statistics.has_unit_variance,
        is_engine_training_on_two_views=OuAugmentCall(DEFAULT_BATCH_SIZE, 2) in calls,
        is_engine_evaluating_on_one_partner=OuAugmentCall(UPSTREAM_EVAL_POINTS, 1) in calls,
    )


def audit_selection_and_probe(summary_paths: list[Path]) -> tuple[SelectionContract, ProbeContract]:
    """Read the selection and probe reports that `run_cell` stored for every cell and candidate."""
    selection_reports: list[SelectionReport] = []
    probe_reports: list[ProbeReport] = []
    table1_probes: dict[tuple[int, Objective], list[ProbeReport]] = defaultdict(list)
    for summary_path in summary_paths:
        summary = json.loads(summary_path.read_text())
        if summary["selection"]["expected_candidate_count"] > 1:
            selection_reports.append(SelectionReport(**summary["selection"]))
        reports = [ProbeReport(**candidate["probe"]) for candidate in summary["candidates"]]
        probe_reports += reports
        if summary["group"] == CellGroup.TABLE1.value and summary["batch_size"] == DEFAULT_BATCH_SIZE:
            selected = reports[summary["selected_candidate_index"]]
            table1_probes[(summary["latent_dim"], Objective(summary["objective"]))].append(selected)
    return _summarize_selection(selection_reports), _summarize_probe(probe_reports, table1_probes)


def _summarize_selection(reports: list[SelectionReport]) -> SelectionContract:
    gaps = [report.highest_r2_h_to_z - report.selected_r2_h_to_z for report in reports]
    return SelectionContract(
        audited_cells=len(reports),
        consistent_cells=sum(report.is_consistent for report in reports),
        cells_where_selection_missed_best_r2=sum(gap > 0 for gap in gaps),
        largest_r2_gap_to_best_candidate=max(gaps, default=0.0),
    )


def _summarize_probe(
    reports: list[ProbeReport], table1_probes: dict[tuple[int, Objective], list[ProbeReport]]
) -> ProbeContract:
    return ProbeContract(
        audited_encoders=len(reports),
        agreeing_encoders=sum(report.is_agreeing_with_upstream for report in reports),
        largest_difference_to_upstream=max((report.max_difference_to_upstream for report in reports), default=0.0),
        agreement_tolerance=max((report.agreement_tolerance for report in reports), default=0.0),
        held_out=tuple(
            HeldOutComparison(
                latent_dim=latent_dim,
                objective=objective,
                encoders=len(selected),
                same_set_r2_h_to_z=float(np.mean([report.r2_h_to_z_same_set for report in selected])),
                held_out_r2_h_to_z=float(np.mean([report.r2_h_to_z_held_out for report in selected])),
            )
            for (latent_dim, objective), selected in sorted(
                table1_probes.items(), key=lambda item: (item[0][0], item[0][1].value)
            )
        ),
    )
