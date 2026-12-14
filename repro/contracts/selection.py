"""Selection contract: for N <= 32 the upstream runner trains K = 3 encoders per seed and keeps the one with the
lowest final loss (paper App. H.10). Each candidate k uses seed + 1000 k for the encoder AND the mixing function,
so the K candidates also live in different worlds. Upstream only saves the winner; we keep every candidate."""

from collections.abc import Sequence
from dataclasses import dataclass

CANDIDATE_SEED_STRIDE = 1000  # upstream run.py: spec_k["seed"] = spec["seed"] + k * 1000


@dataclass(frozen=True)
class CandidateOutcome:
    """What one candidate encoder produced."""

    candidate_index: int
    training_seed: int
    mixing_seed: int
    final_loss: float
    r2_h_to_z: float


@dataclass(frozen=True)
class SelectionReport:
    """Audit of the best-of-K selection for one (N, objective, seed) cell."""

    expected_candidate_count: int
    candidate_count: int
    recorded_selected_index: int
    recomputed_selected_index: int
    has_expected_seeds: bool
    has_distinct_mixings: bool
    selected_r2_h_to_z: float
    lowest_r2_h_to_z: float
    highest_r2_h_to_z: float

    @property
    def is_consistent(self) -> bool:
        return (
            self.candidate_count == self.expected_candidate_count
            and self.recorded_selected_index == self.recomputed_selected_index
            and self.has_expected_seeds
            and (self.candidate_count == 1 or self.has_distinct_mixings)
        )


def select_candidate(outcomes: Sequence[CandidateOutcome]) -> int:
    """Index of the lowest final loss; the first one wins ties, as with upstream's strict `<`."""
    best_index = 0
    for position, outcome in enumerate(outcomes):
        if outcome.final_loss < outcomes[best_index].final_loss:
            best_index = position
    return outcomes[best_index].candidate_index


def audit_selection(
    base_seed: int,
    expected_candidate_count: int,
    outcomes: Sequence[CandidateOutcome],
    recorded_selected_index: int,
) -> SelectionReport:
    """Check the candidate count, the seeds, and that the recorded winner is the lowest final loss."""
    expected_seeds = [base_seed + index * CANDIDATE_SEED_STRIDE for index in range(expected_candidate_count)]
    r2_values = [outcome.r2_h_to_z for outcome in outcomes]
    selected_outcome = next(o for o in outcomes if o.candidate_index == recorded_selected_index)
    return SelectionReport(
        expected_candidate_count=expected_candidate_count,
        candidate_count=len(outcomes),
        recorded_selected_index=recorded_selected_index,
        recomputed_selected_index=select_candidate(outcomes),
        has_expected_seeds=[o.training_seed for o in outcomes] == expected_seeds,
        has_distinct_mixings=len({o.mixing_seed for o in outcomes}) == len(outcomes),
        selected_r2_h_to_z=selected_outcome.r2_h_to_z,
        lowest_r2_h_to_z=min(r2_values),
        highest_r2_h_to_z=max(r2_values),
    )
