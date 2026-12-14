from repro.contracts.selection import CandidateOutcome, audit_selection, select_candidate


def make_outcomes(final_losses: list[float], base_seed: int = 7) -> list[CandidateOutcome]:
    return [
        CandidateOutcome(
            candidate_index=index,
            training_seed=base_seed + 1000 * index,
            mixing_seed=base_seed + 1000 * index,
            final_loss=loss,
            r2_h_to_z=0.9 + index / 100,
        )
        for index, loss in enumerate(final_losses)
    ]


def test_lowest_final_loss_wins_and_first_wins_ties() -> None:
    assert select_candidate(make_outcomes([0.3, 0.1, 0.2])) == 1
    assert select_candidate(make_outcomes([0.1, 0.1, 0.2])) == 0


def test_audit_accepts_upstream_behaviour() -> None:
    report = audit_selection(7, 3, make_outcomes([0.3, 0.1, 0.2]), recorded_selected_index=1)
    assert report.is_consistent
    assert report.selected_r2_h_to_z == 0.91


def test_audit_rejects_a_wrong_winner_or_wrong_seeds() -> None:
    assert not audit_selection(7, 3, make_outcomes([0.3, 0.1, 0.2]), recorded_selected_index=0).is_consistent
    assert not audit_selection(8, 3, make_outcomes([0.3, 0.1, 0.2]), recorded_selected_index=1).is_consistent
