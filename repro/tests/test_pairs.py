import pytest

from repro.contracts.pairs import OuAugmentCall, measure_pair_statistics, record_engine_pairing

RHO = 0.95


def test_engine_trains_on_two_views_and_evaluates_on_one_partner(upstream_experiments_dir: object) -> None:
    calls = record_engine_pairing(latent_dim=4, batch_size=32, eval_points=100, rho=RHO)
    assert OuAugmentCall(input_rows=32, view_count=2) in calls
    assert OuAugmentCall(input_rows=100, view_count=1) in calls


def test_training_views_are_correlated_rho_squared_not_rho(upstream_experiments_dir: object) -> None:
    statistics = measure_pair_statistics(rho=RHO, latent_dim=64, sample_size=50_000, seed=0)
    assert statistics.training_view_correlation == pytest.approx(RHO**2, abs=statistics.tolerance)
    assert statistics.is_training_correlation_rho_squared
    assert not statistics.is_training_correlation_rho
    assert statistics.is_evaluation_correlation_rho
    assert statistics.has_unit_variance
