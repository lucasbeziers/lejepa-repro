"""Pair contract: what positive pairs does the upstream code actually train and evaluate on?

Paper App. H.3 describes pairs (x, x') = (g(z), g(z')) with z' = rho z + sqrt(1 - rho^2) eta, i.e. a correlation
rho between the two latents. This module records how `engine.train_and_evaluate` calls `ou_augment`, and measures
the resulting correlations empirically with the upstream sampling functions. Requires the upstream
`experiments` directory on the import path (see `repro.upstream`).
"""

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch

STATISTICAL_TOLERANCE_IN_STANDARD_ERRORS = 5.0
# The upstream LR schedule divides by steps - steps // 2, so at least 2 steps are needed.
TRAINING_STEPS_RECORDED = 2


@dataclass(frozen=True)
class OuAugmentCall:
    """One call of `ou_augment` made by the upstream engine."""

    input_rows: int
    view_count: int


@dataclass(frozen=True)
class PairStatistics:
    """Empirical correlations of the pairs built with the upstream OU channel (mean over latent dimensions)."""

    rho: float
    latent_dim: int
    sample_size: int
    training_view_correlation: float
    latent_to_training_view_correlation: float
    evaluation_pair_correlation: float
    training_view_variance: float

    @property
    def tolerance(self) -> float:
        """Five standard errors of a correlation estimate averaged over N independent dimensions."""
        return STATISTICAL_TOLERANCE_IN_STANDARD_ERRORS / math.sqrt(self.sample_size * self.latent_dim)

    @property
    def is_training_correlation_rho_squared(self) -> bool:
        return abs(self.training_view_correlation - self.rho**2) <= self.tolerance

    @property
    def is_training_correlation_rho(self) -> bool:
        return abs(self.training_view_correlation - self.rho) <= self.tolerance

    @property
    def is_evaluation_correlation_rho(self) -> bool:
        return abs(self.evaluation_pair_correlation - self.rho) <= self.tolerance

    @property
    def has_unit_variance(self) -> bool:
        return abs(self.training_view_variance - 1.0) <= self.tolerance * math.sqrt(2.0)


def measure_pair_statistics(rho: float, latent_dim: int, sample_size: int, seed: int) -> PairStatistics:
    """Build pairs exactly as `engine.py` does and measure their correlations."""
    from lejepa_id.data import ou_augment, sample_latents

    torch.manual_seed(seed)
    latents = sample_latents(sample_size, latent_dim, device="cpu")
    training_views = ou_augment(latents, rho)  # engine.py: two views drawn from the same z
    evaluation_partner = ou_augment(latents, rho, n_views=1).squeeze(0)  # engine.py / run.py: h_prime
    return PairStatistics(
        rho=rho,
        latent_dim=latent_dim,
        sample_size=sample_size,
        training_view_correlation=_mean_dimensionwise_correlation(training_views[0], training_views[1]),
        latent_to_training_view_correlation=_mean_dimensionwise_correlation(latents, training_views[0]),
        evaluation_pair_correlation=_mean_dimensionwise_correlation(latents, evaluation_partner),
        training_view_variance=float(training_views.var(dim=1).mean()),
    )


def record_engine_pairing(latent_dim: int, batch_size: int, eval_points: int, rho: float) -> list[OuAugmentCall]:
    """Run a two-step upstream training and record every `ou_augment` call the engine makes."""
    from lejepa_id import engine
    from lejepa_id.mixing import make_coupling_mixing
    from lejepa_id.models import make_matched_encoder

    calls: list[OuAugmentCall] = []
    with _recording_ou_augment(engine, calls):
        torch.manual_seed(0)
        mix = make_coupling_mixing(latent_dim, device="cpu")
        encoder = make_matched_encoder(latent_dim, device="cpu")
        eval_latents = torch.randn(eval_points, latent_dim)
        engine.train_and_evaluate(
            encoder,
            mix,
            N=latent_dim,
            rho=rho,
            lamb=1e-6,
            steps=TRAINING_STEPS_RECORDED,
            batch_size=batch_size,
            z_eval=eval_latents,
            log_every=1,
            device="cpu",
        )
    return calls


@contextmanager
def _recording_ou_augment(engine_module: object, calls: list[OuAugmentCall]) -> Iterator[None]:
    original: Callable[..., torch.Tensor] = engine_module.ou_augment

    def recording_ou_augment(z: torch.Tensor, rho: float, n_views: int = 2, **kwargs: object) -> torch.Tensor:
        calls.append(OuAugmentCall(input_rows=z.shape[0], view_count=n_views))
        return original(z, rho, n_views=n_views, **kwargs)

    engine_module.ou_augment = recording_ou_augment
    try:
        yield
    finally:
        engine_module.ou_augment = original


def _mean_dimensionwise_correlation(first: torch.Tensor, second: torch.Tensor) -> float:
    first_centered = first - first.mean(dim=0)
    second_centered = second - second.mean(dim=0)
    covariance = (first_centered * second_centered).mean(dim=0)
    correlation = covariance / (first_centered.std(dim=0, unbiased=False) * second_centered.std(dim=0, unbiased=False))
    return float(correlation.mean())
