"""Probe contract: recompute the linear identifiability R2 independently of the authors' metric code.

The upstream helper (`lejepa_id.metrics.bidirectional_r2`) fits an affine map with float32 `torch.linalg.lstsq`
and scores it on the same points, with R2 = 1 - sum(SS_res) / sum(SS_tot) summed over output dimensions.
Here the same quantity is recomputed with our own float64 least squares (on the same device, so that N = 4096
with 32 768 points stays fast on a GPU), checked a second time with scikit-learn when N is small enough for the
CPU, and also measured on held-out points (fit on one set, score on fresh points), which the paper does not report.
"""

from dataclasses import dataclass

import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# scikit-learn runs on the CPU: above this N its least squares on 10 000+ points take minutes, so it is skipped.
SKLEARN_MAX_LATENT_DIM = 1024


@dataclass(frozen=True)
class ProbeReport:
    """Independent R2 values for one trained encoder, next to the upstream ones."""

    latent_dim: int
    fit_points: int
    held_out_points: int
    upstream_r2_h_to_z: float
    upstream_r2_z_to_h: float
    r2_h_to_z_same_set: float
    r2_z_to_h_same_set: float
    r2_h_to_z_sklearn: float | None
    r2_h_to_z_held_out: float
    r2_z_to_h_held_out: float
    agreement_tolerance: float

    @property
    def max_difference_to_upstream(self) -> float:
        differences = [
            abs(self.r2_h_to_z_same_set - self.upstream_r2_h_to_z),
            abs(self.r2_z_to_h_same_set - self.upstream_r2_z_to_h),
        ]
        if self.r2_h_to_z_sklearn is not None:
            differences.append(abs(self.r2_h_to_z_sklearn - self.upstream_r2_h_to_z))
        return max(differences)

    @property
    def is_agreeing_with_upstream(self) -> bool:
        return self.max_difference_to_upstream <= self.agreement_tolerance


def fit_affine_map(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Least-squares affine map in float64; returns weights with the intercept as the last row."""
    solution = torch.linalg.lstsq(_append_bias_column(inputs), targets.double())
    return solution.solution


def score_affine_map(weights: torch.Tensor, inputs: torch.Tensor, targets: torch.Tensor) -> float:
    """R2 summed over output dimensions, as in the upstream helper."""
    targets = targets.double()
    predictions = _append_bias_column(inputs) @ weights
    residual_sum_of_squares = (targets - predictions).square().sum()
    total_sum_of_squares = (targets - targets.mean(dim=0)).square().sum()
    return float(1.0 - residual_sum_of_squares / total_sum_of_squares)


def same_set_r2(inputs: torch.Tensor, targets: torch.Tensor) -> float:
    """Fit and score on the same points (the paper's protocol)."""
    return score_affine_map(fit_affine_map(inputs, targets), inputs, targets)


def sklearn_same_set_r2(inputs: torch.Tensor, targets: torch.Tensor) -> float:
    """Second implementation: variance-weighted R2 equals the summed-output definition."""
    inputs_array = inputs.double().cpu().numpy()
    targets_array = targets.double().cpu().numpy()
    predictions = LinearRegression().fit(inputs_array, targets_array).predict(inputs_array)
    return float(r2_score(targets_array, predictions, multioutput="variance_weighted"))


def audit_probe(
    latents_fit: torch.Tensor,
    representations_fit: torch.Tensor,
    latents_held_out: torch.Tensor,
    representations_held_out: torch.Tensor,
    upstream_r2_h_to_z: float,
    upstream_r2_z_to_h: float,
    agreement_tolerance: float,
) -> ProbeReport:
    """Recompute R2 in both directions on the fit set and on held-out points.

    Args:
        latents_fit: true latents z of the evaluation set the upstream metrics used, shape (points, N).
        representations_fit: encoder outputs h on the same points.
        latents_held_out: fresh latents, never used for fitting.
        representations_held_out: encoder outputs on the fresh latents.
        upstream_r2_h_to_z: value reported by the upstream code on the fit set.
        upstream_r2_z_to_h: value reported by the upstream code on the fit set.
        agreement_tolerance: largest accepted absolute difference with the upstream values.
    """
    latent_dim = latents_fit.shape[1]
    weights_h_to_z = fit_affine_map(representations_fit, latents_fit)
    weights_z_to_h = fit_affine_map(latents_fit, representations_fit)
    return ProbeReport(
        latent_dim=latent_dim,
        fit_points=latents_fit.shape[0],
        held_out_points=latents_held_out.shape[0],
        upstream_r2_h_to_z=upstream_r2_h_to_z,
        upstream_r2_z_to_h=upstream_r2_z_to_h,
        r2_h_to_z_same_set=score_affine_map(weights_h_to_z, representations_fit, latents_fit),
        r2_z_to_h_same_set=score_affine_map(weights_z_to_h, latents_fit, representations_fit),
        r2_h_to_z_sklearn=sklearn_same_set_r2(representations_fit, latents_fit)
        if latent_dim <= SKLEARN_MAX_LATENT_DIM
        else None,
        r2_h_to_z_held_out=score_affine_map(weights_h_to_z, representations_held_out, latents_held_out),
        r2_z_to_h_held_out=score_affine_map(weights_z_to_h, latents_held_out, representations_held_out),
        agreement_tolerance=agreement_tolerance,
    )


def _append_bias_column(inputs: torch.Tensor) -> torch.Tensor:
    inputs = inputs.double()
    return torch.cat([inputs, torch.ones(inputs.shape[0], 1, dtype=torch.float64, device=inputs.device)], dim=1)
