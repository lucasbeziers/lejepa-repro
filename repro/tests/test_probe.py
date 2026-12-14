import pytest
import torch

from repro.contracts.probe import audit_probe, same_set_r2, sklearn_same_set_r2

AGREEMENT_TOLERANCE = 1e-6


def test_exact_affine_relation_gives_r2_of_one() -> None:
    generator = torch.Generator().manual_seed(0)
    latents = torch.randn(2000, 8, generator=generator, dtype=torch.float64)
    representations = latents @ torch.randn(8, 8, generator=generator, dtype=torch.float64) + 3.0
    assert same_set_r2(representations, latents) == pytest.approx(1.0, abs=1e-12)
    assert sklearn_same_set_r2(representations, latents) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("latent_dim", [2, 16, 64])
def test_independent_probe_matches_upstream_metric(upstream_experiments_dir: object, latent_dim: int) -> None:
    from lejepa_id.metrics import bidirectional_r2
    from lejepa_id.mixing import make_coupling_mixing
    from lejepa_id.models import make_matched_encoder

    torch.manual_seed(latent_dim)
    mix = make_coupling_mixing(latent_dim, device="cpu")
    encoder = make_matched_encoder(latent_dim, device="cpu")
    latents_fit, latents_held_out = torch.randn(10_000, latent_dim), torch.randn(10_000, latent_dim)
    with torch.no_grad():
        representations_fit = encoder(mix(latents_fit))
        representations_held_out = encoder(mix(latents_held_out))
    upstream_r2_z_to_h, upstream_r2_h_to_z = bidirectional_r2(latents_fit, representations_fit)
    report = audit_probe(
        latents_fit,
        representations_fit,
        latents_held_out,
        representations_held_out,
        upstream_r2_h_to_z,
        upstream_r2_z_to_h,
        AGREEMENT_TOLERANCE,
    )
    assert report.is_agreeing_with_upstream, report
    assert report.r2_h_to_z_held_out <= report.r2_h_to_z_same_set + 1e-3
