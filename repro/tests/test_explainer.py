import argparse
from pathlib import Path

import torch
import yaml

from explainer.world import (
    LATENT_DIM,
    RECORD_EVERY_STEPS,
    SEED,
    UPSTREAM_CONFIG,
    encode_with_weights,
    film_training,
    mix_with_weights,
    mixing_weights,
)
from repro.grid import DEFAULT_BATCH_SIZE, Objective

SHORT_STEPS = 200


def test_recording_leaves_the_training_unchanged(upstream_experiments_dir: Path) -> None:
    import run as upstream_run

    upstream_config = yaml.safe_load((upstream_experiments_dir / UPSTREAM_CONFIG).read_text())
    upstream_arguments = argparse.Namespace(
        N=LATENT_DIM, seed=SEED, mode=Objective.SIGREG.value, run=None, lamb=None, rho=None, alpha=None
    )
    spec = upstream_run.resolve_run_spec(upstream_config, upstream_arguments)
    spec["batch_size"] = DEFAULT_BATCH_SIZE
    spec["steps"] = SHORT_STEPS
    plain_result, plain_arrays = upstream_run.run_single(spec, "cpu")

    film = film_training(Objective.SIGREG, steps=SHORT_STEPS)

    assert film.final_r2_h_to_z == round(plain_result["r2_hz"], 6)
    plain_weights = [float(weight) for weight in plain_arrays["model_state_dict"].values()]
    assert list(film.snapshots[-1].encoder_weights) == [round(weight, 7) for weight in plain_weights]
    assert [snapshot.step for snapshot in film.snapshots[:-1]] == list(range(0, SHORT_STEPS + 1, RECORD_EVERY_STEPS))


def test_the_page_formulas_match_the_authors_lens_and_encoder(upstream_experiments_dir: Path) -> None:
    from lejepa_id.mixing import make_coupling_mixing
    from lejepa_id.models import make_matched_encoder

    latents = torch.randn(1000, LATENT_DIM, generator=torch.Generator().manual_seed(1))
    lens = make_coupling_mixing(LATENT_DIM, seed=SEED, device="cpu")
    encoder = make_matched_encoder(LATENT_DIM, seed=SEED + 77777, device="cpu")
    encoder_weights = tuple(float(weight.detach()) for weight in encoder.Ws)

    with torch.no_grad():
        observations = lens(latents)
        assert torch.allclose(mix_with_weights(latents, mixing_weights()), observations, atol=1e-6)
        assert torch.allclose(encode_with_weights(observations, encoder_weights), encoder(observations), atol=1e-6)
    assert torch.allclose(encode_with_weights(observations, mixing_weights()), latents, atol=1e-5)
