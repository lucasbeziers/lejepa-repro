"""Record how one Table 1 encoder (N = 2) learns to undo the mixing, with the authors' unmodified training code.

    python -m explainer.world --output explainer/world.json

With N = 2 the authors' RealNVP mixing and their matched encoder each hold four numbers (one 1 x 1 weight per
coupling layer), so the page can replay both exactly in the browser, on any picture. For each objective, this trains
candidate 0 of the Table 1 cell N = 2, seed 0, batch 256 on CPU, exactly as `repro.run_cell` does (upstream
`run.run_single`). The encoder is wrapped in a recorder that, every few training steps, stores the encoder's four
weights, the best affine map from its output back to z (fitted on fresh points, float64) and that map's R2(h -> z).
The recorder only runs gradient-free forward passes on its own points, so the training itself is unchanged.
"""

import argparse
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml
from torch import nn

from repro.grid import DEFAULT_BATCH_SIZE, Objective
from repro.upstream import add_upstream_to_import_path, ensure_upstream_checkout

LATENT_DIM = 2
SEED = 0
UPSTREAM_CONFIG = Path("configs") / "scaling.yaml"
RECORD_EVERY_STEPS = 10
# The points that fit the display map use their own generator, never the training randomness.
FIT_POINTS = 10_000
FIT_SEED = 700_000
MIXING_SCALE = 2.0  # upstream make_coupling_mixing: Ws.append(W * 2.0)
WEIGHT_DECIMALS = 7


@dataclass(frozen=True)
class Snapshot:
    """The encoder at one training step, and how well it recovers z."""

    step: int
    encoder_weights: tuple[float, ...]  # one weight per coupling layer, layer 0 first
    affine_map: tuple[float, ...]  # z ~ [h1, h2, 1] @ M, M row-major (3 x 2)
    r2_h_to_z: float


@dataclass(frozen=True)
class Film:
    """Every recorded step of one objective's training."""

    objective: str
    paper_objective_name: str
    final_r2_h_to_z: float  # the authors' own final R2(h -> z) on their 10 000-point evaluation set
    snapshots: list[Snapshot]


def mixing_weights(seed: int = SEED, layer_count: int = 4) -> tuple[float, ...]:
    """The four scalar weights of the authors' coupling mixing for N = 2, drawn as `make_coupling_mixing` draws them."""
    torch.manual_seed(seed)
    weights = []
    for _ in range(layer_count):
        orthogonal, _ = torch.linalg.qr(torch.randn(1, 1))
        weights.append(round(float(orthogonal[0, 0]) * MIXING_SCALE, WEIGHT_DECIMALS))
    return tuple(weights)


def mix_with_weights(latents: torch.Tensor, weights: tuple[float, ...]) -> torch.Tensor:
    """The authors' N = 2 coupling mixing written with scalars, as the page computes it."""
    first, second = latents[..., 0], latents[..., 1]
    for index, weight in enumerate(weights):
        if index % 2 == 0:
            second = second + torch.tanh(first * weight)
        else:
            first = first + torch.tanh(second * weight)
    return torch.stack([first, second], dim=-1)


def encode_with_weights(observations: torch.Tensor, weights: tuple[float, ...]) -> torch.Tensor:
    """The authors' N = 2 matched encoder written with scalars, as the page computes it."""
    first, second = observations[..., 0], observations[..., 1]
    for index in reversed(range(len(weights))):
        if index % 2 == 0:
            second = second - torch.tanh(first * weights[index])
        else:
            first = first - torch.tanh(second * weights[index])
    return torch.stack([first, second], dim=-1)


class TrainingRecorder(nn.Module):
    """Wraps the authors' encoder; records a snapshot every `RECORD_EVERY_STEPS` training forward passes."""

    def __init__(self, encoder: nn.Module, fit_latents: torch.Tensor, fit_observations: torch.Tensor) -> None:
        super().__init__()
        self.encoder = encoder
        self.fit_latents = fit_latents.double()
        self.fit_observations = fit_observations
        self.training_steps_seen = 0
        self.snapshots: list[Snapshot] = []

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if self.training:
            if self.training_steps_seen % RECORD_EVERY_STEPS == 0:
                self.snapshots.append(self.snapshot(self.training_steps_seen))
            self.training_steps_seen += 1
        return self.encoder(observations)

    def snapshot(self, step: int) -> Snapshot:
        """The current weights, the least-squares affine map h -> z on the fit points, and its R2."""
        with torch.no_grad():
            representations = self.encoder(self.fit_observations).double()
        design = torch.cat([representations, torch.ones(len(representations), 1, dtype=torch.float64)], 1)
        affine_map = torch.linalg.lstsq(design, self.fit_latents).solution
        residual = self.fit_latents - design @ affine_map
        centered = self.fit_latents - self.fit_latents.mean(0)
        r2 = 1 - float((residual**2).sum() / (centered**2).sum())
        weights = tuple(round(float(weight.detach().reshape(())), WEIGHT_DECIMALS) for weight in self.encoder.Ws)
        return Snapshot(
            step=step,
            encoder_weights=weights,
            affine_map=tuple(round(float(value), WEIGHT_DECIMALS) for value in affine_map.flatten()),
            r2_h_to_z=round(r2, 7),
        )


@contextmanager
def _recording_encoder(upstream_run: object, wrap: Callable[[nn.Module], TrainingRecorder]) -> Iterator[None]:
    original_build_encoder = upstream_run.build_encoder
    upstream_run.build_encoder = lambda *arguments, **keywords: wrap(original_build_encoder(*arguments, **keywords))
    try:
        yield
    finally:
        upstream_run.build_encoder = original_build_encoder


def film_training(objective: Objective, steps: int | None = None) -> Film:
    """Train candidate 0 of the Table 1 cell (N = 2, seed 0, batch 256) and record it every few steps."""
    experiments_dir = ensure_upstream_checkout()
    add_upstream_to_import_path(experiments_dir)
    import run as upstream_run  # the authors' runner, imported unchanged

    upstream_config = yaml.safe_load((experiments_dir / UPSTREAM_CONFIG).read_text())
    upstream_arguments = argparse.Namespace(
        N=LATENT_DIM, seed=SEED, mode=objective.value, run=None, lamb=None, rho=None, alpha=None
    )
    spec = upstream_run.resolve_run_spec(upstream_config, upstream_arguments)
    spec["batch_size"] = DEFAULT_BATCH_SIZE
    if steps is not None:
        spec["steps"] = steps

    fit_latents = torch.randn(FIT_POINTS, LATENT_DIM, generator=torch.Generator().manual_seed(FIT_SEED))
    # Same mixing as the training run (upstream: mix_seed = seed); built before run_single reseeds everything.
    mix = upstream_run.build_mixing(spec["mixing"], LATENT_DIM, n_layers=spec["n_layers"], seed=SEED, device="cpu")
    with torch.no_grad():
        fit_observations = mix(fit_latents)

    recorders: list[TrainingRecorder] = []

    def wrap(encoder: nn.Module) -> TrainingRecorder:
        recorder = TrainingRecorder(encoder, fit_latents, fit_observations)
        recorders.append(recorder)
        return recorder

    with _recording_encoder(upstream_run, wrap):
        result, _ = upstream_run.run_single(spec, "cpu")
    recorder = recorders[0]
    # The engine runs steps 0..steps, one optimizer update each; record the weights after the last update too.
    snapshots = [*recorder.snapshots, recorder.snapshot(recorder.training_steps_seen)]
    return Film(
        objective=objective.value,
        paper_objective_name=objective.paper_name,
        final_r2_h_to_z=round(result["r2_hz"], 6),
        snapshots=snapshots,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "world.json")
    parser.add_argument("--steps", type=int, default=None, help="shorter training, for tests only")
    arguments = parser.parse_args()
    films = []
    for objective in Objective:
        film = film_training(objective, arguments.steps)
        print(f"{film.paper_objective_name}: final R2(h -> z) {film.final_r2_h_to_z}, {len(film.snapshots)} snapshots")
        films.append(asdict(film))
    world = {"mixing_weights": mixing_weights(), "films": films}
    arguments.output.write_text(json.dumps(world, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
