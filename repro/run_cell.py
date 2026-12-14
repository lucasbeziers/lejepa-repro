"""Train one grid cell with the unmodified upstream code and save everything the analysis needs.

For each candidate encoder (K = 3 when N <= 32, else 1), this module calls the upstream `run.run_single` exactly as
the upstream `run.py --config configs/scaling.yaml` does, with two documented additions:
  * the batch size and the SIGReg slice count of the cell (the pinned code has no option for them);
  * the trained encoder is saved, and re-evaluated on a fresh evaluation set of the paper's size (8N points when
    N > 1250, App. H.10) with the upstream metric function, next to the independent probe.
Upstream keeps only the lowest-loss candidate; here every candidate is saved and the selection is audited.
"""

import argparse
import functools
import json
import platform
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml

from repro.contracts.probe import ProbeReport, audit_probe
from repro.contracts.selection import CANDIDATE_SEED_STRIDE, CandidateOutcome, SelectionReport, audit_selection
from repro.grid import CellGroup, Objective, RunCell
from repro.upstream import add_upstream_to_import_path, ensure_upstream_checkout, read_upstream_pin

PROBE_AGREEMENT_TOLERANCE = 1e-6
# Seed offsets of our own evaluation sets, far from the training seeds (seed + 1000 k) and from upstream's 77777.
PAPER_EVAL_SEED_OFFSET = 500_000
HELD_OUT_SEED_OFFSET = 600_000
UPSTREAM_CONFIG = Path("configs") / "scaling.yaml"


@dataclass(frozen=True)
class Resources:
    """Where and how long one candidate trained."""

    device_name: str
    wall_time_seconds: float
    peak_memory_gigabytes: float | None


@dataclass(frozen=True)
class CandidateRecord:
    """Key numbers of one candidate; the full upstream result is in `candidate_<k>/result.json`."""

    candidate_index: int
    training_seed: int
    final_loss: float
    upstream_metrics: dict[str, float]
    paper_protocol_metrics: dict[str, float]
    probe: ProbeReport
    resources: Resources


@dataclass(frozen=True)
class CellSummary:
    """Everything the analysis reads for one cell."""

    cell_name: str
    group: str
    latent_dim: int
    objective: str
    paper_objective_name: str
    seed: int
    batch_size: int
    sigreg_slices: int
    steps: int
    paper_eval_points: int
    selected_candidate_index: int
    candidates: tuple[CandidateRecord, ...]
    selection: SelectionReport
    upstream_commit: str
    torch_version: str
    python_version: str


def run_cell(cell: RunCell, output_dir: Path, device: str, steps_override: int | None = None) -> CellSummary:
    """Train every candidate of `cell`, save its outputs under `output_dir / cell.name`, and return the summary."""
    experiments_dir = ensure_upstream_checkout()
    add_upstream_to_import_path(experiments_dir)
    import run as upstream_run  # the authors' runner, imported unchanged

    upstream_config = yaml.safe_load((experiments_dir / UPSTREAM_CONFIG).read_text())
    upstream_arguments = argparse.Namespace(
        N=cell.latent_dim, seed=cell.seed, mode=cell.objective.value, run=None, lamb=None, rho=None, alpha=None
    )
    base_spec = upstream_run.resolve_run_spec(upstream_config, upstream_arguments)
    base_spec["batch_size"] = cell.batch_size
    if steps_override is not None:
        base_spec["steps"] = steps_override

    cell_dir = output_dir / cell.name
    candidates: list[CandidateRecord] = []
    for candidate_index in range(cell.candidate_count):
        candidate_spec = {**base_spec, "seed": cell.seed + candidate_index * CANDIDATE_SEED_STRIDE}
        candidates.append(
            _train_candidate(
                upstream_run, cell, candidate_spec, candidate_index, cell_dir / f"candidate_{candidate_index}", device
            )
        )

    outcomes = [
        CandidateOutcome(
            candidate_index=record.candidate_index,
            training_seed=record.training_seed,
            mixing_seed=record.training_seed,  # upstream run_single: mix_seed = seed
            final_loss=record.final_loss,
            r2_h_to_z=record.upstream_metrics["r2_hz"],
        )
        for record in candidates
    ]
    selected_index = _upstream_selected_index(candidates)
    summary = CellSummary(
        cell_name=cell.name,
        group=cell.group.value,
        latent_dim=cell.latent_dim,
        objective=cell.objective.value,
        paper_objective_name=cell.objective.paper_name,
        seed=cell.seed,
        batch_size=cell.batch_size,
        sigreg_slices=cell.sigreg_slices,
        steps=base_spec["steps"],
        paper_eval_points=cell.paper_eval_points,
        selected_candidate_index=selected_index,
        candidates=tuple(candidates),
        selection=audit_selection(cell.seed, cell.candidate_count, outcomes, selected_index),
        upstream_commit=read_upstream_pin()[1],
        torch_version=torch.__version__,
        python_version=platform.python_version(),
    )
    (cell_dir / "cell_summary.json").write_text(json.dumps(asdict(summary), indent=2) + "\n")
    return summary


def _upstream_selected_index(candidates: list[CandidateRecord]) -> int:
    """Replicates upstream run.py: `if result["final_loss"] < best_loss` over candidates in order."""
    best_loss = float("inf")
    best_index = 0
    for record in candidates:
        if record.final_loss < best_loss:
            best_loss = record.final_loss
            best_index = record.candidate_index
    return best_index


def _train_candidate(
    upstream_run: object, cell: RunCell, spec: dict, candidate_index: int, candidate_dir: Path, device: str
) -> CandidateRecord:
    candidate_dir.mkdir(parents=True, exist_ok=True)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()
    with _sigreg_slices(cell.sigreg_slices):
        result, arrays = upstream_run.run_single(spec, device)
    wall_time_seconds = time.time() - start_time
    resources = Resources(
        device_name=torch.cuda.get_device_name(0) if device.startswith("cuda") else platform.processor() or "cpu",
        wall_time_seconds=round(wall_time_seconds, 1),
        peak_memory_gigabytes=round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.startswith("cuda") else None,
    )
    encoder_state = arrays["model_state_dict"]
    torch.save(encoder_state, candidate_dir / "encoder.pt")
    (candidate_dir / "result.json").write_text(json.dumps(upstream_run._jsonify(result), indent=2) + "\n")

    paper_metrics, probe = _evaluate_with_paper_protocol(upstream_run, cell, spec, encoder_state, device)
    metric_keys = ("r2_zx", "r2_xz", "r2_zh", "r2_hz", "orth_err", "orth_err_normalized", "procrustes_mse")
    return CandidateRecord(
        candidate_index=candidate_index,
        training_seed=spec["seed"],
        final_loss=result["final_loss"],
        upstream_metrics={key: result[key] for key in (*metric_keys, "final_align", "final_sigreg", "final_whiten")},
        paper_protocol_metrics={key: paper_metrics[key] for key in metric_keys},
        probe=probe,
        resources=resources,
    )


def _evaluate_with_paper_protocol(
    upstream_run: object, cell: RunCell, spec: dict, encoder_state: dict, device: str
) -> tuple[dict[str, float], ProbeReport]:
    """Evaluate the trained encoder on `cell.paper_eval_points` fresh points with the upstream metrics and the probe."""
    from lejepa_id.data import ou_augment, sample_latents
    from lejepa_id.metrics import compute_all_metrics

    latent_dim = cell.latent_dim
    mix = upstream_run.build_mixing(
        spec["mixing"], latent_dim, n_layers=spec["n_layers"], seed=spec["seed"], device=device
    )
    encoder = upstream_run.build_encoder(spec["encoder"], latent_dim, n_layers=spec["n_layers"], device=device)
    encoder.load_state_dict(encoder_state)
    encoder.eval()
    with torch.no_grad():
        torch.manual_seed(spec["seed"] + PAPER_EVAL_SEED_OFFSET)
        latents = sample_latents(cell.paper_eval_points, latent_dim, device=device)
        observations = mix(latents)
        representations = encoder(observations)
        partner_representations = encoder(mix(ou_augment(latents, spec["rho"], n_views=1).squeeze(0)))
        metrics = compute_all_metrics(
            latents, observations, representations, partner_representations, spec["rho"], latent_dim
        )
        torch.manual_seed(spec["seed"] + HELD_OUT_SEED_OFFSET)
        held_out_latents = sample_latents(cell.paper_eval_points, latent_dim, device=device)
        held_out_representations = encoder(mix(held_out_latents))
    probe = audit_probe(
        latents,
        representations,
        held_out_latents,
        held_out_representations,
        metrics["r2_hz"],
        metrics["r2_zh"],
        PROBE_AGREEMENT_TOLERANCE,
    )
    return metrics, probe


@contextmanager
def _sigreg_slices(slice_count: int) -> Iterator[None]:
    """Make the upstream engine build SIGReg with `slice_count` slices (it always uses the default otherwise)."""
    from lejepa_id import engine

    original_sigreg = engine.SIGReg
    engine.SIGReg = functools.partial(original_sigreg, n_slices=slice_count)
    try:
        yield
    finally:
        engine.SIGReg = original_sigreg


def parse_cell(arguments: argparse.Namespace) -> RunCell:
    return RunCell(
        group=CellGroup(arguments.group),
        latent_dim=arguments.latent_dim,
        objective=Objective(arguments.objective),
        seed=arguments.seed,
        batch_size=arguments.batch_size,
        sigreg_slices=arguments.sigreg_slices,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", default=CellGroup.TABLE1.value, choices=[group.value for group in CellGroup])
    parser.add_argument("--latent-dim", type=int, required=True)
    parser.add_argument("--objective", required=True, choices=[objective.value for objective in Objective])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=RunCell.batch_size)
    parser.add_argument("--sigreg-slices", type=int, default=RunCell.sigreg_slices)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=None, help="smoke tests only: override the 20 000 steps")
    arguments = parser.parse_args()
    summary = run_cell(parse_cell(arguments), arguments.output_dir, arguments.device, arguments.steps)
    selected = summary.candidates[summary.selected_candidate_index]
    print(
        f"{summary.cell_name}: selected candidate {summary.selected_candidate_index}, "
        f"R2(h->z) upstream {selected.upstream_metrics['r2_hz']:.6f}, "
        f"paper protocol {selected.paper_protocol_metrics['r2_hz']:.6f}, "
        f"probe agrees: {selected.probe.is_agreeing_with_upstream}"
    )


if __name__ == "__main__":
    main()
