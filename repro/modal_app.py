"""Run grid cells on Modal A100 GPUs and archive the outputs in the private runs dataset on the Hub.

Each container runs a batch of cells sequentially with `repro.run_cell` (unmodified upstream code inside).
Outputs go to a Modal volume, then one CPU function uploads the run folder to the Hub dataset.

    modal run repro/modal_app.py --tag smoke-modal --steps 500 --max-cells-per-dim 1
    modal run repro/modal_app.py --tag table1 --groups table1

Normally launched through `repro/launch_via_hf_job.py` (the cloud sandbox cannot reach Modal's gRPC API).
"""

import contextlib
import io
import json
import os
import time
import traceback
from pathlib import Path

import modal

GPU_TYPE = "A100-40GB"  # validated choice: one GPU type for the whole table (docs/PLAN.md, D3)
RUNS_DATASET = "LucasBeziers/lejepa-table1-repro-runs"  # private until the owner approves publication
VOLUME_NAME = "lejepa-repro-outputs"
CONTAINER_REPO_DIR = Path("/root/lejepa-repro")
VOLUME_DIR = Path("/outputs")
CELL_BATCH_TIMEOUT_SECONDS = 6 * 3600
UPLOAD_TIMEOUT_SECONDS = 3 * 3600
# Target work per container, in estimated A100 minutes, to amortise the container start-up.
TARGET_MINUTES_PER_CONTAINER = 25.0

# Locally this file is <repo>/repro/modal_app.py; in the container the repository is mounted at CONTAINER_REPO_DIR.
REPO_DIR = Path(__file__).resolve().parent.parent if modal.is_local() else CONTAINER_REPO_DIR
UPSTREAM_PIN = json.loads((REPO_DIR / "env" / "upstream.json").read_text())

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install_from_requirements(str(REPO_DIR / "env" / "requirements.txt"))
    .pip_install("huggingface_hub==2.6.0")
    .run_commands(
        f"git clone --quiet {UPSTREAM_PIN['repository']} {CONTAINER_REPO_DIR}/.cache/upstream",
        f"git -C {CONTAINER_REPO_DIR}/.cache/upstream checkout --quiet {UPSTREAM_PIN['commit']}",
    )
    .add_local_dir(str(REPO_DIR / "env"), remote_path=f"{CONTAINER_REPO_DIR}/env")
    .add_local_dir(str(REPO_DIR / "repro"), remote_path=f"{CONTAINER_REPO_DIR}/repro")
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hub_secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})
app = modal.App("lejepa-table1-repro", image=image)


@app.function(
    gpu=GPU_TYPE, cpu=4.0, memory=32768, timeout=CELL_BATCH_TIMEOUT_SECONDS, volumes={str(VOLUME_DIR): volume}
)
def run_cell_batch(cell_names: list[str], tag: str, steps_override: int | None) -> list[dict]:
    """Run cells one after the other; a failing cell is logged under logs/failed/ and does not stop the batch."""
    _make_repository_importable(CONTAINER_REPO_DIR)
    from repro.grid import build_grid
    from repro.run_cell import run_cell

    cells_by_name = {cell.name: cell for cell in build_grid()}
    run_dir = VOLUME_DIR / tag
    statuses: list[dict] = []
    for cell_name in cell_names:
        captured_output = io.StringIO()
        start_time = time.time()
        status: dict = {"cell": cell_name, "gpu": GPU_TYPE}
        try:
            with contextlib.redirect_stdout(captured_output):
                summary = run_cell(cells_by_name[cell_name], run_dir / "cells", "cuda", steps_override)
            selected = summary.candidates[summary.selected_candidate_index]
            status |= {
                "ok": True,
                "r2_hz_upstream": selected.upstream_metrics["r2_hz"],
                "r2_hz_paper_protocol": selected.paper_protocol_metrics["r2_hz"],
                "probe_agrees": selected.probe.is_agreeing_with_upstream,
            }
            log_path = run_dir / "logs" / f"{cell_name}.log"
        except Exception:
            status |= {"ok": False, "error": traceback.format_exc(limit=5)}
            log_path = run_dir / "logs" / "failed" / f"{cell_name}.log"
        status["wall_time_seconds"] = round(time.time() - start_time, 1)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(captured_output.getvalue() + ("\n" + status.get("error", "")))
        volume.commit()
        print(json.dumps({key: value for key, value in status.items() if key != "error"}), flush=True)
        statuses.append(status)
    return statuses


@app.function(cpu=2.0, timeout=UPLOAD_TIMEOUT_SECONDS, volumes={str(VOLUME_DIR): volume}, secrets=[hub_secret])
def upload_run(tag: str, repo_commit: str) -> str:
    """Upload the whole run folder to the private runs dataset."""
    from huggingface_hub import HfApi

    volume.reload()
    path_in_repo = f"runs/{tag}"
    HfApi().upload_folder(
        folder_path=str(VOLUME_DIR / tag),
        path_in_repo=path_in_repo,
        repo_id=RUNS_DATASET,
        repo_type="dataset",
        commit_message=f"{tag} outputs (repo {repo_commit[:7]})",
    )
    return path_in_repo


@app.local_entrypoint()
def main(
    tag: str,
    groups: str = "table1",
    steps: int = 0,
    max_cells_per_dim: int = 0,
    latent_dims: str = "",
    repo_commit: str = "unknown",
) -> None:
    _make_repository_importable(REPO_DIR)
    from repro.grid import build_grid
    from repro.scheduling import estimated_minutes, pack_cells

    wanted_groups = set(groups.split(","))
    wanted_dims = {int(value) for value in latent_dims.split(",") if value}
    cells = [
        cell
        for cell in build_grid()
        if cell.group.value in wanted_groups and (not wanted_dims or cell.latent_dim in wanted_dims)
    ]
    if max_cells_per_dim:
        cells = _first_cells_per_dim_and_objective(cells, max_cells_per_dim)
    steps_override = steps or None
    batches = pack_cells(cells, TARGET_MINUTES_PER_CONTAINER, steps_override)
    total_minutes = sum(estimated_minutes(cell, steps_override) for cell in cells)
    print(
        f"{tag}: {len(cells)} cells in {len(batches)} containers on {GPU_TYPE}, estimated {total_minutes:.0f} GPU min"
    )
    statuses: list[dict] = []
    for batch_statuses in run_cell_batch.map(batches, kwargs={"tag": tag, "steps_override": steps_override}):
        statuses.extend(batch_statuses)
    report = {
        "tag": tag,
        "repo_commit": repo_commit,
        "gpu": GPU_TYPE,
        "cells": len(cells),
        "failed": sum(not status["ok"] for status in statuses),
        "gpu_seconds": sum(status["wall_time_seconds"] for status in statuses),
        "statuses": statuses,
    }
    print(json.dumps({key: value for key, value in report.items() if key != "statuses"}))
    Path("/tmp/modal_run_report.json").write_text(json.dumps(report, indent=2))
    _write_report_to_volume(tag, report)
    print("uploaded to", upload_run.remote(tag, repo_commit))


def _write_report_to_volume(tag: str, report: dict) -> None:
    with volume.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(json.dumps(report, indent=2).encode()), f"/{tag}/run_report.json")


def _first_cells_per_dim_and_objective(cells: list, max_cells: int) -> list:
    kept: list = []
    counts: dict[tuple, int] = {}
    for cell in cells:
        key = (cell.group, cell.latent_dim, cell.objective, cell.batch_size, cell.sigreg_slices)
        if counts.get(key, 0) < max_cells:
            counts[key] = counts.get(key, 0) + 1
            kept.append(cell)
    return kept


def _make_repository_importable(repository_dir: Path) -> None:
    import sys

    os.chdir(repository_dir)
    if str(repository_dir) not in sys.path:
        sys.path.insert(0, str(repository_dir))
