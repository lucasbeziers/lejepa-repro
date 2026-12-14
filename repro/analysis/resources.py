"""Resource evidence: hardware, software versions, GPU time and memory of every run."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

RUN_REPORT_FILE = "run_report.json"
# Modal list prices read on modal.com/pricing on 2026-12-06, per hour: A100-40GB $0.000608/s, a physical core
# $0.0000131/s, a GiB of memory $0.00000222/s. Our cell containers ask for 4 cores and 32 GiB (repro/modal_app.py).
# This is an estimate of the cell containers only; the exact bill is on the Modal dashboard.
SECONDS_PER_HOUR = 3600
CELL_CONTAINER_CORES = 4
CELL_CONTAINER_MEMORY_GIB = 32
CELL_CONTAINER_USD_PER_HOUR = (0.000608 + CELL_CONTAINER_CORES * 0.0000131 + CELL_CONTAINER_MEMORY_GIB * 0.00000222) * (
    SECONDS_PER_HOUR
)


@dataclass(frozen=True)
class GroupResources:
    """Totals over the cells of one group."""

    group: str
    cells: int
    trainings: int
    training_gpu_hours: float
    largest_peak_memory_gigabytes: float | None


@dataclass(frozen=True)
class RunResources:
    """Resource evidence over every analysed run."""

    trainings_per_device: tuple[tuple[str, int], ...]
    torch_versions: tuple[str, ...]
    python_versions: tuple[str, ...]
    upstream_commits: tuple[str, ...]
    groups: tuple[GroupResources, ...]
    container_gpu_hours: float | None
    estimated_container_cost_usd: float | None


def gather_resources(runs_dirs: list[Path], summary_paths: list[Path]) -> RunResources:
    """Sum training time and peak memory from the cell summaries, and container GPU time from the run reports."""
    devices: dict[str, int] = defaultdict(int)
    torch_versions: set[str] = set()
    python_versions: set[str] = set()
    upstream_commits: set[str] = set()
    cells: dict[str, int] = defaultdict(int)
    trainings: dict[str, int] = defaultdict(int)
    training_seconds: dict[str, float] = defaultdict(float)
    peak_memory: dict[str, list[float]] = defaultdict(list)
    for summary_path in summary_paths:
        summary = json.loads(summary_path.read_text())
        group = summary["group"]
        cells[group] += 1
        torch_versions.add(summary["torch_version"])
        python_versions.add(summary["python_version"])
        upstream_commits.add(summary["upstream_commit"])
        for candidate in summary["candidates"]:
            resources = candidate["resources"]
            trainings[group] += 1
            devices[resources["device_name"]] += 1
            training_seconds[group] += resources["wall_time_seconds"]
            if resources["peak_memory_gigabytes"] is not None:
                peak_memory[group].append(resources["peak_memory_gigabytes"])
    report_paths = [runs_dir / RUN_REPORT_FILE for runs_dir in runs_dirs if (runs_dir / RUN_REPORT_FILE).exists()]
    container_seconds = sum(json.loads(path.read_text())["gpu_seconds"] for path in report_paths)
    container_hours = container_seconds / SECONDS_PER_HOUR if report_paths else None
    return RunResources(
        trainings_per_device=tuple(sorted(devices.items())),
        torch_versions=tuple(sorted(torch_versions)),
        python_versions=tuple(sorted(python_versions)),
        upstream_commits=tuple(sorted(upstream_commits)),
        groups=tuple(
            GroupResources(
                group=group,
                cells=cells[group],
                trainings=trainings[group],
                training_gpu_hours=training_seconds[group] / SECONDS_PER_HOUR,
                largest_peak_memory_gigabytes=max(peak_memory[group], default=None),
            )
            for group in sorted(cells)
        ),
        container_gpu_hours=container_hours,
        estimated_container_cost_usd=(
            container_hours * CELL_CONTAINER_USD_PER_HOUR if container_hours is not None else None
        ),
    )
