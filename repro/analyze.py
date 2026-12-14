"""Turn finished runs into the result files: tables, curves, contracts and the verdict.

Usage:
    python -m repro.analyze --run-id table1/<stamp> --run-id batch/<stamp> --output-dir results
    python -m repro.analyze --runs-dir path/to/local/runs --output-dir results

`--run-id` downloads the JSON outputs of that run from the runs dataset (encoders are not needed).
"""

import argparse
import csv
import json
import tempfile
from dataclasses import asdict
from enum import Enum
from pathlib import Path

from repro.analysis.author_tables import render_author_tables, write_author_inputs
from repro.analysis.collect import find_cell_summaries, read_cell_result
from repro.analysis.contract_audit import ContractAudit, audit_pairs, audit_selection_and_probe
from repro.analysis.curves import build_objective_curves
from repro.analysis.resources import RUN_REPORT_FILE, gather_resources
from repro.analysis.results_file import write_results_file
from repro.analysis.tables import BatchCurvePoint, Table1Row, build_batch_curves, build_table1, build_table9
from repro.analysis.verdict import evaluate_criteria
from repro.launch_via_hf_job import RUNS_DATASET
from repro.upstream import add_upstream_to_import_path, ensure_upstream_checkout

CONFIG_DIR = Path(__file__).resolve().parent / "config"
DEFAULT_DOWNLOAD_DIR = Path(".cache/runs")


def download_runs(run_ids: list[str], download_dir: Path) -> list[Path]:
    """Download the JSON files of the given runs from the runs dataset; return one directory per run."""
    from huggingface_hub import snapshot_download

    if not run_ids:
        return []
    patterns = [f"runs/{run_id}/cells/**/*.json" for run_id in run_ids]
    patterns += [f"runs/{run_id}/{RUN_REPORT_FILE}" for run_id in run_ids]
    snapshot_download(RUNS_DATASET, repo_type="dataset", allow_patterns=patterns, local_dir=download_dir)
    return [download_dir / "runs" / run_id for run_id in run_ids]


def write_json(path: Path, content: object) -> None:
    path.write_text(json.dumps(content, indent=2, default=_json_value) + "\n")


def write_table1_csv(path: Path, rows: tuple[Table1Row, ...]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["latent_dim", "batch_size", "column", "obtained_mean", "obtained_std", "runs", "paper_mean", "paper_std"]
        )
        for row in rows:
            columns = [("mixing_r2_x_to_z", row.mixing_r2_x_to_z)]
            columns += [(f"r2_h_to_z_{objective.paper_name}", comparison) for objective, comparison in row.r2_h_to_z]
            for column, comparison in columns:
                writer.writerow(
                    [
                        row.latent_dim,
                        row.batch_size,
                        column,
                        comparison.obtained.mean,
                        comparison.obtained.std,
                        len(comparison.obtained.seeds),
                        comparison.paper.mean if comparison.paper else None,
                        comparison.paper.std if comparison.paper else None,
                    ]
                )


def write_batch_curves_csv(path: Path, points: tuple[BatchCurvePoint, ...]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["latent_dim", "objective", "batch_size", "r2_h_to_z_mean", "r2_h_to_z_std", "runs"])
        for point in points:
            writer.writerow(
                [
                    point.latent_dim,
                    point.objective.paper_name,
                    point.batch_size,
                    point.r2_h_to_z.mean,
                    point.r2_h_to_z.std,
                    len(point.r2_h_to_z.seeds),
                ]
            )


def analyze(runs_dirs: list[Path], output_dir: Path) -> str:
    """Write every result file to `output_dir` and return the verdict."""
    experiments_dir = ensure_upstream_checkout()
    add_upstream_to_import_path(experiments_dir)
    paper_numbers = json.loads((CONFIG_DIR / "paper_numbers.json").read_text())
    criteria = json.loads((CONFIG_DIR / "criteria.json").read_text())

    summary_paths = find_cell_summaries(runs_dirs)
    results = [read_cell_result(path) for path in summary_paths]
    table1 = build_table1(results, paper_numbers)
    table9 = build_table9(results, paper_numbers)
    batch_curves = build_batch_curves(results)
    objective_curves = build_objective_curves(results)
    selection, probe = audit_selection_and_probe(summary_paths)
    contracts = ContractAudit(pair=audit_pairs(), selection=selection, probe=probe)
    verdict, checks = evaluate_criteria(criteria, table1, contracts)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_table1_csv(output_dir / "table1.csv", table1)
    write_batch_curves_csv(output_dir / "batch_curves.csv", batch_curves)
    write_json(output_dir / "table1.json", table1)
    write_json(output_dir / "table9.json", table9)
    write_json(output_dir / "batch_curves.json", batch_curves)
    write_json(output_dir / "objective_curves.json", objective_curves)
    write_json(output_dir / "contracts.json", contracts.to_json())
    write_json(output_dir / "resources.json", gather_resources(runs_dirs, summary_paths))
    write_json(
        output_dir / "verdict.json",
        {
            "verdict": verdict.value,
            "verdict_rule": criteria["verdict_rule"],
            "checks": [asdict(check) | {"is_passing": check.is_passing} for check in checks],
            "cells": len(results),
            "runs": [str(runs_dir) for runs_dir in runs_dirs],
        },
    )
    write_results_file(output_dir)
    with tempfile.TemporaryDirectory() as inputs_dir:
        write_author_inputs(summary_paths, Path(inputs_dir))
        (output_dir / "author_tables.tex").write_text(render_author_tables(experiments_dir, Path(inputs_dir)))
    return verdict.value


def _json_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return value.as_posix()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", action="append", default=[], help="run in the runs dataset, e.g. table1/<stamp>")
    parser.add_argument("--runs-dir", action="append", default=[], type=Path, help="local run directory")
    parser.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    arguments = parser.parse_args()
    runs_dirs = list(arguments.runs_dir) + download_runs(arguments.run_id, arguments.download_dir)
    verdict = analyze(runs_dirs, arguments.output_dir)
    print(f"verdict: {verdict} (details in {arguments.output_dir / 'verdict.json'})")


if __name__ == "__main__":
    main()
