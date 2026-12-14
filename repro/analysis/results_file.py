"""The machine-readable summary the hackathon form asks for: the paper's value next to ours for every Table 1 entry.

It is written to `results/results.json` from `results/table1.json` and `results/verdict.json`.
"""

import json
from pathlib import Path

CLAIM_ID = "2605.26379/table-1"
ENTRYPOINT = "reproduce.sh"
HARDWARE = "NVIDIA A100 (40 GB SXM4 or 80 GB PCIe, as Modal placed each cell)"
METRIC = "R2(h -> z), seed mean over 5 seeds (3 for the batch-1024 rescue)"


def build_results_file(results_dir: Path) -> dict:
    """One entry per Table 1 cell (latent dimension, batch size, objective) with the paper's and our mean and std."""
    table1 = json.loads((results_dir / "table1.json").read_text())
    verdict = json.loads((results_dir / "verdict.json").read_text())
    entries = []
    for row in table1:
        for objective, comparison in row["r2_h_to_z"]:
            paper = comparison["paper"]
            obtained = comparison["obtained"]
            entries.append(
                {
                    "latent_dim": row["latent_dim"],
                    "batch_size": row["batch_size"],
                    "objective": objective,
                    "paper_reported_mean": paper["mean"] if paper else None,
                    "paper_reported_std": paper["std"] if paper else None,
                    "measured_mean": obtained["mean"],
                    "measured_std": obtained["std"],
                    "measured_seeds": len(obtained["values"]),
                }
            )
    return {
        "claim_id": CLAIM_ID,
        "metric": METRIC,
        "entrypoint": ENTRYPOINT,
        "hardware": HARDWARE,
        "verdict": verdict["verdict"],
        "results": entries,
    }


def write_results_file(results_dir: Path) -> None:
    """Write `results.json` next to the other result files."""
    content = build_results_file(results_dir)
    (results_dir / "results.json").write_text(json.dumps(content, indent=2) + "\n")
