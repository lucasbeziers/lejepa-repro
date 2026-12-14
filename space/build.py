"""Build the static reproduction Space from the repository and its `results/` folder.

    python space/build.py --results-dir results --output-dir .cache/space [--upload]

The output folder is what gets uploaded to the Space: `index.html` (the page, with the result files embedded),
the Bloc style sheet and fonts, the Space README, and the files a reader needs to rerun (code, env, results, logs).
"""

import argparse
import json
import shutil
from pathlib import Path

SPACE_DIR = Path(__file__).resolve().parent
REPO_DIR = SPACE_DIR.parent
SPACE_REPOSITORY = "LucasBeziers/lejepa-table1-repro"
RUNS_URL = "https://huggingface.co/datasets/LucasBeziers/lejepa-table1-repro-runs"
TRACE_URL = "https://huggingface.co/datasets/LucasBeziers/lejepa-table1-repro-agent-trace"
RESULT_FILES = (
    "verdict",
    "table1",
    "table9",
    "batch_curves",
    "objective_curves",
    "contracts",
    "resources",
)
# Copied next to the page so the Space holds the whole reproduction (README section "Files").
REPOSITORY_ENTRIES = ("reproduce.sh", "env", "repro", "docs", "logs", "LICENSE", "pyproject.toml")
DATA_PLACEHOLDER = "/*DATA*/"


def page_data(results_dir: Path) -> dict:
    """Everything the page draws, read from the result files."""
    data = {name: json.loads((results_dir / f"{name}.json").read_text()) for name in RESULT_FILES}
    data["claim_card"] = json.loads((REPO_DIR / "repro" / "config" / "claim_card.json").read_text())
    data["verdict_text"] = (SPACE_DIR / "verdict.txt").read_text().strip()
    data["runs_url"] = RUNS_URL
    data["trace_url"] = TRACE_URL
    return data


def render_page(results_dir: Path) -> str:
    template = (SPACE_DIR / "template.html").read_text()
    # "</" cannot appear inside a <script> element; JSON allows escaping the slash.
    embedded = json.dumps(page_data(results_dir), separators=(",", ":")).replace("</", "<\\/")
    return template.replace(DATA_PLACEHOLDER, embedded)


def build(results_dir: Path, output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    (output_dir / "index.html").write_text(render_page(results_dir))
    shutil.copy(SPACE_DIR / "bloc.css", output_dir / "bloc.css")
    shutil.copytree(SPACE_DIR / "fonts", output_dir / "fonts")
    shutil.copy(SPACE_DIR / "README.md", output_dir / "README.md")
    shutil.copytree(results_dir, output_dir / "results")
    for entry in REPOSITORY_ENTRIES:
        source = REPO_DIR / entry
        if source.is_dir():
            shutil.copytree(source, output_dir / entry, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(source, output_dir / entry)


def upload(output_dir: Path) -> None:
    """Upload the built folder to the Space. A new Space is created private: only the owner makes it public."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(SPACE_REPOSITORY, repo_type="space", space_sdk="static", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=output_dir,
        repo_id=SPACE_REPOSITORY,
        repo_type="space",
        commit_message="Build the Space from the repository",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=REPO_DIR / "results")
    parser.add_argument("--output-dir", type=Path, default=REPO_DIR / ".cache" / "space")
    parser.add_argument("--upload", action="store_true", help=f"upload to {SPACE_REPOSITORY} (created private)")
    arguments = parser.parse_args()
    build(arguments.results_dir, arguments.output_dir)
    print(f"Space built in {arguments.output_dir}")
    if arguments.upload:
        upload(arguments.output_dir)
        print(f"Uploaded to https://huggingface.co/spaces/{SPACE_REPOSITORY}")


if __name__ == "__main__":
    main()
