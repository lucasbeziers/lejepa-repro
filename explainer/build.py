"""Build the static Explainer Space from `explainer/world.json` and the reproduction's `results/`.

python -m explainer.build --output-dir .cache/explainer [--upload]
"""

import argparse
import json
import shutil
from pathlib import Path

EXPLAINER_DIR = Path(__file__).resolve().parent
REPO_DIR = EXPLAINER_DIR.parent
SPACE_DIR = REPO_DIR / "space"
EXPLAINER_REPOSITORY = "LucasBeziers/lejepa-world-explainer"
DATA_PLACEHOLDER = "/*DATA*/"
MODE_NAMES = {"lejepa": "SIGReg", "whiten": "VICReg", "infonce": "InfoNCE"}
BATCH_SIZE = 256
SCALE_LATENT_DIMS = (2, 16, 64, 256, 1024, 2048, 4096)


def scale_rows(results_dir: Path) -> list[dict]:
    """Seed-mean R2(h -> z) per objective at batch 256, for a few latent dimensions of Table 1."""
    rows = []
    for row in json.loads((results_dir / "table1.json").read_text()):
        if row["batch_size"] != BATCH_SIZE or row["latent_dim"] not in SCALE_LATENT_DIMS:
            continue
        entry = {"latent_dim": row["latent_dim"]}
        entry |= {MODE_NAMES[objective]: comparison["obtained"]["mean"] for objective, comparison in row["r2_h_to_z"]}
        rows.append(entry)
    return rows


def build(results_dir: Path, output_dir: Path) -> None:
    data = json.loads((EXPLAINER_DIR / "world.json").read_text()) | {"scale": scale_rows(results_dir)}
    embedded = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    page = (EXPLAINER_DIR / "template.html").read_text().replace(DATA_PLACEHOLDER, embedded)
    (output_dir / "index.html").write_text(page)
    shutil.copy(SPACE_DIR / "bloc.css", output_dir / "bloc.css")
    shutil.copytree(SPACE_DIR / "fonts", output_dir / "fonts")
    shutil.copy(EXPLAINER_DIR / "README.md", output_dir / "README.md")
    shutil.copy(EXPLAINER_DIR / "world.py", output_dir / "world.py")


def upload(output_dir: Path) -> None:
    """Upload to the Explainer Space. A new Space is created private: only the owner makes it public."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(EXPLAINER_REPOSITORY, repo_type="space", space_sdk="static", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=output_dir,
        repo_id=EXPLAINER_REPOSITORY,
        repo_type="space",
        commit_message="Build the Explainer from the repository",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=REPO_DIR / "results")
    parser.add_argument("--output-dir", type=Path, default=REPO_DIR / ".cache" / "explainer")
    parser.add_argument("--upload", action="store_true", help=f"upload to {EXPLAINER_REPOSITORY} (created private)")
    arguments = parser.parse_args()
    build(arguments.results_dir, arguments.output_dir)
    print(f"Explainer built in {arguments.output_dir}")
    if arguments.upload:
        upload(arguments.output_dir)
        print(f"Uploaded to https://huggingface.co/spaces/{EXPLAINER_REPOSITORY}")


if __name__ == "__main__":
    main()
