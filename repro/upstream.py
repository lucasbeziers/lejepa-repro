"""Access to the authors' code at the pinned commit, without modifying it."""

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_PIN_FILE = REPO_ROOT / "env" / "upstream.json"
DEFAULT_CHECKOUT_DIR = REPO_ROOT / ".cache" / "upstream"


def read_upstream_pin() -> tuple[str, str]:
    """Return the upstream repository URL and the pinned commit."""
    pin = json.loads(UPSTREAM_PIN_FILE.read_text())
    return pin["repository"], pin["commit"]


def ensure_upstream_checkout(checkout_dir: Path = DEFAULT_CHECKOUT_DIR) -> Path:
    """Clone the upstream repository at the pinned commit if needed and return its `experiments` directory.

    Raises:
        RuntimeError: if an existing checkout is not at the pinned commit or has local changes.
    """
    repository_url, pinned_commit = read_upstream_pin()
    if not (checkout_dir / ".git").exists():
        checkout_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", repository_url, str(checkout_dir)], check=True)
        subprocess.run(["git", "-C", str(checkout_dir), "checkout", "--quiet", pinned_commit], check=True)
    head_commit = _git_output(checkout_dir, "rev-parse", "HEAD")
    if head_commit != pinned_commit:
        raise RuntimeError(f"Upstream checkout is at {head_commit}, expected {pinned_commit}.")
    if _git_output(checkout_dir, "status", "--porcelain"):
        raise RuntimeError(f"Upstream checkout {checkout_dir} has local changes: the authors' code must stay intact.")
    return checkout_dir / "experiments"


def add_upstream_to_import_path(experiments_dir: Path) -> None:
    """Make `lejepa_id` and `run` (the authors' modules) importable."""
    experiments_path = str(experiments_dir)
    if experiments_path not in sys.path:
        sys.path.insert(0, experiments_path)


def _git_output(checkout_dir: Path, *git_args: str) -> str:
    completed = subprocess.run(["git", "-C", str(checkout_dir), *git_args], capture_output=True, text=True, check=True)
    return completed.stdout.strip()
