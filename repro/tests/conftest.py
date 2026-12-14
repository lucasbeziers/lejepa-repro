from pathlib import Path

import pytest

from repro.upstream import add_upstream_to_import_path, ensure_upstream_checkout


@pytest.fixture(scope="session")
def upstream_experiments_dir() -> Path:
    """The authors' `experiments` directory at the pinned commit, importable."""
    experiments_dir = ensure_upstream_checkout()
    add_upstream_to_import_path(experiments_dir)
    return experiments_dir
