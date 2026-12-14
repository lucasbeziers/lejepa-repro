import json
from pathlib import Path

import pytest

from repro.grid import CellGroup, Objective, RunCell
from repro.run_cell import run_cell

SMOKE_STEPS = 4


@pytest.mark.slow
@pytest.mark.parametrize("objective", list(Objective))
def test_run_cell_saves_every_candidate_and_audits(tmp_path: Path, objective: Objective) -> None:
    cell = RunCell(CellGroup.TABLE1, latent_dim=4, objective=objective, seed=0)
    summary = run_cell(cell, tmp_path, device="cpu", steps_override=SMOKE_STEPS)
    cell_dir = tmp_path / cell.name
    assert len(summary.candidates) == 3
    for index in range(3):
        assert (cell_dir / f"candidate_{index}" / "encoder.pt").exists()
        upstream_result = json.loads((cell_dir / f"candidate_{index}" / "result.json").read_text())
        assert upstream_result["batch_size"] == 256
        assert upstream_result["seed"] == 1000 * index
    assert summary.selection.is_consistent
    assert all(record.probe.is_agreeing_with_upstream for record in summary.candidates)
    assert json.loads((cell_dir / "cell_summary.json").read_text())["selected_candidate_index"] in (0, 1, 2)


@pytest.mark.slow
def test_batch_size_and_slices_reach_the_upstream_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from lejepa_id import engine

    built_slice_counts: list[int] = []
    upstream_sigreg = engine.SIGReg

    class RecordingSIGReg(upstream_sigreg):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            built_slice_counts.append(self.n_slices)

    monkeypatch.setattr(engine, "SIGReg", RecordingSIGReg)
    cell = RunCell(CellGroup.SLICES, latent_dim=64, objective=Objective.SIGREG, seed=0, batch_size=32, sigreg_slices=8)
    run_cell(cell, tmp_path, device="cpu", steps_override=SMOKE_STEPS)
    upstream_result = json.loads((tmp_path / cell.name / "candidate_0" / "result.json").read_text())
    assert upstream_result["batch_size"] == 32
    assert built_slice_counts == [8]
    assert engine.SIGReg is RecordingSIGReg  # our patch is removed after the run
