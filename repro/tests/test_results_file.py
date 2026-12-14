import json
from pathlib import Path

from repro.analysis.results_file import build_results_file

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def test_every_table1_entry_has_the_paper_value_next_to_ours() -> None:
    content = build_results_file(RESULTS_DIR)
    table1 = json.loads((RESULTS_DIR / "table1.json").read_text())

    assert len(content["results"]) == sum(len(row["r2_h_to_z"]) for row in table1)
    assert content["verdict"] == "verified"
    for entry in content["results"]:
        assert entry["paper_reported_mean"] is not None
        assert 0 <= entry["measured_mean"] <= 1


def test_the_committed_results_file_is_up_to_date() -> None:
    assert json.loads((RESULTS_DIR / "results.json").read_text()) == build_results_file(RESULTS_DIR)
