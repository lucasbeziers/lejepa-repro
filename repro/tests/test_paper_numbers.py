import json
from pathlib import Path

from repro.grid import TABLE1_LATENT_DIMS

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def test_table1_has_twelve_rows_and_four_columns() -> None:
    paper_numbers = json.loads((CONFIG_DIR / "paper_numbers.json").read_text())
    rows = paper_numbers["table1"]
    assert tuple(row["latent_dim"] for row in rows) == TABLE1_LATENT_DIMS
    for row in rows:
        assert 0.0 < row["mixing_r2_x_to_z"]["mean"] < 1.0
        assert set(row["r2_h_to_z"]) == {"SIGReg", "VICReg", "InfoNCE"}
    assert rows[-1]["r2_h_to_z"]["SIGReg"]["mean"] == 0.663
    assert paper_numbers["table1_rescue"]["r2_h_to_z"]["mean"] == 0.999449


def test_claim_card_is_the_official_one() -> None:
    claim_card = json.loads((CONFIG_DIR / "claim_card.json").read_text())
    assert claim_card["id"] == "2605.26379"
    assert claim_card["source"] == "Table 1"
    assert claim_card["claim"].startswith("Under the source Gaussian latent/nonlinear mixing experiment")
