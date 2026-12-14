from repro.grid import CellGroup, build_grid
from repro.scheduling import estimated_minutes, pack_cells

TARGET_MINUTES = 25.0
PLANNED_BUDGET_DOLLARS = 60.0
A100_DOLLARS_PER_HOUR = 2.10


def test_packing_keeps_every_cell_once_and_respects_the_target() -> None:
    cells = [cell for cell in build_grid() if cell.group is CellGroup.TABLE1]
    batches = pack_cells(cells, TARGET_MINUTES)
    packed_names = [name for batch in batches for name in batch]
    assert sorted(packed_names) == sorted(cell.name for cell in cells)
    minutes_by_name = {cell.name: estimated_minutes(cell) for cell in cells}
    for batch in batches:
        assert len(batch) == 1 or sum(minutes_by_name[name] for name in batch) <= TARGET_MINUTES


def test_whole_grid_fits_the_budget() -> None:
    total_minutes = sum(estimated_minutes(cell) for cell in build_grid())
    assert total_minutes / 60 * A100_DOLLARS_PER_HOUR < PLANNED_BUDGET_DOLLARS
