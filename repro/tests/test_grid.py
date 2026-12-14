from collections import Counter

from repro.grid import (
    TABLE1_LATENT_DIMS,
    TABLE1_SEEDS,
    CellGroup,
    Objective,
    build_grid,
)

EXPECTED_CELL_COUNT = 224
EXPECTED_TRAINING_COUNT = 374


def test_grid_has_planned_size_and_unique_names() -> None:
    grid = build_grid()
    assert len(grid) == EXPECTED_CELL_COUNT
    assert sum(cell.candidate_count for cell in grid) == EXPECTED_TRAINING_COUNT
    assert len({cell.name for cell in grid}) == len(grid)


def test_table1_covers_every_row_and_column() -> None:
    table1_cells = [cell for cell in build_grid() if cell.group is CellGroup.TABLE1]
    seeds_by_row_and_column = Counter((cell.latent_dim, cell.objective) for cell in table1_cells)
    for latent_dim in TABLE1_LATENT_DIMS:
        for objective in Objective:
            assert seeds_by_row_and_column[latent_dim, objective] == len(TABLE1_SEEDS)
    assert all(cell.batch_size == 256 for cell in table1_cells)


def test_selection_and_evaluation_size_follow_the_paper() -> None:
    grid = build_grid()
    assert {cell.candidate_count for cell in grid if cell.latent_dim <= 32} == {3}
    assert {cell.candidate_count for cell in grid if cell.latent_dim > 32} == {1}
    assert {cell.paper_eval_points for cell in grid if cell.latent_dim == 1024} == {10_000}
    assert {cell.paper_eval_points for cell in grid if cell.latent_dim == 4096} == {32_768}


def test_rescue_slices_and_memory_limit() -> None:
    grid = build_grid()
    rescue = [cell for cell in grid if cell.group is CellGroup.BATCH_RESCUE]
    assert [(cell.latent_dim, cell.batch_size, cell.seed) for cell in rescue] == [(4096, 1024, s) for s in (0, 1, 2)]
    slices = {(cell.batch_size, cell.sigreg_slices) for cell in grid if cell.group is CellGroup.SLICES}
    assert slices == {(256, 1024), (1024, 1024)}
    infonce_batches = {cell.batch_size for cell in grid if cell.objective is Objective.INFONCE}
    assert infonce_batches == {256, 512}
