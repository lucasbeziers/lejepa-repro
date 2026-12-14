# Main runs (steps 3 and 4)

Both runs used repository commit `2a362fe`, the authors' code at `de7503f` (unmodified), Modal A100-40GB,
Python 3.11.18 and PyTorch 2.8.0+cu128. Full outputs (encoders of every candidate, upstream `result.json` files,
cell summaries, one log per cell, launcher log) are in the runs dataset
`LucasBeziers/lejepa-table1-repro-runs`, folder `runs/<run id>/`.

| Run id | Groups | Cells | Trainings | Failed | Container GPU hours |
|---|---|---|---|---|---|
| `table1/20261206T111946Z_2a362fe` | table1 | 180 | 330 | 0 | 6.63 |
| `batch/20261206T112417Z_2a362fe` | batch_rescue, batch_curve, slices | 44 | 44 | 0 | 6.83 |

No run failed, so `logs/failed/` is empty for these runs. `*_run_report.json` are copies of the reports written
by `repro/modal_app.py`. `results/` is produced from these two runs by `./reproduce.sh analyze`.
