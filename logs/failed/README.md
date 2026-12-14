# Failed and cancelled runs

| Run id | What happened | Outputs |
|---|---|---|
| `smoke-modal/20261206T103436Z_578bf1d` | First Modal smoke test (500 steps, one cell per key), cancelled by us after 43 of 52 cells: the independent probe ran in float64 on the CPU (numpy and scikit-learn), which took many minutes per cell at N = 4096 with 32 768 evaluation points. Fixed in commit `ea17e7a` (probe on the training device with torch; scikit-learn only up to N = 1024); the second smoke test, `smoke-modal/20261206T110735Z_d4bd5bd`, passed 52/52. | The 43 finished cells, copied from the Modal volume, in the runs dataset under `runs/smoke-modal/20261206T103436Z_578bf1d/`. The HF Job launcher log was lost with the cancellation. |

No cell of the main runs (`logs/main/`) failed. `repro/modal_app.py` writes the log of any failing cell to
`<run>/logs/failed/` in the runs dataset.
