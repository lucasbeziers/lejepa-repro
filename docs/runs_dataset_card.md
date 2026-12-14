---
license: mit
pretty_name: LeJEPA Table 1 reproduction runs
tags:
  - reproduction
  - jepa
  - world-models
  - identifiability
  - neurips-2026
size_categories:
  - n<1K
---

# LeJEPA Table 1 reproduction: every run

All training runs of our reproduction of Table 1 of
[When Does LeJEPA Learn a World Model?](https://arxiv.org/abs/2605.26379) (Klindt, LeCun, Balestriero), made with
the authors' unmodified code ([klindtlab/lejepa-identifiability](https://github.com/klindtlab/lejepa-identifiability)
at commit `de7503f`). The reproduction Space, with the verdict and the paper-vs-obtained tables, is
[LucasBeziers/lejepa-table1-repro](https://huggingface.co/spaces/LucasBeziers/lejepa-table1-repro).

What is new here compared with the authors' release: every trained encoder (all K = 3 candidates per seed, not only
the selected one), the N = 2048 and 4096 runs whose code was never published, batch-budget curves at N = 2048 and
4096, and an independent float64 R² probe with a held-out set for each encoder.

## Contents

```
runs/<group tag>/<UTC stamp>_<commit>/
  cells/<group>/N=<N>_<mode>_batch=<B>_slices=<S>_seed=<seed>/
    cell_summary.json          selection audit, probe report, metrics (authors' protocol and paper's 8N protocol), resources
    candidate_<k>/encoder.pt   state dict of the trained encoder (upstream make_matched_encoder)
    candidate_<k>/result.json  the authors' own result file, training curves included (log every 500 steps)
  logs/<group>/<cell>.log      one log per cell; logs/failed/ for failing cells (none in the main runs)
  launcher/                    HF Job launcher log and the run report
  run_report.json              cells, failures, container GPU seconds
code/<commit>.tar.gz           the exact code snapshot each run executed
```

| Run | Cells | Trainings | Notes |
|---|---|---|---|
| `runs/table1/20261206T111946Z_2a362fe` | 180 | 330 | Table 1: N = 2 ... 4096, SIGReg / VICReg / InfoNCE, seeds 0-4, batch 256 |
| `runs/batch/20261206T112417Z_2a362fe` | 44 | 44 | batch 1024 rescue (3 seeds), batch curves, Table 9 "1024 slices" |
| `runs/smoke-modal/20261206T110735Z_d4bd5bd` | 52 | 82 | smoke test, 500 steps |
| `runs/smoke-modal/20261206T103436Z_578bf1d` | 43 | | first smoke test, cancelled (too slow CPU probe), kept as a failed run |
| `runs/gpu-probe/...` | | | timing probe used to plan the budget |

Mode names are the authors': `lejepa` = SIGReg, `whiten` = VICReg (‖Cov − I‖²), `infonce` = InfoNCE.

## Loading an encoder

```python
import torch
from lejepa_id.models import make_matched_encoder  # authors' code, experiments/ on the path

encoder = make_matched_encoder(4096, device="cpu")
encoder.load_state_dict(torch.load("encoder.pt", map_location="cpu"))
```

The mixing function is rebuilt from the seed with the authors' code (`run.run_single` uses the candidate's training
seed; see `repro/run_cell.py` in the Space).

## Hardware and cost

Modal, requested A100-40GB; 215 of the 374 main trainings ran on A100 80GB PCIe cards and 159 on A100-SXM4-40GB
(recorded per candidate in `cell_summary.json`). Python 3.11.18, PyTorch 2.8.0+cu128. About 13.5 container GPU hours
for the main runs.

## License

MIT, like the authors' code.
