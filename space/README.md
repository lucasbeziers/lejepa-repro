---
title: LeJEPA Table 1 reproduction
emoji: 📈
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Reproducing Table 1 of the LeJEPA world model paper
tags:
  - reproduction
  - jepa
  - world-models
  - neurips-2026
---

# LeJEPA Table 1, reproduced

Reproduction of Table 1 of **[When Does LeJEPA Learn a World Model?](https://arxiv.org/abs/2605.26379)**
(Klindt, LeCun, Balestriero) for the Hugging Face *Reproduce with ML Intern* hackathon, NeurIPS 2026.
The page (`index.html`) shows the verdict, Table 1 next to the paper, the recovery, batch-budget and objective
curves, and the three contracts.

[![The race: SIGReg and VICReg unscramble the hidden world, InfoNCE keeps a bend](docs/images/explainer-race.png)](https://huggingface.co/spaces/LucasBeziers/lejepa-world-explainer)

*One real 2-dimensional run per objective, replayed in the [interactive explainer](https://huggingface.co/spaces/LucasBeziers/lejepa-world-explainer): SIGReg (LeJEPA) and VICReg recover 99.999 % of the hidden world, InfoNCE stops at 94.9 %.*

## Claim and verdict

> Under the source Gaussian latent/nonlinear mixing experiment, batch-statistic regularizers sustain near-linear
> recovery to high dimension, while fixed-width InfoNCE degrades and the largest SIGReg condition is sensitive to
> batch budget.

Task: *reproduce complete high-dimensional recovery/objective/batch-budget curves with independently authenticated
pair, selection and probe contracts.*

**Verdict: verified.** The four criteria below were fixed before any run (`repro/config/criteria.json`) and all hold
(`results/verdict.json`).

| Criterion | Obtained |
|---|---|
| V0 · pair, selection and probe contracts hold | pairs as documented; 75/75 selections consistent; 374/374 encoders within 1e-6 of the authors' R² (largest difference 5.9e-8) |
| V1 · SIGReg and VICReg R²(h → z) > 0.999 for every N ≤ 2048 | lowest seed mean 0.999043 (SIGReg, N = 2048) |
| V2 · InfoNCE ≥ 0.99 at N = 16, < 0.90 for every N ≥ 64 | 0.999880 at N = 16; at most 0.727133 for N ≥ 64 |
| V3 · N = 4096: batch 256 below 0.999 for SIGReg and VICReg, batch 1024 restores SIGReg | 0.662779 and 0.648273 at batch 256; 0.999449 at batch 1024 |

![Recovery against latent dimension: our runs (filled) on top of the paper's Table 1 (hollow)](docs/images/recovery.png)

*1 − R²(h → z), lower is better. Filled markers are our 374 trainings, hollow markers the paper's Table 1: they overlap everywhere.*

New result: the authors write that they "have not determined the exact transition batch size". At N = 4096 SIGReg
reaches 0.998692 at batch 512 and 0.999449 at batch 1024 (3 seeds each), so the transition lies between 512 and
1024 (`results/batch_curves.csv`).

![Batch budget at N = 2048 and N = 4096](docs/images/batch-budget.png)

*At N = 4096, SIGReg and VICReg fail at batch 256 and cross the R² = 0.999 line between batch 512 and 1024.*

Caveat: like the paper, R² is scored on the points the affine probe was fitted on. On a fresh held-out set of the
same size, SIGReg at N = 2048 gives 0.998750, below 0.999 (`results/contracts.json`, page section "contracts").

## Paper and obtained numbers (Table 1, R²(h → z), mean over 5 seeds)

Obtained values are truncated to 6 decimals like the paper; the paper's value is in parentheses. Standard
deviations and the mixing column are in `results/table1.csv` and on the page.

| N | batch | SIGReg | VICReg | InfoNCE |
|---|---|---|---|---|
| 2 | 256 | 0.999998 (0.999998) | 0.999996 (0.999996) | 0.950961 (0.950961) |
| 4 | 256 | 0.999996 (0.999996) | 0.999987 (0.999987) | 0.910871 (0.910871) |
| 8 | 256 | 0.999993 (0.999993) | 0.999988 (0.999988) | 0.886818 (0.886818) |
| 16 | 256 | 0.999988 (0.999988) | 0.999987 (0.999987) | 0.999880 (0.999880) |
| 32 | 256 | 0.999981 (0.999981) | 0.999981 (0.999981) | 0.907823 (0.907809) |
| 64 | 256 | 0.999966 (0.999966) | 0.999968 (0.999968) | 0.649131 (0.648496) |
| 128 | 256 | 0.999938 (0.999938) | 0.999941 (0.999942) | 0.567024 (0.566955) |
| 256 | 256 | 0.999883 (0.999884) | 0.999889 (0.999889) | 0.696664 (0.696587) |
| 512 | 256 | 0.999775 (0.999775) | 0.999785 (0.999785) | 0.704352 (0.704393) |
| 1024 | 256 | 0.999561 (0.999561) | 0.999581 (0.999582) | 0.720110 (0.720241) |
| 2048 | 256 | 0.999043 (0.999043) | 0.999094 (0.999094) | 0.727133 (0.727140) |
| 4096 | 256 | 0.662779 (0.663) | 0.648273 (0.652) | 0.727091 (0.727111) |
| 4096 | 1024 | 0.999449 (0.999449, 3 seeds) | — | — |

Every entry lies within 2.3 of the paper's standard deviations (VICReg at N = 4096 against Table 9's 0.652 ± 0.002).
The authors' own table script, run on our result files, gives the same table: `results/author_tables.tex` (it also
renders Tables 6-8).

## Scale

Full scale, nothing reduced: 224 cells, 374 trainings of 20 000 steps (Table 1: 12 N × 3 objectives × 5 seeds, with
K = 3 candidates per seed for N ≤ 32; batch rescue 3 seeds; batch curves at N = 2048 and 4096 for batch 512, 1024,
2048, 3 seeds, InfoNCE at batch 512 only since batch 1024 does not fit in 40 GB; two "1024 slices" runs of Table 9).
No run failed.

## Rerun

```bash
./reproduce.sh analyze   # recompute results/ from our archived runs (CPU, minutes); byte-identical to the files here
./reproduce.sh train     # retrain the whole grid on a local GPU (about 13 A100 hours), then analyze it
```

Environment: Python 3.11, `env/requirements.txt` (torch 2.8.0, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1,
PyYAML 6.0.4), the authors' code [klindtlab/lejepa-identifiability](https://github.com/klindtlab/lejepa-identifiability)
at the commit pinned in `env/upstream.json`, cloned and imported unmodified. Our runs used Modal
(`repro/modal_app.py`, launched by `repro/launch_via_hf_job.py`). `env/requirements.lock` freezes every package of the
local environment (CPU torch) used for the analysis; `results/results.json` lists the paper's value next to ours.

## Where we differ from the paper or its code

- **Evaluation set for N > 1250**: the paper uses 8N points (App. H.10), the code 10 000. Saved encoders are
  re-evaluated on 8N points with the authors' metric function; both values are kept.
- **Training pairs**: the paper describes pairs correlated ρ = 0.95 (App. H.3); the code trains on two views of the
  same z, correlated ρ² ≈ 0.9025. We keep the code; the pair contract measures it.
- **N = 2048 and 4096** were never published as configurations; we run the published one with `--N`.
- **Batch size and SIGReg slices** have no option in the pinned code; our wrapper sets them without editing it.
- **Seeds of the 3-seed runs** are not given by the paper; we use 0, 1, 2.
- **Hardware**: we asked Modal for A100-40GB; 215 of the 374 trainings ran on A100 80GB PCIe cards, 159 on
  A100-SXM4-40GB. Runs are bit-identical on the same GPU type, not across types.

## Files

- `index.html`: the page. `results/`: every number it shows. `logs/`: smoke tests and main run reports (no run
  failed; failed runs would be under `logs/failed/`).
- `repro/`: our code (cell runner, contracts, analysis, tests). `env/`: exact versions. `docs/PLAN.md`: the plan and
  every decision, written before the runs (in French).
- Runs dataset (encoders of every candidate, upstream result files, one log per cell):
  [LucasBeziers/lejepa-table1-repro-runs](https://huggingface.co/datasets/LucasBeziers/lejepa-table1-repro-runs).
- Explainer: [Can a model unscramble a hidden world?](https://huggingface.co/spaces/LucasBeziers/lejepa-world-explainer)
  (`explainer/` in the code repository).
- Agent trace: [LucasBeziers/lejepa-table1-repro-agent-trace](https://huggingface.co/datasets/LucasBeziers/lejepa-table1-repro-agent-trace) (cleaned export of the Claude Code session).
