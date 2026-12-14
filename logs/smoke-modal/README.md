# Modal smoke test (step 2)

Run `smoke-modal/20261206T110735Z_d4bd5bd` on Modal, A100-40GB, repository commit `d4bd5bd`.
Full outputs (cell summaries, encoders, per-cell logs, launcher log) are in the private runs dataset
under `runs/smoke-modal/20261206T110735Z_d4bd5bd/`; `run_report.json` here is the copy of its report.

- Scope: one cell per (group, latent_dim, objective, batch size, slices) key, 500 steps instead of 20000.
- Result: 52 cells, 0 failed, 693 GPU seconds. The independent float64 probe agrees with the upstream
  R² to 1e-6 in every cell, including N = 4096.
- At N = 4096 the upstream 10 000-point R² is inflated compared to the paper's 8N evaluation
  (InfoNCE 0.78 against 0.68; SIGReg same-set 0.639 against 0.528 held-out), which supports
  evaluating N > 1250 on 8N points.
- InfoNCE at N = 2048 has an exactly zero loss from the first steps, so batch 256 and 512 give the same
  encoder: the gradient vanishes, as described in the paper. The batch size used (512) is confirmed in
  `result.json`.
- Peak GPU memory at N = 4096 batch 256: 2.26 GB.

A first attempt (cancelled) was too slow because the probe ran in float64 on the CPU with scikit-learn
at N = 4096; the probe now runs with torch on the training device.
