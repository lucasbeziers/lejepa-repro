# CPU smoke test (step 1)

Upstream code at the pinned commit, unmodified, run on 4 CPU cores of the cloud sandbox:

    cd .cache/upstream/experiments
    python run.py --config configs/scaling.yaml --N 16 --seed 0 --mode lejepa

| Candidate | Seed | Final loss | R2(h -> z) |
|---|---|---|---|
| 1 | 0 | 0.051098 | 1.0000 |
| 2 (selected, lowest loss) | 1000 | 0.048820 | 0.9999895 |
| 3 | 2000 | 0.090974 | 0.8645 |

Paper, Table 1, N = 16, SIGReg: 0.999988 (mean over 5 seeds, std 4.9e-7). One seed matches the order of magnitude.
Candidate 3 converged to a poor solution and is dropped by the best-of-3 selection: the selection contract matters.
