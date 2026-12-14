#!/usr/bin/env bash
# End-to-end reproduction of Table 1 of "When Does LeJEPA Learn a World Model?" (arXiv 2605.26379).
#
#   ./reproduce.sh analyze   (default) recompute every table, curve, contract and the verdict from our archived
#                            runs (JSON outputs downloaded from the runs dataset). CPU only, a few minutes.
#   ./reproduce.sh train     retrain the whole grid (374 trainings) on the local GPU, then analyze those runs.
#                            About 20 GPU hours on one A100; resumable. Add a group list to train part of it,
#                            e.g. ./reproduce.sh train table1
#
# Our own runs went through Modal (repro/modal_app.py, launched by repro/launch_via_hf_job.py), on A100-40GB.
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-analyze}"
GROUPS_TO_TRAIN="${2:-table1,batch_rescue,batch_curve,slices}"
# Our runs, archived in the runs dataset (LucasBeziers/lejepa-table1-repro-runs, folder runs/).
RUN_IDS=(
  table1/20261206T111946Z_2a362fe
  batch/20261206T112417Z_2a362fe
)

if [ ! -x .venv/bin/python ]; then
  python3.11 -m venv .venv
  .venv/bin/pip install --quiet -r env/requirements.txt -r env/requirements-dev.txt
fi

case "$MODE" in
  analyze)
    run_arguments=()
    for run_id in "${RUN_IDS[@]}"; do run_arguments+=(--run-id "$run_id"); done
    .venv/bin/python -m repro.analyze "${run_arguments[@]}" --output-dir results
    ;;
  train)
    .venv/bin/python -m repro.run_grid --groups "$GROUPS_TO_TRAIN" --output-dir outputs/local
    .venv/bin/python -m repro.analyze --runs-dir outputs/local --output-dir results/local
    ;;
  *)
    echo "usage: $0 [analyze|train [groups]]" >&2
    exit 2
    ;;
esac
