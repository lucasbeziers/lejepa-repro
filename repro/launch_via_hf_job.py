"""Launch `repro/modal_app.py` from a small Hugging Face Job (cpu-basic), because the cloud sandbox's proxy blocks
Modal's gRPC API. The job downloads the committed code snapshot, runs `modal run`, and uploads its own log.
The GPU work happens on Modal; the cell outputs are uploaded to the runs dataset by the Modal app itself.

    python -m repro.launch_via_hf_job --tag smoke-modal --steps 500 --max-cells-per-dim 1
    python -m repro.launch_via_hf_job --tag table1 --groups table1

Requires HF_TOKEN, MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in the environment (passed to the job as secrets).
The committed state (git HEAD) is what runs: commit before launching.
"""

import argparse
import io
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, run_job

REPO_DIR = Path(__file__).resolve().parent.parent
RUNS_DATASET = "LucasBeziers/lejepa-table1-repro-runs"
MODAL_VERSION = "1.6.4"
JOB_IMAGE = "python:3.11"
JOB_FLAVOR = "cpu-basic"
FINAL_JOB_STAGES = ("COMPLETED", "ERROR", "CANCELED", "DELETED")
POLL_SECONDS = 60
SECRET_NAMES = ("HF_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")


def git_output(*git_args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_DIR), *git_args], capture_output=True, text=True, check=True
    ).stdout.strip()


def build_job_script(snapshot_url: str, modal_arguments: list[str], launcher_log_path: str) -> str:
    """Shell script run inside the HF Job."""
    return f"""
set -uo pipefail
pip install --quiet modal=={MODAL_VERSION} huggingface_hub==2.6.0 >/dev/null 2>&1
mkdir -p /code /out && cd /code
ok=0
for attempt in 1 2 3 4 5 6; do
  if curl -sfL --retry 3 -H "Authorization: Bearer $HF_TOKEN" -o /tmp/code.tar.gz "{snapshot_url}" \\
     && tar -xzf /tmp/code.tar.gz -C /code; then ok=1; break; fi
  echo "download attempt $attempt failed"; sleep $((10 * attempt))
done
[ "$ok" = 1 ] || {{ echo "Could not fetch the code snapshot" | tee /out/launcher.log; exit 1; }}
modal run repro/modal_app.py {" ".join(modal_arguments)} 2>&1 | tee /out/launcher.log
rc=${{PIPESTATUS[0]}}
echo "modal_returncode: $rc" >> /out/launcher.log
[ -f /tmp/modal_run_report.json ] && cp /tmp/modal_run_report.json /out/
python - <<'PY'
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path="/out", path_in_repo="{launcher_log_path}", repo_id="{RUNS_DATASET}",
                      repo_type="dataset", commit_message="launcher log")
PY
exit $rc
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--groups", default="table1")
    parser.add_argument("--steps", type=int, default=0, help="smoke tests only: override the 20 000 steps")
    parser.add_argument("--max-cells-per-dim", type=int, default=0)
    parser.add_argument("--latent-dims", default="")
    parser.add_argument("--timeout", default="8h", help="HF Job timeout")
    parser.add_argument("--no-wait", action="store_true")
    arguments = parser.parse_args()

    if git_output("status", "--porcelain", "--untracked-files=no"):
        sys.exit("Uncommitted changes: commit first, the job runs git HEAD.")
    commit = git_output("rev-parse", "HEAD")
    run_id = f"{arguments.tag}/{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{commit[:7]}"

    hub = HfApi()
    hub.create_repo(RUNS_DATASET, repo_type="dataset", private=True, exist_ok=True)
    snapshot = subprocess.run(
        ["git", "-C", str(REPO_DIR), "archive", "--format=tar.gz", "HEAD"], capture_output=True, check=True
    ).stdout
    hub.upload_file(
        path_or_fileobj=io.BytesIO(snapshot),
        path_in_repo=f"code/{commit}.tar.gz",
        repo_id=RUNS_DATASET,
        repo_type="dataset",
        commit_message=f"code snapshot {commit[:7]}",
    )
    modal_arguments = ["--tag", run_id, "--groups", arguments.groups, "--repo-commit", commit]
    if arguments.steps:
        modal_arguments += ["--steps", str(arguments.steps)]
    if arguments.max_cells_per_dim:
        modal_arguments += ["--max-cells-per-dim", str(arguments.max_cells_per_dim)]
    if arguments.latent_dims:
        modal_arguments += ["--latent-dims", arguments.latent_dims]
    snapshot_url = f"https://huggingface.co/datasets/{RUNS_DATASET}/resolve/main/code/{commit}.tar.gz"
    job = run_job(
        image=JOB_IMAGE,
        command=["bash", "-c", build_job_script(snapshot_url, modal_arguments, f"runs/{run_id}/launcher")],
        flavor=JOB_FLAVOR,
        timeout=arguments.timeout,
        secrets={name: os.environ[name] for name in SECRET_NAMES},
    )
    print(f"Job {job.id} launched: {job.url}\nOutputs: datasets/{RUNS_DATASET}/runs/{run_id}")
    if arguments.no_wait:
        return 0
    while (stage := hub.inspect_job(job_id=job.id).status.stage) not in FINAL_JOB_STAGES:
        time.sleep(POLL_SECONDS)
    print(f"Job finished: {stage}")
    return 0 if stage == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
