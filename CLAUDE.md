# Working rules for this repository

This repository reproduces Table 1 of *When Does LeJEPA Learn a World Model?* (arXiv 2605.26379).
The plan and every validated decision are in `docs/PLAN.md`. Do not re-open validated decisions.

## Project rules
- The authors' code (klindtlab/lejepa-identifiability, pinned commit in `env/upstream.json`) is never modified.
  It is checked out under `.cache/upstream/` and imported as is. Our code wraps it.
- Only add what serves the claim (Table 1, its batch-budget story and the three contracts).
- One branch and one pull request per plan step. Small, atomic, explicit commits. Test before merging.
- Nothing is made public on the Hub or GitHub without the owner's explicit approval.
- Logs of every run are kept, failed runs included (`logs/failed/`).

## Python rules (from the owner's coding guide)
- Read the relevant files first; reuse the project's terms. One word per concept:
  `latent_dim` (N), `objective` (SIGReg / VICReg / InfoNCE), `candidate` (one of the K encoders), `cell` (one row of the run grid).
- Names reveal intent, match their type, and differ meaningfully. No cryptic abbreviations, no magic numbers
  (named constants instead). Nouns for classes, verbs for functions.
- PEP 8: `snake_case` functions and variables, `PascalCase` classes, `UPPER_SNAKE_CASE` constants,
  boolean predicates such as `is_selected`.
- Type hints on every new or modified function (PEP 585/604: `list[str]`, `X | None`).
- Google-style docstrings when the purpose is not obvious from the name.
- `pathlib.Path`, f-strings, `dataclass(frozen=True)` or `enum` instead of raw dicts for structured data;
  prefer tuples for fixed collections. No global state, no import-time side effects.
- Standard library first. No new dependency without the owner's approval. Approved: torch, numpy, scipy,
  scikit-learn, pyyaml, modal, huggingface_hub, pytest, ruff.
- No premature abstraction, no unused imports, variables or dead code. Do not rename public symbols
  or touch files unrelated to the task.
- Python only inside `.venv` locally (`python3.11 -m venv .venv`); on Modal the image pins the versions.
- Verify every change: `.venv/bin/ruff check .`, `.venv/bin/ruff format --check .` and `.venv/bin/pytest`.
- Summaries of a change list the files touched, what changed, and how it was verified.
