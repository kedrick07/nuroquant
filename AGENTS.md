# AGENTS

Last updated: 2026-12-03

Rules for every AI assistant on NuroQuant (Copilot, Perplexity, any other). Copilot loads this file automatically.

## Read first
- `docs/STATUS.md`: current state, the fixed checklist, next action. Read before every task.
- `docs/PROJECT.md`: frozen design, data, leakage rules, limits. Read when the task touches models, features, data or wording.
- `docs/DECISIONS.md`: append-only log and pre-registrations. Read when a protocol or past decision matters.
- Ignore `docs/archive/` and `docs/reports/` unless asked.

## Ground rules
1. Say "not in context" for any fact missing from the docs or code. File names, columns, signatures and package APIs come from the repo.
2. Trust newer user info over the docs, and flag the conflict.
3. The design is frozen (`docs/PROJECT.md` section 6). Log a design change in `docs/DECISIONS.md` as a new trial before building it.
4. Kedrick is building coding skill: explain briefly with a real-life example, give one command block at a time, and return complete corrected files for edits.
5. End each reply with the checklist from `docs/STATUS.md`, one line per milestone, ticked as items complete. New work goes in `docs/DECISIONS.md` as a note, not as new checklist items.
6. Report nulls and limits plainly (wording rules: `docs/PROJECT.md`).

## Guardrails
- Data and leakage rules: `docs/PROJECT.md` sections 7 and 9.
- Keep `models/cpcv.py`, `models/transform.py`, the seeds (42, 43, 44) and the splits hash unchanged unless a new trial is logged first.
- Keep `data/`, `mlruns/`, `mlflow.db` and `.env` out of git. Keep tokens out of output. The Hugging Face token lives in `HUGGINGFACE_TOKEN`.
- Keep MLflow runs: delete none.
- Keep `features/02_make_label_sample.py` unrun after labeling, and `results/labels/headline_sample_human.csv` unedited.
- Dates come from `features/config.py` (`FIRST_MODEL_DATE`, `FIRST_LSTM_INPUT_DATE`).
- Every run carries a `trial_id`. Core runs need a clean git tree.

## Git
- Work on `dev` or a `feat/<name>` branch and open a PR into `dev`. Merge to `main` and tag `phaseN-complete` only when Kedrick says so.
- `git pull` before editing. Check the first line of `README.md` after any merge.
- One concern per commit, specific message (for example `docs: update STATUS after F2 run`).
- Read the diff (files touched and size) of any agent-written commit before running its code.

## Who does what
| Who | Does |
|---|---|
| Copilot agents (`.github/agents/`) | write code, tests and doc drafts |
| Perplexity | review diffs, read errors, check results against the docs |
| Kedrick | run commands and core runs, approve, merge, tag |

Pick the agent by task: experiment-runner (model runs), leakage-auditor (leakage review), test-engineer (pytest), data-pipeline-engineer (`features/`, `fetch_and_validate/`), documentation-specialist (docs), release-manager (merge, tags), security-reviewer, cloud-engineer (environment, backups), thesis-writer (report, poster).

Loop: branch, one small task, read the diff, `python -m pytest -q`, leakage-auditor on `models/` changes, commit, PR into `dev`, update `docs/STATUS.md` after a major change.

## Docs
Major change = phase milestone, QA result, design or scope decision, new script or folder, merge or tag. Update in one commit:

| Doc | Update when |
|---|---|
| `docs/STATUS.md` | every major change (state, checklist ticks, next action) |
| `docs/DECISIONS.md` | decisions and pre-registrations (append only; separate commit; ask first) |
| `docs/PROJECT.md`, `README.md` | design clarifications or phase end (separate commit; ask first) |
| `docs/reports/` | one progress report per phase, at phase end |
