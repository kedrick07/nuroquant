# NuroQuant

Final Year Project, UPM FSKTM (Dept. of Multimedia). Author: Kedrick Selvanesan. Supervisor: Assoc. Prof. Dr. Azreen bin Azman.

Research project. Not financial advice. Results apply only to the 30-stock universe over 2019-2023.

**Status (2026-12-03):** Phases 1 and 2 complete (tags `phase1-complete`, `phase2-complete`). Phase 3 (models) in progress on `dev`: Ridge and XGBoost F0/F1 core runs done (N = 4). Details: `docs/STATUS.md`.

## Question
Among 30 well-covered US large caps over 2019-2023, does FinBERT headline sentiment (H1) improve weekly cross-sectional stock ranking beyond price features, and does macro context (H2) improve it further? Models: Ridge, Random Forest, XGBoost, LSTM, each on feature tiers F0 (technical), F1 (+ sentiment), F2 (+ macro, XGBoost only). Evaluation: combinatorial purged cross-validation, weekly rank IC, tracked in MLflow.

## Docs
| File | Purpose |
|---|---|
| `AGENTS.md` | rules for AI assistants and the working loop |
| `docs/STATUS.md` | current state, checklist, next action |
| `docs/PROJECT.md` | frozen design, data, leakage rules, limits |
| `docs/DECISIONS.md` | dated decision log and pre-registrations |
| `docs/reports/` | phase progress reports |
| `docs/archive/` | superseded docs (old README scope, CONTEXT, PLAN, BACKLOG, SESSIONS, SETUP, DESIGN, BRAND) |
| `.github/agents/` | nine specialist Copilot agents |

## Setup
```
git clone https://github.com/kedrick07/nuroquant.git
cd nuroquant && git checkout dev
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt   # requirements-core.txt for the core model packages
python -m pip check
```
- `requirements.txt` is a pinned snapshot. Install the CUDA build of PyTorch that matches your driver.
- Set `HUGGINGFACE_TOKEN` in your shell or a git-ignored `.env`. Never commit it.
- `data/`, `mlruns/` and `mlflow.db` are git-ignored: back them up outside git. Rebuild `data/` with the `fetch_and_validate` scripts (re-run order for a new ticker list: 7, 9, 10, 11, 12, 13, 14, 16).
- Package versions and data checksums: `results/phase2_snapshot.json`.

## Run
```
python -m fetch_and_validate.16_phase1_qa      # Phase 1 QA, expect 31/31
python -m features.07_phase2_qa                # Phase 2 QA, expect 24/24
python -m pytest -q                            # full test suite
python -m models.tracking                      # splits sha b53636f3906a, seeds (42, 43, 44)
python -m models.run_ridge F0 smoke dry 0,1    # tier, family, variant, splits
python -m models.phase3_qa                     # core-run completeness check
```
Phase 2 feature scripts run in order `features/00` to `features/12` (see `docs/archive/SETUP.md`). Do not re-run `features/02_make_label_sample.py` after labeling.

Core runs require a clean git tree. Parents record the actual panel SHA-256;
XGBoost F2 also records the macro and recipe SHA-256. The seven planned
reruns are blocked until the pre-registered supersedes/canonical workflow is
implemented and verified; see `docs/DECISIONS.md`.

## Layout
`fetch_and_validate/` Phase 1 pipeline, `features/` Phase 2 scripts and `config.py`, `models/` Phase 3 code, `tests/` pytest, `results/` small tracked outputs, `docs/` project documents, `.github/` Copilot instructions, agents and PR template.
