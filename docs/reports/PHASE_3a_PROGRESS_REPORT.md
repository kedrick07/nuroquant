# NuroQuant — Phase 3a Progress Report (Models: Harness, Ridge and XGBoost)

## 0. Report Header
| Field | Value |
|---|---|
| Phase | 3a — Models, part A: sub-phases 3.0 to 3.4 (partial). A progress report, not the Phase 3 close-out |
| Report date | 2026-11-30 |
| Period covered | 2026-10-26 to 2026-11-30 |
| Author | Kedrick Selvanesan |
| Repository | `kedrick07/nuroquant`, branch `dev` |
| Git reference | `main` = `97729b7` (PR #1); `dev` ahead with Phase 3 work; tags `phase1-complete` (`ae19c97`), `phase2-complete` (`c80280a`) |
| Status | In progress. 3.0 to 3.3 complete; 3.4 Ridge and XGBoost F0/F1 complete; XGBoost F2 wiring in progress |

> Record as of 2026-11-30. Updates after the report date (verified 2026-12-03):
> - The F2 inner-fold transformer is committed (`1c568a8`), the F2 runner patch is committed (`51bd747`), and the XGBoost F0/F1 results are logged in the docs (`aa1f0dd`).
> - Commit `46a4f3b` (2026-12-02, written with Copilot and Antigravity agents) refactored the runners into one shared `run_cpcv_experiment`. It was checked against the stored core runs: 66 tests pass, the splits hash and seeds are unchanged, and split-18 smoke runs for Ridge F0 and XGBoost F0 match the core runs exactly. A runner bug found in the review was fixed in `0503311`. See `docs/DECISIONS.md`.
> - The XGBoost F2 dry run and core run have not been run yet. N is still 4.

## 1. Executive Summary
The CPCV splitter, fold-wise macro transformer and MLflow tracking are built and tested. Tuned Ridge (F0, F1) and tuned XGBoost (F0, F1) core runs are finished and verified from MLflow, giving N = 4 counted trials. All four runs used the pinned seeds (42, 43, 44) and the pinned splits hash. Mean split weekly rank IC is close to zero for every run, so the results are descriptive only; H1 and H2 are decided in Phase 4.

XGBoost F2 has a per-inner-fold macro transformer (tested). Its runner patch and dry run are the next actions. Random Forest, LSTM, the finbert-tone robustness runs and the Phase 3.7 gate are not started.

**Key facts for the next step**
- N = 4 (ridge_F0_main, ridge_F1_main, xgboost_F0_main, xgboost_F1_main).
- XGBoost selected configs sit at the grid edge (300 trees in 27 of 28 F0 splits and 22 of 28 F1 splits). The grid was not widened.
- Mean ICs are near zero; simulated power needs an IC gain of about 0.015-0.032.

## 2. Objectives vs Outcomes
| # | Planned objective | Outcome | Status |
|---|---|---|---|
| 3.0 | Close out Phase 2: clean environment, `requirements.txt`, merge `dev` to `main` | PR #1 merged (`97729b7`) | Done |
| 3.1 | CPCV splitter (N=8, k=2, 28 splits, 7 paths; purge 5, embargo 20) | `models/cpcv.py` and tests | Done |
| 3.2 | Fold-wise macro transformer (train-only scaling, clip at 5, 8 interactions) | `models/transform.py` and tests | Done |
| 3.3 | MLflow tracking harness (parent and child runs, tags, trial counting, pinned seeds and splits hash) | `models/tracking.py` and tests | Done |
| 3.4 | Core runs: Ridge F0/F1, XGBoost F0/F1/F2, Random Forest F0/F1 with nested tuning (4 inner purged folds, weekly rank IC, identical budget per tier) | Ridge F0/F1 and XGBoost F0/F1 done; XGBoost F2 wired, not run; Random Forest not started | In progress |
| Later | 3.5 LSTM F0/F1; 3.6 finbert-tone robustness; 3.7 path-level IC, CSV export, QA, report, tag `phase3-complete` | Not started | Planned |

## 3. Deliverables Inventory
| Item | Status | Reference |
|---|---|---|
| Phase 3.0 close-out, merge to `main` | Done | `97729b7` |
| `models/cpcv.py` and tests | Done | `7676aac` |
| `models/transform.py` and tests | Done | `b3334ba` |
| `models/tracking.py` and tests | Done | `668271f` |
| Weekly IC schedule, Ridge smoke runs | Done | `467c693` |
| Inner splitter, Ridge alpha selection | Done | `c69a46b` |
| `models/run_ridge.py`, Decision Log entry | Done | `9fd7e04` |
| Ridge core runs recorded in docs | Done | `b31dbaa` |
| Session notes reordered (newest first) | Done | `d7eb152` |
| XGBoost protocol pre-registered; notes refreshed | Done | `6191a08` |
| XGBoost tuning code, tests and runner; F0/F1 core runs | Done | `36de277` (recorded on both core runs) |
| XGBoost F0/F1 results logged in docs | Done (hash not confirmed at report date) | `aa1f0dd` (confirmed 2026-12-03) |
| F2 inner-fold macro transformer and 3 tests | Tests pass (59 total); commit not confirmed at report date | `1c568a8` (confirmed 2026-12-03) |
| `run_xgb.py` F2 patch | Given, not yet run at report date | `51bd747` (committed; still not run) |
| Random Forest, LSTM, finbert-tone runs, 3.7 gate | Not started | — |

### Core run results (descriptive only)
| Trial | Parent run id | Mean split weekly IC |
|---|---|---|
| ridge_F0_main | `8054a55e618243589403b90f947af2ae` | -0.01903 |
| ridge_F1_main | `34814df7be4449919f7043cfaae61043` | -0.01771 |
| xgboost_F0_main | `1189c981849d4e3d9afaccfb7c41dd69` | +0.00455 |
| xgboost_F1_main | `dd5d972181c0482b99a5f329229fbd4b` | -0.00397 |

These are means of 28 split-level weekly ICs. They are not paired tests and say nothing yet about H1 or H2.

## 4. Scope and Design Changes
- No change to the frozen design (`docs/CONTEXT.md` section 6, now `docs/PROJECT.md`).
- Choices made inside the frozen design and logged:
  - Ridge tuning grid and procedure (`9fd7e04`).
  - XGBoost tuning protocol (2026-11-26): 8-config grid (depth 2 or 3, trees 100 or 300, min_child_weight 50 or 200), fixed learning rate 0.03, subsample 0.8, colsample 0.8, lambda 10, no early stopping, seeds 42-44 averaged, ties to the simpler config.
- Weekly evaluation schedule pinned: every 5th trading day from 2019-03-29 (239 dates, last 2023-12-19).
- F2 was blocked in the XGBoost runner until the macro transformer was fit inside each inner training fold. This follows the logged protocol.

## 5. Errors, Bugs and Debugging Record
| ID | Symptom | Root cause | Fix | Lesson |
|---|---|---|---|---|
| P3a-E1 | New `SESSIONS.md` entries appended below the "Earlier" section; one heading indented | Edit applied at the wrong place | Reordered newest first (`d7eb152`) | Check where an edit lands; the file is newest first |
| P3a-E2 | Diff of `b31dbaa` showed apparent deletions | Line reflow only | Confirmed content preserved | Read diffs, not just stats |
| P3a-E3 | Active state block in `SESSIONS.md` stale (dated 2026-11-03) | Not updated after later work | Refreshed in `6191a08` and again after the XGBoost runs | Update the active state after each major change |
| P3a-E4 | An assistant flagged a Ridge F0 parent id as possibly invented | Ids were not yet cross-checked | MLflow lookup returned the same id; notes were correct | Verify ids from MLflow before accusing a doc |
| P3a-E5 | Stray keystrokes in one XGBoost F0 console line (split 04) | Typing during the run | Verification found no bad children | Do not type in the run terminal |

Errors found after the report date are in `docs/DECISIONS.md` (2026-12-03): the weekly-coverage check in the refactored runner required all 239 weekly dates in every split; fixed in `0503311`.

## 6. Data and Model Quality
- Tests: 59 pass at the report date (`python -m pytest -q`), with 1 known MLflow/SQLAlchemy deprecation warning. 66 pass after 2026-12-03. They include 8 XGBoost tuning tests (selection, no-leak check, determinism, tie-break, grid pin, F2 alignment, F2 outside-data invariance, scaler fit-dates check).
- Each core run was verified from MLflow:
  - parent FINISHED, family `core`, `counts_toward_N` true, `git_dirty` false;
  - splits hash `b53636f3906a1f9136788a6e989b1d75d6d50aa46e095b6741f331a8089786e4`, seeds 42, 43, 44;
  - 28 FINISHED children, finite predictions, no duplicate date-ticker keys, 8 inner configs logged per child;
  - mean child IC equals the parent metric.
- Weekly coverage: 59-60 paired weekly dates per split, 30 stocks per date.
- Trial counter N = 4. Smoke and tuning runs do not count.

## 7. Known Limitations and Risks Carried Forward
| # | Limitation / risk | Severity | Mitigation |
|---|---|---|---|
| 1 | XGBoost selected configs sit at the edge of the pre-registered grid; the best setting may lie beyond it | M | Grid not widened; any widening is a new logged trial |
| 2 | All mean ICs are near zero (minimum detectable IC gain about 0.015-0.032) | H | Report nulls as findings |
| 3 | FinBERT validation macro F1 0.516, below the 0.65 target | H | finbert-tone is a robustness variant |
| 4 | Inherited limits (survivorship, short regime-specific sample, news mostly FNSPID, sector skew, flat costs) | M | `docs/PROJECT.md` section 11 |

## 8. Open Decisions
| Decision | Status at report date | Status 2026-12-03 |
|---|---|---|
| Random Forest tuning grid and budget, pre-registered in the Decision Log before any run | Not yet designed | Open (Phase 3b R2) |
| Whether XGBoost F2 shows the same grid-edge behavior (still no widening without a new logged trial) | Open | Open (R1) |
| LSTM grid, 2 inner folds and ~1 GPU-day cap (frozen spec, `docs/PROJECT.md` 6.5) | Confirm | Open (R3) |
| Timing of the context-doc sync | Planned at Phase 3 close-out | Synced early on 2026-12-03 as part of the docs consolidation |
| Whether Phase 3 reports continue as 3b after Random Forest or after LSTM | Author's choice | Phase 3b is the plan for the remaining Phase 3 work |

## 9. Hand-off
**Do first, in order (as written at the report date)**
1. `git log --oneline -8` and `git status --short` on `dev`. Confirm the docs commit for XGBoost F0/F1 results, the F2 inner-fold transformer commit and whether `models/run_xgb.py` has the F2 patch committed. (All three confirmed 2026-12-03.)
2. `python -m models.run_xgb F2 smoke dry 0,1` (expect two split lines with 60 weekly dates and 36 features), then `python -m models.run_xgb F2 core main` (roughly 8-10 minutes).
3. Verify the F2 core run with the same MLflow checks as F0/F1 (`n_features` = 36; N becomes 5).
4. Back up `mlflow.db` and `mlruns` again after F2.
5. Log the XGBoost F2 result and the grid-edge note in the Decision Log, then pre-register the Random Forest protocol before running it.

**Key identifiers**
| Item | Value |
|---|---|
| Seeds | (42, 43, 44) |
| Splits hash | `b53636f3906a1f9136788a6e989b1d75d6d50aa46e095b6741f331a8089786e4` |
| Weekly schedule | offset 0, 239 dates, 2019-03-29 to 2023-12-19 |
| Features | F0 = 12, F1 = 18, F2 = 36 |
| Latest MLflow backup | 2026-11-30 23:32: `mlflow_20261130_2332.db`, sha256 `566691e3fea8bbfe236366ea0a2ad45016510611ea785bc41f245d6551c2e8ab`; `mlruns` archive 635 entries |
| Earlier backup | `a09ae9b7e228` (full hash `a09ae9b7e22882f789a7e6371101be41c56d73886f05d00dcfa8ccfd36f94504`) |
| Runner usage | `python -m models.run_xgb TIER FAMILY VARIANT [splits]`; `python -m models.run_ridge TIER FAMILY VARIANT [splits]` |

## 10. Reproducibility
- Environment: Fedora, Python 3.14.8, mlflow 3.17.1, xgboost 3.4.1; `requirements.txt` pinned (full pip freeze).
- Data and features are git-ignored under `data/`; back them up separately. Checksums: `results/phase2_snapshot.json`.
- MLflow: SQLite `mlflow.db` plus `mlruns/` artifacts, both git-ignored and backed up in `~/nuroquant_backups`. Runs are never deleted.
- Commands: `python -m pytest -q`; `python -m models.run_ridge F0 core main`; `python -m models.run_xgb F0 core main`. Core runs require a clean git tree (`git_dirty` must be false).

## 11. Timeline
| Date | Event |
|---|---|
| 2026-10-26 | 3.0 close-out; PR #1 merged (`97729b7`) |
| 2026-10-27 | 3.1 CPCV splitter and 3.2 macro transformer |
| 2026-11-03 | 3.3 MLflow tracking committed |
| 2026-11-20 | Ridge smoke runs; weekly schedule pinned; checkpoint `467c693` |
| 2026-11-21 | Ridge F0/F1 core runs; MLflow backup; docs `b31dbaa` |
| 2026-11-26 | Session notes reordered; XGBoost protocol pre-registered (`6191a08`); tuning code, tests, runner, dry run; XGBoost F0 core run |
| 2026-11-30 | XGBoost F1 core run; second MLflow backup; results logged; F2 inner-fold transformer tested; this report |
| 2026-12-02 | Runner refactor `46a4f3b` (agent-assisted) |
| 2026-12-03 | Refactor verified; weekly-coverage fix `0503311` |

## 12. Repository Notes
- Tracked: `fetch_and_validate/`, `features/`, `models/`, `tests/`, `results/`, `docs/`, `README.md`. Ignored: `data/`, `mlflow.db`, `mlruns/`.
- Never overwrite `README.md` from a stale copy. Run `git pull` before editing docs.
- At the report date, phase reports were kept outside the repo; since 2026-12-03 they live in `docs/reports/`.

## 13. Sign-off
| Role | Name | Date |
|---|---|---|
| Author | Kedrick Selvanesan | ____________ |
| Supervisor review | Assoc. Prof. Dr. Azreen bin Azman | ____________ |
