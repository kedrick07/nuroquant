# NuroQuant — Phase 3b Progress Report (Models, part B: refactor check, XGBoost F2, Random Forest)

## 0. Report Header
| Field | Value |
|---|---|
| Phase | 3b — Models, part B: runner refactor verification (R0), XGBoost F2 (R1), Random Forest F0/F1 (R2), plus QA/export/LSTM-window code (R2.5) |
| Report date | 2026-12-09 |
| Phase period | 2026-12-01 (after the Phase 3a report of 2026-11-30) to 2026-12-09 |
| Author | Kedrick Selvanesan |
| Git reference | branch `dev`, latest commit seen on GitHub `dbc9e7f` (2026-12-08); `main` = `97729b7`; tags `phase1-complete`, `phase2-complete`; no `phase3-complete` yet |
| Status | In progress, with one open item: Random Forest F1 core run not yet verified (three failed attempts recorded; overnight retry result TO CONFIRM from `~/nuroquant_logs/night_all_*.log`) |
| Gate result | No phase gate yet (the Phase 3 QA gate is R5). Per-run MLflow verification: XGBoost F2 passed, RF F0 passed, RF F1 not passed |

## 1. Executive Summary
Phase 3b was meant to check the shared runner refactor, finish XGBoost F2, and run Random Forest F0 and F1 under a protocol written before any RF run. The refactor was verified (66 tests, same splits hash and seeds, split-18 smoke runs match the earlier core runs exactly), XGBoost F2 and RF F0 finished and passed the MLflow checks, and the RF protocol was pre-registered on 2026-12-04. RF F1 is not finished: three attempts on `random_forest_F1_main` failed part-way (after 3 and 21 of 28 splits in the two attempts with child counts recorded), and the cause is not yet identified.

The one thing Phase 3c must know: trial counter N = 6 (Ridge F0/F1, XGBoost F0/F1/F2, RF F0); it becomes 7 only when RF F1 is verified, and every core mean IC so far is close to zero (descriptive only; H1 and H2 are decided in Phase 4).

Headline numbers:
- XGBoost F2: parent `b4e7c626d1664357b55439dbb12274c6`, 36 features, mean split weekly IC -0.00693425930359715.
- RF F0: parent `555dad184ada4a6f96b351bf8c494a04`, 12 features, mean split weekly IC +0.0028876987344022284, 28 FINISHED children, 21 min 58 s wall clock.
- RF F1: no verified result.
- Trial counter N = 6.

## 2. Objectives vs Outcomes
| # | Planned objective | Outcome | Evidence (file, check, commit) | Status |
|---|---|---|---|---|
| R0 | Verify the shared-runner refactor | Diff read; 66 tests pass; splits hash `b53636f3906a` and seeds (42, 43, 44) unchanged; split-18 smoke runs reproduce Ridge F0 -0.018969225064886897 and XGBoost F0 0.006384872080088987 | `46a4f3b`, `0503311`, Decision Log 2026-12-03 | Done |
| R1 | XGBoost F2 core run, verified | 28 FINISHED children, 36 features, `counts_toward_N` true, `git_dirty` false; mean child IC equals parent metric | parent `b4e7c626...`, code commit `db15f57`, Decision Log 2026-12-04 | Done |
| R1b | Back up MLflow after F2 | `mlflow_20261204_1453.db` and `mlruns_20261204_1453.tar.gz` with sha256 recorded | Decision Log 2026-12-04 | Done |
| R2a | Pre-register the RF protocol | 4 configs (`min_samples_leaf` {5, 20} x `max_features` {sqrt, 0.5}), 200 trees, 4 inner purged folds, 3 seeds, finite weekly IC required, deterministic tie rule | `4da4b0f` | Done |
| R2b | RF tuning, tests and runner | RF tuning in `models/tuning.py` with tests; `models/run_rf.py` as a callback on the shared runner; fitted RF models not stored as MLflow artifacts (size) | `fe70ec2`, `93d29f8` | Done |
| R2c | RF two-split dry runs | `random_forest_F0_dry` and `random_forest_F1_dry` FINISHED on 2026-12-04 | MLflow runs `92c2380a...`, `ded23943...` | Done |
| R2d | RF F0 core run, verified | FINISHED, 28 FINISHED children, 12 features, 28 splits, `counts_toward_N` true, `git_dirty` false, commit `93d29f82dc482a567347ca300b457d2b7ca2d150`; all four configs selected | parent `555dad18...` | Done |
| R2e | RF F1 core run, verified (N = 7) | Three failed attempts; cause not yet identified; overnight retry result TO CONFIRM | MLflow runs listed in section 5 | Not done |
| R2f | Log RF results, grid-edge note, back up MLflow | Pending until F1 verified | n/a | Not done |
| R2.5 | QA extension, path-level IC export, LSTM window builder | Written and committed in one commit; not yet tested or leakage-reviewed | `dbc9e7f` | Written, untested |
| R2.6 | Overnight scripts | `scripts/night_qa.sh` and `scripts/night_all.sh` written; the first stopped correctly because no finished F1 parent existed | scripts folder | Written, run result TO CONFIRM |

## 3. Deliverables Inventory
| Path | Contents / size | Used by next phase? | Git-tracked? | Backup location |
|---|---|---|---|---|
| `models/runner.py` | Shared CPCV outer loop `run_cpcv_experiment`, weekly schedule | Yes (all runs) | Yes | GitHub (`dev`) |
| `models/tuning.py` | Ridge, XGBoost and RF nested tuning | Yes | Yes | GitHub |
| `models/run_rf.py` | RF runner (callback on the shared runner) | Yes | Yes | GitHub |
| `models/phase3_qa.py` | Extended QA for RF/LSTM, `--trial` option, read-only | Yes (R5 gate) | Yes (`dbc9e7f`) | GitHub |
| `models/export_results.py` | Path-level weekly IC and trial table export | Yes (Phase 4 input) | Yes (`dbc9e7f`), not yet run | GitHub |
| `models/lstm_data.py` | Date-batched LSTM windows, F0/F1 | Yes (R3) | Yes (`dbc9e7f`), not yet tested | GitHub |
| `tests/` | Tests for the above (66 passing at the last recorded run, 2026-12-03; later count TO CONFIRM) | Yes | Yes | GitHub |
| `scripts/night_qa.sh`, `scripts/night_all.sh` | Overnight verify/backup/test/export queues | Yes | Committed (TO CONFIRM) | GitHub |
| `docs/DECISIONS.md`, `docs/STATUS.md`, `docs/PROJECT.md` | Consolidated docs (five active files) | Yes | Yes | GitHub |
| `mlflow.db`, `mlruns/` | All runs; never deleted | Yes | No (ignored) | `~/nuroquant_backups`; latest recorded backup 2026-12-04 14:53; a post-RF-F0 backup is TO CONFIRM |
| `results/phase3_weekly_ic.csv`, `results/phase3_trials.csv` | Output of `export_results.py` | Yes | Not yet generated or committed (TO CONFIRM) | n/a |

## 4. Scope and Design Changes
No change to the frozen design. Choices made inside it:
| Date | Change | From -> To | Reason | Impact on later phases | Logged in |
|---|---|---|---|---|---|
| 2026-12-02 | Runner refactor | Separate Ridge/XGBoost loops -> one `run_cpcv_experiment` with model callbacks | Remove duplicated code before adding RF and LSTM | All later runners use it | Decision Log 2026-12-03 |
| 2026-12-03 | Non-finite inner IC | Skipped by the pandas mean -> candidate invalid; error if every candidate invalid | Matches the "finite weekly IC" rule | Could explain RF F1 failures (not confirmed) | Decision Log 2026-12-03 |
| 2026-12-03 | Workflow and docs | Eleven doc files -> five; nine Copilot agents; Perplexity checks diffs | Fewer files to keep in sync | Reports now stored in `docs/reports/` | Decision Log 2026-12-03 |
| 2026-12-04 | RF protocol | Not designed -> 4-config grid, 200 trees, 4 inner folds, 3 seeds | Required before any RF run | RF F0/F1 | Decision Log 2026-12-04 |
| 2026-12-04 | RF artifact policy | Save fitted models -> do not save fitted RF models as MLflow artifacts | Artifact size; predictions, params, metrics and fold scores are kept | Fitted RF models cannot be reloaded from MLflow | `93d29f8` |
| 2026-12-08 | Robustness plan (not yet in the Decision Log) | Six variants listed -> revised plan with row exclusion for NVDA, 29-stock target for META, optional runner parameters instead of duplicate runners, embargo 60 also on inner folds | Review of the plan | Phase 3c robustness runs | Drafted; to be logged before any robustness run |

## 5. Errors, Bugs and Debugging Record
| ID | Date | Symptom | Root cause | Fix | How it was verified | Prevention / lesson | Affects later phases? |
|---|---|---|---|---|---|---|---|
| P3b-E1 | 2026-12-03 | Weekly coverage check failed in the refactored runner | It required all 239 global weekly dates in every split | Check only that split's own test dates (`0503311`) | 66 tests; smoke runs match core runs | Read agent diffs before running | No |
| P3b-E2 | 2026-12-04 | RF fitted models too large to store per child run | RF with 200 trees x 28 children | Artifact policy: do not save fitted RF models (`93d29f8`) | RF F0 run finished with predictions, params, metrics kept | Decide artifact policy before long runs | RF models cannot be reloaded |
| P3b-E3 | 2026-12-04 | `random_forest_F1_main` parent stuck RUNNING (`2d64657e...`) and one FAILED after under a minute (`cb487bd0...`) | Not recorded | Left in MLflow (runs are never deleted) | Seen in MLflow query | Check status in MLflow, not by assumption | Excluded from N (not FINISHED) |
| P3b-E4 | 2026-12-08 | RF F1 attempt `b0498053...` FAILED after about 21 min with 21 FINISHED and 1 FAILED child | Not yet identified | Open | MLflow child counts | Capture the traceback from the console | Blocks N = 7 |
| P3b-E5 | 2026-12-08 | RF F1 attempt `ebeecf4e...` FAILED after about 2 min with 3 FINISHED and 1 FAILED child | Not yet identified; failure point differs from E4 | Open | MLflow child counts | See E4 | Blocks N = 7 |
| P3b-E6 | 2026-12-08 | `phase3_qa --trial random_forest_F1_main` reported all ten checks FAIL | No FINISHED F1 parent existed (E3-E5) | Correct QA behaviour; the batch script stopped there | QA output and MLflow query | QA must count FINISHED parents only; check whether the four failed F1 parents also trip `one_parent` after a successful rerun | Possibly |
| P3b-E7 | 2026-12-08 | The thread treated RF F1 as still running when it had already failed at 22:47 | Run status was taken from chat, not MLflow | Queried MLflow | MLflow runs table | Verify run status in MLflow before advising | Process only |
| P3b-E8 | 2026-12-08 | `random_forest_F0_main` has two FINISHED parents (`208d5df5...` 2026-12-04, `555dad18...` 2026-12-08) | The 2026-12-04 run predates the artifact-policy commit `93d29f8`; reason for the rerun TO CONFIRM | Open: record which parent is canonical (`555dad18...`) | MLflow query | Exporter and QA stop on duplicate FINISHED parents | Yes (QA/export) |
| P3b-E9 | 2026-12-08 | Tasks A-C committed together as "added lstm codes" without tests or review | Rule "one concern per commit" not followed | None yet; run tests and leakage review before building on it | `dbc9e7f` file list | Commit per task | Yes (R3) |

## 6. Data and Model Quality
**Validation checks run**
- Each core run is checked from MLflow: parent FINISHED, family core, `counts_toward_N` true, `git_dirty` false, splits hash `b53636f3906a1f9136788a6e989b1d75d6d50aa46e095b6741f331a8089786e4`, seeds 42,43,44, 28 FINISHED children, mean child IC equals parent metric.
- XGBoost F2: passed (36 features; 300 trees in 19 of 28 splits, depth 3 in 13, `min_child_weight` 50 in 12).
- RF F0: passed (12 features, 28 splits, mean child IC 0.0028876987344022284 vs parent 0.002887698734402228, all four configs selected; weekly ICs per split range -0.0457 to +0.0491, 14 of 28 positive, 59-60 weekly dates per split).
- RF F1: not passed. The two-split dry run FINISHED on 2026-12-04, so the F1 code path works on at least those splits.

**Documented anomalies**
- XGBoost grid-edge behaviour (F0 27/28, F1 22/28 at 300 trees; F2 19/28). The grid is unchanged; widening would be a new logged trial.
- RF F0 mean IC is descriptive only. It is not an H1 result.
- Duplicate FINISHED F0 parent and failed/stale F1 parents (section 5).

**Leakage and look-ahead controls**
| Control | Test that proves it |
|---|---|
| Purge 5 / embargo 20; no label window overlaps a test date | CPCV unit tests incl. no-purge and no-embargo mutation tests |
| Macro scaler fit on training dates only (and inside each inner fold for F2) | Transformer tests incl. a leaky all-dates fit that must be caught; XGBoost F2 outside-data invariance test |
| Same splits and seeds for every run | Splits hash pinned by a test; seeds 42, 43, 44 |
| RF tuning does not use outer test data | RF tuning no-leak and determinism tests |
| LSTM windows (written, untested) | `tests/test_lstm_data.py` — run and have leakage-auditor review before R3 |

## 7. Known Limitations and Risks Carried Forward
| # | Limitation / risk | Severity (L/M/H) | Which later result it affects | Mitigation |
|---|---|---|---|---|
| 1 | RF F1 cause unknown; a rerun may fail again | H | N = 7, H1 (RF family) | Capture traceback; log any protocol change before rerunning |
| 2 | Mean ICs are near zero; 239 weekly cross-sections; 80% power needs an IC gain of about 0.015-0.032 | H | H1/H2 | Report null results as findings |
| 3 | XGBoost chosen configs sit at the grid edge | M | XGBoost IC levels | Grid unchanged; any widening is a new logged trial |
| 4 | Fitted RF models are not stored | L | RF explainability (SHAP/permutation) | Re-fit with stored params if needed |
| 5 | Duplicate F0 parent and failed F1 parents may trip QA/export | M | R5 gate, exports | Make QA count FINISHED parents only; record the canonical parent |
| 6 | Task A-C code is untested | M | R3, R5 | pytest and leakage review first |
| 7 | FinBERT validation F1 0.516; finbert-tone is optimistic | M | H1 interpretation | Robustness run |
| 8 | Failed attempts add runs to MLflow under one `trial_id` | L | Deflated Sharpe N | N counts distinct trial ids, FINISHED only |

## 8. Open Decisions and Blockers
| Decision / blocker | Owner | Needed by (phase / date) | Recommended option |
|---|---|---|---|
| Cause of the RF F1 failures and whether to rerun | Author | Before Phase 3c starts | Read the console traceback and the failed child's tags; fix; log in the Decision Log before rerunning |
| Canonical parent for `random_forest_F0_main` | Author | Before R5 QA | `555dad18...` (artifact-policy commit); document the other |
| NVDA gap-month list | Author | Before the NVDA robustness run | The list is not in the repo docs found in this review; take it from the Phase 1 coverage output |
| META exclusion: feature ranks and `beta60` | Author | Before the META run | Keep as built, recompute `target_rank` over 29, document |
| LSTM grid, dropout placement, GPU cap | Author | Start of R3 | Time one fit first, then pre-register |
| Update `docs/STATUS.md` (last updated 2026-12-04, still says "run the RF dry run") | Author | Now | Update after RF F1 is resolved |

## 9. Hand-off Notes for the Next Phase (3c)
**Inputs ready**
- MLflow parents: Ridge F0 `8054a55e618243589403b90f947af2ae`, F1 `34814df7be4449919f7043cfaae61043`; XGBoost F0 `1189c981849d4e3d9afaccfb7c41dd69`, F1 `dd5d972181c0482b99a5f329229fbd4b`, F2 `b4e7c626d1664357b55439dbb12274c6`; RF F0 `555dad184ada4a6f96b351bf8c494a04`.
- Code on `dev`: shared runner, tuning, `run_rf.py`, extended QA, export, LSTM windows (untested).

**Constants and conventions**
- Seeds (42, 43, 44); splits hash `b53636f3906a1f9136788a6e989b1d75d6d50aa46e095b6741f331a8089786e4`; weekly schedule offset 0, 239 dates, 2019-03-29 to 2023-12-19; F0 = 12, F1 = 18, F2 = 36 features.
- Core runs only on a clean git tree; runs are never deleted; N counts distinct `trial_id` values among FINISHED runs with `counts_toward_N` true.

**Do-not-do list**
- Do not relaunch RF F1 before the cause is known.
- Do not change a protocol after seeing results without a new logged trial.
- Do not run robustness variants before their pre-registration entries are committed.
- Do not edit files that a running job imports, and do not commit between a run's start and its recorded commit check.

**Suggested task order**
1. Resolve RF F1 (traceback, fix, log, rerun, verify), then log RF F0/F1 and back up MLflow.
2. Run `pytest`, the QA, and the export on the Task A-C commit; leakage review of `lstm_data.py`.
3. LSTM: time one fit, pre-register the grid, then tuning, `run_lstm.py`, dry run, F0 and F1 core runs.
4. Pre-register the six robustness variants, add the optional runner parameters (training target, embargo, row filter), prove defaults unchanged on split 18, then run in the order `target_ret5_xs` and embargo 60, NVDA and META, finbert-tone, `summary_extra`.
5. R5 close-out.

**Acceptance checks for Phase 3c**
- Split-18 default runs still reproduce XGBoost F0 0.006384872080088987 and Ridge F0 -0.018969225064886897.
- QA passes for every core trial; export reproduces each logged child IC within 1e-12.
- No training window contains test-date rows; LSTM windows have no NaN and need nothing before 2019-03-04.

## 10. Reproducibility
- **Environment:** Fedora, Python 3.14.10, mlflow 3.17.1, xgboost 3.4.1, NVIDIA RTX 4050 Laptop (6.1 GB VRAM).
- **Commands:** `python -m pytest -q`; `python -m models.run_ridge F0 core main`; `python -m models.run_xgb F2 core main`; `time python -m models.run_rf F0 core main`; `python -m models.phase3_qa --trial <trial_id>`; `python -m models.export_results --out-dir results`.
- **Seeds and pins:** seeds 42, 43, 44; splits hash above; RF `random_state` = each seed; RF F0 code commit `93d29f82dc482a567347ca300b457d2b7ca2d150`.
- **Re-run time and cost:** RF F0 about 22 minutes wall clock on the local machine; XGBoost F2 core run about 8-10 minutes (estimate recorded in the Phase 3a report); no paid services.

## 11. Timeline and Effort
| Date | Milestone / commit | Notes |
|---|---|---|
| 2026-12-02 | Shared runner refactor `46a4f3b` | Written with Copilot and Antigravity agents |
| 2026-12-03 | Weekly-coverage fix `0503311`; refactor verified; docs consolidated | 66 tests pass |
| 2026-12-04 | XGBoost F2 core run (`db15f57`) and MLflow backup; RF protocol pre-registered (`4da4b0f`); RF runner (`fe70ec2`); artifact policy (`93d29f8`) | RF dry runs finished; first RF F1 attempts failed |
| 2026-12-08 | RF F0 core run verified (14:16-14:38); RF F1 failed twice; Tasks A-C committed (`dbc9e7f`); robustness plan reviewed | N = 6 |
| 2026-12-09 | Overnight queue result TO CONFIRM; this report | Week 9 of the plan |
- **Planned vs actual:** no planned duration for 3b is recorded. The main slip is RF F1, which failed three times.

## 12. Repo and Process Notes
- **Branching:** `main` = `97729b7`; `dev` ahead with all Phase 3 work; tags `phase1-complete`, `phase2-complete`; `phase3-complete` pending.
- **Process incidents and rules added:** (1) check run status in MLflow before advising on a run; (2) one concern per commit (Tasks A-C were committed together); (3) a clean tree is required before any core run, so scripts must be committed first; (4) record failed attempts in the Decision Log rather than deleting them.

## 13. Sign-off Checklist
- [ ] All gate checks pass (or exceptions documented): RF F1 outstanding
- [ ] README updated; Decision Log updated: RF F0/F1 results and failed attempts not yet logged
- [ ] Deliverables committed or backed up (git-ignored data included): post-RF-F0 MLflow backup TO CONFIRM
- [x] Open decisions assigned to a phase
- [ ] Branches merged and tagged: not applicable until Phase 3 closes
- [ ] Hand-off notes reviewed
