# STATUS

Last updated: 2026-12-27

Single place for current state. Update after every major change. The checklist is fixed: new work is a note in `docs/DECISIONS.md`, not a new item, unless the frozen design changes.

## Phases
| Phase | Focus | Status |
|---|---|---|
| 1 | Data collection and preprocessing | Done (QA 31/31, tag phase1-complete) |
| 2 | Feature engineering | Done (QA 24/24, tag phase2-complete) |
| 3 | Models, MLflow tracking | In progress (Phase 3b below) |
| 4 | Evaluation: CPCV, IC, significance, SHAP | Planned. H1 and H2 are decided here |
| 5 | Backtest vs equal-weight-30, F0, random, reversal | Planned |
| 6 | Read-only local dashboard (design in `docs/archive/DESIGN.md`) | Planned, built last, first to cut |
| 7 | Cloud deployment | Cut |

## Active state
- Next action: score the pre-registered `summary_extra` variant when ready, verify the isolated features and panel, and log the scores-file hash with the F1 trial.
- As of 2026-12-27, finished-trial count N = 17 (fresh store): nine core trials, finbert-tone F1, `target_ret5_xs` F0/F1, `embargo60` F0/F1, `no_meta` F0/F1 and `nvda_gap` F1. Parent run names and means are in the Decision Log. Earlier N = 5 parents are in the archived legacy store.
- Mean split weekly IC (descriptive only): Ridge F0 -0.019, Ridge F1 -0.018, XGBoost F0 +0.005, XGBoost F1 -0.004, XGBoost F1 finbert-tone -0.004421, XGBoost F2 -0.006934, LSTM F0 -0.01451, LSTM F1 -0.01263.
- LSTM core runs used commit `798f793`, with 28 FINISHED children per tier (56 total); both have `counts_toward_N=true`. F0 parent `d10ac3d73ea44caba89cbfc464a00b45` (`lstm_F0_main_core_20261218-2223`) took 75m53s. F1 parent `b1a8caaec8b14c11b5c17a5be8355a4a` (`lstm_F1_main_core_20261219-1952`) took 69m44s. Parent and child means agree to about 1e-17: F0 -0.014512 and F1 -0.012629 (rounded). F0 has 12 features and F1 18; seeds are 42, 43, 44, device is `cuda`, `git_dirty=false` and splits hash begins `b53636f3`.
- Branches before this status edit: `dev` = a9f685f; current work is on `feat/run-names`. All seven fresh-store core reruns used `cda53d3`; the earlier model-specific run commits describe legacy-store runs. `origin/main` = 97729b7 (local `main` is behind). Tags: phase1-complete (ae19c97), phase2-complete (c80280a).
- Tests: 164 pass (2026-12-20; one existing MLflow/SQLAlchemy deprecation warning). Pins: seeds (42, 43, 44), splits hash b53636f3906a, weekly IC schedule = every 5th trading day from 2019-03-29 (239 dates).
- Backups: `data/`; the legacy MLflow store was moved to `~/nuroquant_backups/legacy_store_20261210_1133/` (database sha256 d196b2cb2575da8b9b4828d6cf1e90a5700881f45107cd3a638a4f2a2a8730ef, plus `mlruns/`). Fresh store: `~/nuroquant_backups/fresh_store_20261219/` (database sha256 `3a2f66feb18fe6f390c9ae86eb109e5725e5a06b9990659d3ef776670854c24d`, plus `mlruns/` containing prediction artifacts).
- Environment: Fedora, Python 3.14.10, mlflow 3.17.1, xgboost 3.4.1, RTX 4050 6.1 GB VRAM. No LSTM calendar deadline (logged 2026-10-20).

## Phase 3b checklist (fixed)
**Done**
- [x] 3.0 close-out; 3.1 CPCV; 3.2 fold-wise transformer; 3.3 MLflow harness; weekly IC schedule pinned
- [x] Ridge F0/F1 core runs verified (2026-11-21)
- [x] XGBoost F0/F1 core runs verified (2026-11-30)
- [x] XGBoost F2 transformer code committed (1c568a8, 51bd747)

**R0 Verify the refactor**
- [x] Read the 46a4f3b diff (cpcv, transform, tuning, tracking, runner, runners)
- [x] `python -m pytest -q` green (66 passed)
- [x] Splits hash and seeds unchanged
- [x] Split-18 smoke runs for Ridge F0 and XGBoost F0 match the core runs exactly
- [x] Refactor logged in the Decision Log
- [x] `git status --short` clean after the docs consolidation commit

**R1 XGBoost F2**
- [x] Dry run on splits 0,1
- [x] Core run (legacy parent b4e7c626d1664357b55439dbb12274c6; fresh-store rerun recorded 2026-12-11)
- [x] Verify: 28 FINISHED children, n_features 36, counts_toward_N true, git_dirty false, mean child IC equals the parent metric
- [x] Log result and grid-edge note (legacy store N = 5)
- [x] Back up legacy `mlflow.db` and `mlruns`, record sha256

**R2 Random Forest F0/F1**
- [x] Pre-register grid, fixed parameters, tie rule and budget in the Decision Log (2026-12-04)
- [x] RF tuning in `models/tuning.py` (4 inner purged folds, weekly rank IC, 3 seeds, ties to the simpler config)
- [x] Tuning tests: selection, no-leak, determinism, tie-break, grid pin
- [x] `models/run_rf.py` as a callback on `run_cpcv_experiment`
- [x] Dry run on 2 splits — F0/F1 completed 2026-12-27; pipeline check only
- [x] RF F0 core run, verified in the fresh store
- [x] RF F1 core run, verified in the fresh store (N = 7)
- [x] Results logged 2026-12-11; fresh MLflow store backed up (RF grid-edge selections not in context)

**R3 LSTM F0/F1 — core runs complete**
- [x] **Decisions gate — user decides; Copilot drafts:** all open implementation choices, the frozen grid, fit-count assumptions and equal tier budgets are approved and logged before implementation or runs; no frozen design change without a new trial.
- [x] **Model and runner — Copilot:** model, two-fold tuning and runner implement the logged choices; integrate the existing date-batched windows and the agreed F0/F1 normalization without leakage.
- [x] **Unit tests — Copilot:** tests pass for windows, boundaries and leakage, tuning, early stopping, seeds, tracking and both tiers; use temporary tracking stores.
- [x] **Time one fit — user:** time a representative fit on the RTX 4050 and project all agreed fits and overhead against the ~1 GPU-day cap; record assumptions and measurement.
- [x] **Budget gate — user decides; Copilot drafts:** if the projection is over cap, stop and approve and log any grid reduction as a new trial before implementation or runs, then update and retest the plan; otherwise record that the frozen grid fits the budget. Keep tier budgets identical.
- [x] **Dry run — user:** both tiers complete two splits with finite predictions and expected tracking, split and seed metadata; no dry run counts toward N.
- [x] **Short audit — Copilot reviews; user approves:** check the diff, tests, leakage boundaries, normalization, budget and dry-run tracking; resolve findings before core runs.
- [x] **F0 core — user:** record the core run, 28 splits and its FINISHED children.
- [x] **F1 core — user:** record the core run, 28 splits and its FINISHED children; finished-trial count N = 9.
- [x] **Results — Copilot drafts; user verifies:** log descriptive results and grid-edge selections in the Decision Log and status; back up the fresh MLflow store and prediction artifacts, recording the database checksum.

**R4 Robustness (XGBoost F0/F1, each logged and counted toward N)**
- [x] Parameterize `features/04_sentiment_features.py` (scores file, output suffix); never overwrite primary F1 files
- [x] finbert-tone (F1 only) — completed and logged 2026-12-20 (N = 10)
- [x] Mask NVDA gap months — F1 completed and logged 2026-12-27
- [x] Exclude META — F0/F1 completed and logged 2026-12-27
- [x] `target_ret5_xs` — F0/F1 completed and logged 2026-12-22
- [x] 60-day embargo — F0/F1 completed and logged 2026-12-22
- [ ] `summary_extra` (F1 only) — composition registered; provenance assumption accepted

**R5 Close-out**
- [ ] Extend `models/phase3_qa.py` to RF and LSTM, splits hash, seeds (empty for Ridge) and git_dirty false
- [ ] QA gate passes
- [ ] Path-level IC (average per date across the 7 paths)
- [ ] Export MLflow runs to a tracked CSV in `results/`
- [ ] Full test suite, final MLflow and `data/` backup
- [ ] Sync `docs/PROJECT.md` and `README.md`
- [ ] Phase 3 report in `docs/reports/` (14 sections, "None" where empty)
- [ ] Merge `dev` to `main`, check the README first line, tag `phase3-complete`

## Later
- Phase 4: block bootstrap, HAC Diebold-Mariano with HLN, BH and BY, group SHAP and permutation importance, static GICS sector map (groups >= 3), Ken French factor check for 2019-2023.
- Phase 5: weekly long-short backtest per CPCV path, cost grid, 1-day delay, exposure diagnostics, deflated Sharpe.
- Phase 6: dashboard, about 10% of project time.
- TFT stretch run; thesis, poster, presentation.

## Notes and risks
- 2026-12-27: The `summary_extra` composition is pre-registered and uses the fixed FNSPID `Lsa_summary` column. The summaries extract sentences from scraped article bodies, but post-publication revisions are unverifiable; contemporaneity is an accepted assumption and limitation, not a scoring block. Coverage varies by year and ticker, a confound documented in `docs/DECISIONS.md`.
- The `summary_extra` scorer does not implement `--help`; passing it enters the normal scoring path rather than displaying help.
- 2026-12-27: Random Forest F0/F1 smoke dry runs FINISHED on splits 0 and 1, with two FINISHED children each. F0 parent `61e8de5393c743fbb16b5c6f35b39eda` (`random_forest_F0_dry_smoke_20261227-2200`) had mean split weekly IC +0.016051; F1 parent `acd4969f827247179043145301af278b` (`random_forest_F1_dry_smoke_20261227-2201`) had +0.005907. Both used `counts_toward_N=false`, `git_dirty=false`, commit `ffb138e`, splits hash `b53636f3...`, panel hash `22c1c0f1...`, `target_rank` and 20-day embargo; F0/F1 used 12/18 features. Reported combined runtime was 1m47s. N remains 17. This was a pipeline check, not a result.
- 2026-12-10 audit: the supersedes/canonical workflow was dropped the same day in favour of a fresh MLflow store (see `docs/DECISIONS.md`). Seven fresh-store core reruns, including RF F0/F1, were verified on 2026-12-11.
- The model panel has 30 tickers on each of 1,193 model dates, finite model inputs and exact 5-day return/rank alignment. The six source files match the Phase 2 snapshot. This is input QA, not a new model run or evidence of predictive performance.
- One negative audit test opened the default MLflow store before the clean-tree guard stopped it. No run was created; whether opening the store caused any SQLite writes was not checked. Subsequent tests use temporary stores.
- XGBoost chose 300 trees (grid edge) in 27 of 28 F0 splits and 22 of 28 F1 splits. Grid unchanged; widening is a new logged trial.
- XGBoost F2 chose 300 trees in 19 of 28 splits; mean split weekly IC was -0.006934 (descriptive only; no H2 test here). Grid unchanged.
- LSTM grid selections from printed split lines: F0 hidden 32/64 = 18/10, layers 1/2 = 12/16, dropout 0.2/0.4 = 11/17, smallest/largest config = 4/1; F1 hidden 32/64 = 11/17, layers 1/2 = 11/17, dropout 0.2/0.4 = 16/12, smallest/largest config = 7/5. Grid unchanged; widening requires a new logged trial.
- Sentiment feature outputs now refuse to overwrite existing files, including on default runs. Alternate scores require `--output-suffix`; `--scores-file` selects the input. No real-data run was made for this change.
- The primary and tone score files each have 141,667 unique `news_id`s, no null IDs or score NaNs, and identical ID sets (checked 2026-12-20).
- `features/06_targets_panel.py` can read suffixed sentiment features and write a separate panel; `models/run_xgb.py` accepts `--panel-path`. The runner hashes the exact panel supplied. These paths were covered with synthetic data before the tone panel and its XGBoost robustness run were produced.
- FinBERT-tone F1 robustness parent `98a81635951f420ab86c5f077e686cfb` FINISHED on 2026-12-20 (run name `xgboost_F1_tone_robustness_20261220-2303`); mean split weekly IC -0.004421, 13/28 splits positive. Parent equals child average; 300 trees selected in 21/28 splits (primary F1: 22/28). Run used 28 splits, 18 features, seeds 42/43/44, `git_dirty=false`, and run commit `3d0f72d`. Tone panel SHA-256 `68fdcc5265d899824065b925ff567b4f132163165e7f694a188d2f6ade17bdef`; primary panel hash starts `22c1c0f1`. Runtime 5m28s. Descriptive only; formal same-sign/overlapping-CI comparison is Phase 4.
- 2026-12-22: four R4 target and embargo trials completed (N = 14). Mean split weekly IC: target F0 +0.012217, F1 +0.005888; embargo60 F0 +0.001653, F1 -0.004888. Each had 28 FINISHED children and parent mean equaled child mean to floating-point precision; 300 trees were selected in 23, 20, 26 and 20 splits respectively. All used commit `9a2df290568cb52c71c7d0e7895f0ffc6fe8cd0a`, `counts_toward_N=true`, `git_dirty=false`, and panel hash `22c1c0f1...`. Target splits hash starts `b53636f3`; embargo splits hash is `69eec147bb8d5fdd5010cf1c16d0197d0d2395948c43ff6e15adfa1e4c859420`. Parent IDs and full details are in `docs/DECISIONS.md`. Descriptive only; formal comparison remains for Phase 4.
- 2026-12-27: three R4 trials completed (N = 17). Mean split weekly IC and positive splits: `no_meta` F0 +0.006812 (17/28), F1 -0.003433 (12/28); `nvda_gap` F1 -0.002771 (12/28). The 300-tree grid edge was selected in 26, 22 and 21 splits respectively. Each parent FINISHED with 28 FINISHED children, `counts_toward_N=true`, `git_dirty=false`, and a parent mean equal to the child mean to floating-point precision; splits hash begins `b53636f3`. The `no_meta` runs used commit `059edbf`; `nvda_gap` used `53aa136`, with `allow_nan_sentiment=True` and 232 NVDA model rows masked. The first `nvda_gap` attempt was rejected by the validator before training; no run was recorded. Commit `53aa136` fixed the runner opt-in without changing the registered mask. Parent IDs and panel hashes are in `docs/DECISIONS.md`. Descriptive only; formal comparison remains for Phase 4.
- Low power (short, regime-specific sample): a null H1 is plausible and is reported as a finding. Simulated minimum detectable IC gain at 80% power: about 0.015-0.032.
- FinBERT validation macro F1 0.516 is below the ~0.65 target; the finbert-tone run (R4) helps separate weak sentiment from weak signal.
- Phase 3 report: d_unrate_21 clips on about 125 dates when 2020 is held out (21 when in training); read H2 with this in mind. MLflow prints a harmless SQLAlchemy deprecation warning.
- Agent-written code: 46a4f3b had one runner bug (fixed in 0503311). Read agent diffs and run tests before any core run.
- Open: static sector map and Ken French check (Phase 4); optional slimming of `requirements.txt`.
