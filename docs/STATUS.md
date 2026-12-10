# STATUS

Last updated: 2026-12-10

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
- Next action: rerun the seven core trials into the fresh MLflow store (legacy store archived 2026-12-10), verifying each from MLflow; see the 2026-12-10 plan-change entry in `docs/DECISIONS.md`.
- As of 2026-12-04, trial counter N = 5 (Ridge F0/F1, XGBoost F0/F1/F2). Parents: 8054a55e618243589403b90f947af2ae, 34814df7be4449919f7043cfaae61043, 1189c981849d4e3d9afaccfb7c41dd69, dd5d972181c0482b99a5f329229fbd4b, b4e7c626d1664357b55439dbb12274c6. Later RF reference runs are recorded in the Decision Log; the current tracker N was not checked in this audit.
- Mean split weekly IC (descriptive only): Ridge F0 -0.019, Ridge F1 -0.018, XGBoost F0 +0.005, XGBoost F1 -0.004, XGBoost F2 -0.006934.
- Code on `dev`: 0503311 (weekly coverage fix), 46a4f3b (shared runner refactor, agent-written, verified 2026-12-03), 51bd747 (XGBoost F2 per-fold macro transformer). Core runs: Ridge 9fd7e04, XGBoost F0/F1 36de277, XGBoost F2 db15f57. `main` = 97729b7. Tags: phase1-complete (ae19c97), phase2-complete (c80280a).
- Tests: 103 pass (2026-12-10; one MLflow/SQLAlchemy deprecation warning). Pins: seeds (42, 43, 44), splits hash b53636f3906a, weekly IC schedule = every 5th trading day from 2019-03-29 (239 dates).
- Backups: `data/`; MLflow store backed up 2026-12-04 to `~/nuroquant_backups` (`mlflow_20261204_1453.db` sha256 9bc0ce6d6ba136a45a30ec44057e0addff0b91f2e25fe96d880c5c7e2cdb86dd; `mlruns_20261204_1453.tar.gz` sha256 e729581d2943e7996e06e56f46590981f2d49bbc086454bd15e0a19d2d99801e).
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
- [x] Core run (parent b4e7c626d1664357b55439dbb12274c6)
- [x] Verify: 28 FINISHED children, n_features 36, counts_toward_N true, git_dirty false, mean child IC equals the parent metric
- [x] Log result and grid-edge note (N = 5)
- [x] Back up `mlflow.db` and `mlruns`, record sha256

**R2 Random Forest F0/F1**
- [x] Pre-register grid, fixed parameters, tie rule and budget in the Decision Log (2026-12-04)
- [x] RF tuning in `models/tuning.py` (4 inner purged folds, weekly rank IC, 3 seeds, ties to the simpler config)
- [x] Tuning tests: selection, no-leak, determinism, tie-break, grid pin
- [x] `models/run_rf.py` as a callback on `run_cpcv_experiment`
- [ ] Dry run on 2 splits
- [ ] RF F0 core run, verified
- [ ] RF F1 core run, verified (N = 7)
- [ ] Log results and any grid-edge note, back up MLflow

**R3 LSTM F0/F1**
- [ ] Time one fit on the RTX 4050 and project the cost against the ~1 GPU-day cap
- [ ] Pre-register grid, budget and any reduction
- [ ] Decide and log where dropout goes (1-layer `nn.LSTM` ignores it)
- [ ] Date-batched windows with the fold-wise transformer
- [ ] Window tests: no NaN, nothing needed before 2019-03-04, no test-date leakage
- [ ] LSTM tuning (2 inner folds) and `models/run_lstm.py`
- [ ] Dry run on 2 splits
- [ ] LSTM F0 core run, verified
- [ ] LSTM F1 core run, verified (N = 9)
- [ ] Log results, back up MLflow

**R4 Robustness (XGBoost F0/F1, each logged and counted toward N)**
- [ ] Parameterize `features/04_sentiment_features.py` (scores file, output suffix); never overwrite primary F1 files
- [ ] finbert-tone (F1 only)
- [ ] Mask NVDA gap months
- [ ] Exclude META
- [ ] `target_ret5_xs`
- [ ] 60-day embargo
- [ ] `summary_extra` (F1 only)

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
- 2026-12-10 audit: the supersedes/canonical workflow was dropped the same day in favour of a fresh MLflow store (see `docs/DECISIONS.md`). The checklist is the 2026-12-04 snapshot; the newer Decision Log records RF F0/F1 reference runs.
- The model panel has 30 tickers on each of 1,193 model dates, finite model inputs and exact 5-day return/rank alignment. The six source files match the Phase 2 snapshot. This is input QA, not a new model run or evidence of predictive performance.
- One negative audit test opened the default MLflow store before the clean-tree guard stopped it. No run was created; whether opening the store caused any SQLite writes was not checked. Subsequent tests use temporary stores.
- XGBoost chose 300 trees (grid edge) in 27 of 28 F0 splits and 22 of 28 F1 splits. Grid unchanged; widening is a new logged trial.
- XGBoost F2 chose 300 trees in 19 of 28 splits; mean split weekly IC was -0.006934 (descriptive only; no H2 test here). Grid unchanged.
- Low power (short, regime-specific sample): a null H1 is plausible and is reported as a finding. Simulated minimum detectable IC gain at 80% power: about 0.015-0.032.
- FinBERT validation macro F1 0.516 is below the ~0.65 target; the finbert-tone run (R4) helps separate weak sentiment from weak signal.
- Phase 3 report: d_unrate_21 clips on about 125 dates when 2020 is held out (21 when in training); read H2 with this in mind. MLflow prints a harmless SQLAlchemy deprecation warning.
- Agent-written code: 46a4f3b had one runner bug (fixed in 0503311). Read agent diffs and run tests before any core run.
- Open: static sector map and Ken French check (Phase 4); optional slimming of `requirements.txt`.
