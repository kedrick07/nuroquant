# NuroQuant — Phase 2 Progress Report (Feature Engineering and Sentiment Validation)

## 0. Report Header
| Field | Value |
|---|---|
| Phase | 2 — Feature engineering (technical, FinBERT sentiment, macro), targets, panel, FinBERT validation |
| Report date | 2026-10-20 |
| Phase period | 2026-10-14 (Phase 1 closed, Phase 2 started) to 2026-10-20 (QA gate 24/24) |
| Author | Kedrick Selvanesan |
| Git reference | branch `dev`, closing commit `c80280a` (merge of the final README and docs commits); tag `phase2-complete` on `c80280a`; merged into `main` via PR #1 (`97729b7`, 2026-10-26) |
| Status | Complete with one documented exception (FinBERT validation F1 below target; fallback rule satisfied) |
| Gate result | Phase 2 QA (`07_phase2_qa.py`): 24/24 checks passed. Before the acceptance rule was written into check 24 the run showed 23/24 (FinBERT macro F1 0.516 vs target ~0.65). |

> Record as of 2026-10-20. Updates after close:
> - Tag `phase2-complete` is on `c80280a`.
> - `data/` was backed up outside git on 2026-10-26.
> - `requirements.txt` was added (`d728b05`) and verified in a clean venv on 2026-10-26.
> - `dev` was merged into `main` via PR #1 (`97729b7`) on 2026-10-26.

## 1. Executive Summary
Phase 2 was meant to turn the Phase 1 data into leakage-safe model inputs: technical (F0), sentiment (F1) and macro (F2) features, three targets, one combined panel, and a check that FinBERT sentiment is usable. It delivered all of that. The panel has 36,510 rows (30 tickers x 1,217 dates, 2019-03-04 to 2023-12-29), of which 35,790 rows (1,193 dates, 2019-03-29 to 2023-12-21) are model rows, about 239 non-overlapping weekly cross-sections. FinBERT (ProsusAI/finbert) scored all 141,667 articles; on 200 hand-labeled headlines its macro F1 is 0.516 (95% bootstrap CI 0.44-0.59), below the ~0.65 target, so per protocol a second scorer (yiyanghkust/finbert-tone, F1 0.581 on the same labels) was scored on all articles as a robustness variant.

The one thing Phase 3 must know: ProsusAI/finbert stays the primary scorer but under-calls positive headlines (44 of 67 hand-labeled positives scored neutral), and the simulated power is modest (80% power needs a true F1-F0 IC gain of about 0.015-0.032), so a null H1 is plausible and a finbert-tone robustness run is needed to interpret it.

Headline numbers:
- Features: 12 technical (F0), 6 sentiment (F1), 10 raw macro signals plus 8 pre-specified interactions (F2, interactions built in Phase 3).
- Targets: `target_ret5`, `target_rank` (primary), `target_ret5_xs` (robustness only).
- Panel: 36,510 rows, 24 columns; 35,790 model rows; 19 LSTM pre-window dates (2019-03-04 to 2019-03-28).
- FinBERT: 141,667 texts scored in 27 s on the local GPU, 0 truncated; finbert-tone also 141,667 texts in 27 s.
- Validation: 200 hand labels (101 neutral, 67 positive, 32 negative; 68 off-topic). FinBERT macro F1 0.516, accuracy 0.545, kappa 0.230.
- QA: 24/24. Power simulation: minimum detectable IC gain about 0.015-0.032.

## 2. Objectives vs Outcomes
| # | Planned objective | Outcome | Evidence (file, check, commit) | Status |
|---|---|---|---|---|
| 1 | `features/config.py` with a computed `FIRST_MODEL_DATE` | `FIRST_MODEL_DATE` = 2019-03-29 (61st trading day); `FIRST_LSTM_INPUT_DATE` = 2019-03-04 | `features/config.py`, `results/phase2_snapshot.json` | Done |
| 2 | F0 technical features (12), rank-normalized, no look-ahead | 12 features; max pairwise corr 0.945 (below the 0.95 prune rule), all kept; look-ahead test passed on 8 random dates | `03_f0_technical.py`, `f0_raw/f0_ranked.parquet` | Done |
| 3 | FinBERT scoring, run once and cached | 141,667 texts, pinned revision `0bc2ac10...`, fp16, 0 truncated; fp16 vs fp32 max score diff 0.0058, argmax agreement 100% on 500 texts | `01_finbert_score.py`, `01b_finbert_sanity.py`, `results/finbert_run.json` | Done |
| 4 | Validate FinBERT on 200 hand-labeled headlines (macro F1 >= ~0.65, else queue a second scorer) | Hand-labeled by the author; macro F1 0.516 (CI 0.44-0.59), target not met; second scorer finbert-tone (F1 0.581) scored on all articles | `results/labels/headline_sample_human.csv`, `10_finbert_f1_ci.py`, `11_compare_scorers.py`, `12_score_finbert_tone.py` | Done with exception |
| 5 | Six sentiment features with correct no-news handling | Built; has_news rate 81.4%; 0 mismatches vs `news_daily_coverage.csv` (37,740 rows); NVDA gap months have has_news = 0; look-ahead test passed (6 dates) | `04_sentiment_features.py`, `f1_sent_*.parquet` | Done |
| 6 | Macro features from the full macro file plus the 8-interaction recipe | 10 raw stationary signals saved; recipe in `macro_recipe.json`; UNRATE release-lag check passed; look-ahead test passed (6 dates) | `05_macro_features.py`, `f2_macro_raw.parquet` | Done |
| 7 | Three targets and one combined panel | 35,790 model rows over 1,193 dates; label alignment test passed (6 random rows); `target_rank` spans -0.4833 to +0.4833 | `06_targets_panel.py`, `panel_phase2.parquet` | Done |
| 8 | Power simulation before modeling | 80% power needs an IC gain of about 0.015-0.032 (rho 0.7-0.9, alpha 0.05-0.01) | `08_power_sim.py`, `results/power_simulation.csv` | Done |
| 9 | One QA gate for the phase | 24 checks, 24 pass | `07_phase2_qa.py` | Done |
| 10 | Docs, README and Decision Log updated | Root README (43,547 B), `docs/` folder (9 files), Decision Log with all Phase 2 entries | commits `c853f35`, `ed7aa62`, `78b6a0e` | Done |
| 11 | Data backup, merge `dev` to `main`, tag `phase2-complete` | Tag on `c80280a`; `data/` backed up and `dev` merged to `main` on 2026-10-26 | PR #1 (`97729b7`) | Done (after close) |

## 3. Deliverables Inventory
| Path | Contents / size | Used by next phase? | Git-tracked? | Backup location |
|---|---|---|---|---|
| `data/features/panel_phase2.parquet` | 36,510 rows x 24 columns: `date`, `ticker`, 12 F0, 6 F1, 3 targets, `model_row` | Yes (main training input) | No (`data/` ignored) | Backed up outside git (2026-10-26) |
| `data/features/f0_raw.parquet`, `f0_ranked.parquet` | 36,510 rows x 14 columns (keys + 12 features), raw and rank-normalized | Yes (raw `vol20`, `beta60` for interactions) | No | Backed up outside git (2026-10-26) |
| `data/features/f1_sent_raw.parquet`, `f1_sent_ranked.parquet` | 36,510 rows; 6 sentiment features (+ `z_undefined` in raw only) | Yes | No | Backed up outside git (2026-10-26) |
| `data/features/f2_macro_raw.parquet` | 1,217 dates x 10 raw stationary macro signals | Yes (fold-wise transformer) | No | Backed up outside git (2026-10-26) |
| `data/features/finbert_scores.parquet` | 141,667 rows: `news_id`, `p_pos`, `p_neg`, `p_neu`, `score` (ProsusAI/finbert) | Yes | No | Backed up outside git (2026-10-26) |
| `data/features/finbert_tone_scores.parquet` | Same schema (yiyanghkust/finbert-tone) | Yes (robustness variant) | No | Backed up outside git (2026-10-26) |
| `features/*.py` (00-12 and `config.py`) | 15 files, about 39 KB total | Yes (re-run reference) | Yes | GitHub (`dev`) |
| `results/phase2_snapshot.json`, `phase2_snapshot_2026-10-15.json` | Data checksums, package versions (Python 3.14.8 and 3.12.9) | Yes | Yes | GitHub |
| `results/finbert_revision.txt`, `finbert_run.json`, `finbert_tone_revision.txt`, `finbert_tone_run.json` | Pinned revisions and run metadata | Yes | Yes | GitHub |
| `results/macro_recipe.json` | 10 macro features, 8 interaction pairs, scaling rule | Yes | Yes | GitHub |
| `results/power_simulation.csv` | Power grid (rho x IC gain x alpha) | Reference | Yes | GitHub |
| `results/labels/headline_sample.csv`, `headline_sample_human.csv` | 200 hand-labeled headlines (`label`, `relevant`); frozen copy | Reference (validation evidence) | Yes | GitHub |
| `README.md` (root) | 43,547 B; scope reference with section 2.4.1 | Yes | Yes | GitHub |
| `docs/` | AGENTS, BACKLOG, BRAND, CONTEXT (20,535 B), DECISION_LOG (15,236 B), DESIGN, PLAN, SESSIONS, SETUP | Yes | Yes | GitHub |

**Risk:** every data file is git-ignored. `data/` was backed up outside git on 2026-10-26; nothing in `data/features/` can be rebuilt quickly except by re-running scripts 01-12.

## 4. Scope and Design Changes
| Date | Change | From -> To | Reason | Impact on later phases | Logged in |
|---|---|---|---|---|---|
| 2026-10-15 | Weekly cross-section count | ~245 -> ~239 (1,193 model dates) | Counted from the real panel | Power simulation and docs use 239 | DECISION_LOG, README 2.1.3 |
| 2026-10-15 | WTI macro feature | 20-day return -> 20-day dollar change | WTI was negative on 2020-04-20; percent returns are meaningless | One feature changes; clip |z| at 5 in fold transformer | DECISION_LOG, README 2.4 |
| 2026-10-15 | Macro scaling | z-score in features -> raw macro saved, z-score and interactions built fold-wise in Phase 3 | Interaction products need fold-fitted scaling; avoids leakage | Phase 3 needs a shared fold transformer | DECISION_LOG, `macro_recipe.json` |
| 2026-10-15 | Sentiment build details | unspecified -> news-day-only 60d z-score (min 5 obs, std floor 0.10); sent_mean ranked among stocks with news (no-news = 0) | Avoid a fake signal from zeros and ties | None beyond documented convention | DECISION_LOG |
| 2026-10-15 | LSTM input window | unspecified -> features computed from 2019-03-04 (19 days before `FIRST_MODEL_DATE`), `model_row = False` there | 20-day lookback needs inputs before the first model date | LSTM windows must not need rows before 2019-03-04 | DECISION_LOG |
| 2026-10-15 | `target_ret5_xs` | "vol-scaled" -> demeaned / (vol20 x sqrt(5)), clipped at +/-5 for the robustness run only | Tails reach -12.3 and +18.9 | Robustness run only | DECISION_LOG |
| 2026-10-15 | Minimum detectable IC gain | ~0.02-0.034 (estimate) -> 0.015-0.032 (simulated) | Power simulation | A null H1 is plausible | DECISION_LOG |
| 2026-10-19 | Docs layout | files in root -> `docs/` folder (CONTEXT, DECISION_LOG moved) | Project organisation | Paths in docs updated | DECISION_LOG, SESSIONS |
| 2026-10-20 | Validation labels | LLM-assisted labels considered -> hand labels only | Protocol requires hand labels; LLM labels were not committed | None | DECISION_LOG |
| 2026-10-20 | Second scorer | none -> yiyanghkust/finbert-tone as robustness variant | FinBERT F1 below target; protocol fallback | Adds XGBoost F0/F1 robustness run; counts toward N | DECISION_LOG |
| 2026-10-20 | QA check 24 | F1 >= 0.65 -> F1 >= 0.65 OR second scorer queued | Matches the written acceptance rule from the Phase 1 hand-off | None | DECISION_LOG |
| 2026-10-20 | LSTM fallback deadline | unset -> no calendar deadline; any drop decision logged before Phase 4 results are viewed | Author will complete the LSTM; keep the rule unambiguous | Fallback cannot be triggered after seeing results | DECISION_LOG |
| 2026-10-20 | Environment | Python 3.12.9 -> 3.14.8 (Fedora); package versions unchanged | Machine/OS change | Pin `requirements.txt` in Phase 3 | DECISION_LOG, AGENTS |

## 5. Errors, Bugs and Debugging Record
| ID | Date | Symptom | Root cause | Fix | How it was verified | Prevention / lesson | Affects later phases? |
|---|---|---|---|---|---|---|---|
| P2-E1 | 2026-10-15 | `--limit 2000` flag ignored; all 141,667 texts scored | Script had no argument parser | None needed (full run was the intended run) | Output cache had 141,667 rows | Scripts that write caches should reject unknown arguments | No |
| P2-E2 | 2026-10-15 | Coverage cross-check skipped | Coverage file's date column is `trading_day`, not `date` | Read `trading_day` | 37,740 rows compared, 0 mismatches | Check column names before guessing | No |
| P2-E3 | 2026-10-19 | Root README on `dev` was the old version; BACKLOG and SESSIONS said it was replaced | Copilot edit lacked the attached file and changed 3 lines only | Regenerated the README and applied an exact-match patch script | Diff stat 28 insertions / 15 deletions matched the replacement list; size 43,547 B on GitHub | Verify delegated edits by diff and size, not by the commit message | No |
| P2-E4 | 2026-10-19 | Broken relative links in docs after moving CONTEXT.md and DECISION_LOG.MD into `docs/` | Old paths (`../CONTEXT.md`) | Path-fix commits (`00c8858`, `29ab118`) | Link scan; docs read back from GitHub | Fix paths in the same commit as a move | No |
| P2-E5 | 2026-10-20 | `docs/README.md` removed, so setup and run steps were lost | Intentional removal (root README is the README) but its content existed nowhere else | Added `docs/SETUP.md` | Run order and setup now in SETUP.md | Move content before deleting a file | No |
| P2-E6 | 2026-10-20 | `ValueError: Unrecognized model in yiyanghkust/finbert-tone` (no `model_type`) | The repo's `config.json` lacks `model_type`; transformers 5.19 will not infer it | Load with `BertForSequenceClassification` and `BertTokenizerFast` explicitly | F1 0.581 in the pipeline comparison and 0.581 again in the fp16 scoring run | Fall back to explicit model classes for old hub repos | Yes (alt-sentiment feature build uses the same loader) |
| P2-E7 | 2026-10-20 | Duplicate 2026-10-20 entries in the Decision Log (second scorer, environment) | The same entries were pasted twice across two commits | Removed the two duplicates (`25ac6da`) | Patch read back; later push matched size byte for byte | Append once, then re-read the tail | No |
| P2-E8 | 2026-10-20 | `git push` rejected (non-fast-forward) | Remote `dev` had my docs push; local `dev` had the README commit | `git pull --no-edit` (merge), push | Merge commit `c80280a`; README 43,547 B and docs sizes verified on GitHub | Pull before committing when docs were updated remotely | No |
| P2-E9 | 2026-10-20 | QA 23/24 (FinBERT macro F1 0.516) | Genuine validation shortfall, not a bug | Applied the written fallback (second scorer) and encoded the acceptance rule in check 24 | QA 24/24 with F1 still printed | Keep the F1 printed so the shortfall stays visible | Yes (interpretation of H1) |

## 6. Data and Model Quality
**Validation checks run**
- Phase 2 QA gate: 24/24. It covers: 30 tickers match the universe file; unique (date, ticker) keys; 30 stocks every date; exact panel columns (no raw count features); no NaN in F0/F1; macro covers panel dates; macro has the WTI dollar change and no WTI return; model rows start at `FIRST_MODEL_DATE` and end 5 days before the sample end; all model labels present; only the last 5 days excluded; 19 LSTM pre-window dates; F0 and F1 ranks centered per date; ranked features within [-0.5, 0.5]; `has_news` binary; NVDA gap months have `has_news = 0`; warm-up ends before 2019-01-02 with the same 30 tickers; no warm-up date in the panel; panel starts at `FIRST_LSTM_INPUT_DATE`; data files match snapshot checksums; FinBERT cache complete with revision logged; FinBERT F1 acceptance rule.
- Exceptions: none in the QA gate. The FinBERT F1 shortfall is documented below.

**FinBERT validation (200 hand labels)**
- ProsusAI/finbert: macro F1 0.516 (95% bootstrap CI 0.44-0.59), accuracy 0.545, kappa 0.230; FNSPID F1 0.418, NYT F1 0.525; relevant-only F1 0.518; Spearman (score, label) 0.449.
- Confusion matrix (rows = hand label, columns = FinBERT): negative 19 / 12 / 1 (negative / neutral / positive); neutral 16 / 70 / 15; positive 3 / 44 / 20. Positive recall is 0.30.
- Second scorer comparison on the same labels: finbert-tone F1 0.581 (Spearman 0.564); distilroberta F1 0.502 (Spearman 0.460). finbert-tone was selected by validation labels only, not IC or returns; its F1 is optimistic because it was selected on the same labels.
- Class shares over all articles: ProsusAI 65.2% neutral / 19.3% positive / 15.5% negative (mean score +0.054); finbert-tone 56.5% / 30.5% / 13.0% (mean +0.173).

**Documented anomalies and handling**
- NYT scores are more negative than FNSPID (mean -0.33 vs +0.06; 50.4% vs 14.9% classed negative). META is 63% NYT. Handled by the per-ticker 60-day z-score and the META-excluded robustness run.
- 34% of the sampled headlines are off-topic (68 of 200): market wrap-ups, ETF flows, sector-update lists, other companies. Reported as a limitation; F1 on relevant headlines only is unchanged (0.518).
- Target tails are real events: QCOM April 2019 (Apple settlement, +51.7% over 5 days), META February and October 2022, NEE September 2023 (-22.7%). `target_ret5_xs` spans -12.3 to +18.9 and is clipped at +/-5 for the robustness run only.
- Macro outliers: WTI dollar change -56.5 on 2020-04-20 and +68.8 on 2020-05-18; UNRATE change +10.4 (April 2020). Handled by clipping |z| at 5 inside training folds.
- NVDA has 11 gap months with no news; they are price-only (`has_news = 0`).

**Leakage and look-ahead controls**
| Control | Test that proves it |
|---|---|
| F0, F1, F2 at date t use only data up to t | Truncation tests: features recomputed on data up to a random date T match the full-data values (F0 8 dates, F1 6, F2 6) |
| Warm-up prices and macro used only for rolling windows | QA: no warm-up date in the panel; targets built from the main price file only |
| Labels aligned to the correct t+5 close | Independent check of 6 random rows against the raw price file |
| FNSPID t+1 and NYT 16:00 ET alignment unchanged | `has_news` matches `news_daily_coverage.csv` on 37,740 rows (0 mismatches) |
| Macro release lags | UNRATE check: 4.4 on 2020-05-07, 14.8 on 2020-05-08 |
| Data unchanged since the snapshot | QA checksum check against `results/phase2_snapshot.json` |
| Scalers fit inside training folds | Not testable in Phase 2 (macro saved raw); required Phase 3 acceptance test |

## 7. Known Limitations and Risks Carried Forward
| # | Limitation / risk | Severity (L/M/H) | Which later result it affects | Mitigation |
|---|---|---|---|---|
| 1 | FinBERT validation macro F1 0.516, below target; positive headlines under-called | H | H1 interpretation | finbert-tone robustness run; state the caveat in the thesis |
| 2 | Short, regime-specific sample (~239 weekly cross-sections); 80% power needs an IC gain of 0.015-0.032 | H | H1/H2 power | Report null results as findings |
| 3 | 34% of sampled headlines are off-topic | M | Sentiment signal quality | Limitation in thesis; relevant-only F1 reported |
| 4 | News is 98.2% FNSPID headlines | M | Claim scope | Say "headline sentiment from FNSPID" |
| 5 | Source mix confound (NYT more negative; META 63% NYT) | M | META features | Per-ticker z-score; META-excluded run |
| 6 | Single labeler, no kappa between humans | M | Validation reliability | Document; extension rule was pre-declared (not triggered) |
| 7 | Second scorer chosen on the same 200 labels | L | Robustness F1 optimism | Report as optimistic |
| 8 | Macro is identical across stocks on a date; only interactions can rank | M | H2 | H2 flagged as likely null |
| 9 | Survivorship and universe selection (from Phase 1) | M | Backtest returns | Claim scope |
| 10 | LSTM pre-window rows have partial 60-day sentiment history | L | LSTM inputs | `model_row = False` there; documented |
| 11 | No calendar deadline for the LSTM fallback | L | H1 rule | Decision rule logged; drop decision before Phase 4 results |
| 12 | Data files git-ignored; backup not confirmed | M | Everything | Back up before merge |
| 13 | Environment changed (Python 3.14.8) | L | Reproducibility | Same package versions; snapshots kept |

## 8. Open Decisions and Blockers
| Decision / blocker | Owner | Needed by (phase / date) | Recommended option | Status after close |
|---|---|---|---|---|
| Back up `data/` outside git | Author | Before merging to `main` | External drive or cloud folder | Done 2026-10-26 |
| Merge `dev` into `main` and tag `phase2-complete` | Author | Phase 2 close | Merge, verify README first line, push tags | Done (tag `c80280a`; PR #1 `97729b7`) |
| `requirements.txt` with pinned versions | Author | Start of Phase 3 | Pin the versions in `results/phase2_snapshot.json` | Done (`d728b05`, verified 2026-10-26) |
| Parameterize `04_sentiment_features.py` (scores file, output suffix) for the finbert-tone variant | Author | Phase 3 robustness | New output files; never overwrite the primary F1 files | Open (Phase 3 R4) |
| Static GICS sector map (groups >= 3) | Author | Phase 4 | One snapshot date | Open |
| Ken French factor data covers 2019-2023 and aligns to the calendar | Author | Phase 4 | Check early | Open |
| Whether to keep the LSTM or drop it | Author | Before any Phase 4 significance results are viewed | Keep (logged decision) | Keep; LSTM F0/F1 committed |

## 9. Hand-off Notes for the Next Phase
**Inputs ready**
- `data/features/panel_phase2.parquet` (24 columns). Keys: `date`, `ticker`. F0 (rank-normalized): `ret_1`, `ret_5`, `ret_10`, `ret_20`, `ret_60`, `sma20_ratio`, `sma50_ratio`, `macd_norm`, `rsi14`, `vol20`, `logvol_ratio`, `beta60`. F1: `sent_mean`, `sent_ewm5`, `sent_mom`, `abn_count`, `days_since_news`, `has_news`. Targets: `target_ret5`, `target_rank`, `target_ret5_xs`. Flag: `model_row` (True for 35,790 rows).
- `data/features/f2_macro_raw.parquet`: `date` plus `d_vix_5`, `d_dgs10_5`, `slope`, `d_slope_5`, `d_baa10y_20`, `wti_chg_20`, `usd_ret_20`, `d_cpi_21`, `d_unrate_21`, `d_fedfunds_21` (raw, unscaled).
- `results/macro_recipe.json`: interactions = {`d_vix_5`, `d_dgs10_5`, `d_baa10y_20`, `wti_chg_20`} x {`beta60`, `vol20`} (stock side rank-normalized); scaling rule: fit z-score on the training fold, clip |z| at 5, then multiply.
- `data/features/finbert_tone_scores.parquet` and `finbert_scores.parquet`: `news_id`, `p_pos`, `p_neg`, `p_neu`, `score` (= `p_pos` - `p_neg`).

**Constants and conventions**
- Import paths and dates from `features/config.py`: `FIRST_MODEL_DATE` = 2019-03-29, `FIRST_LSTM_INPUT_DATE` = 2019-03-04, `LSTM_LOOKBACK` = 20. Never hard-code dates.
- Train and evaluate only on `model_row == True`; LSTM windows may read earlier rows back to 2019-03-04.
- Primary target `target_rank`; primary metric weekly rank IC on non-overlapping 5-day cross-sections.
- Primary scorer ProsusAI/finbert; finbert-tone is a robustness variant only.

**Do-not-do list**
- Do not use raw article counts; do not apply log or percent transforms to WTI; do not use warm-up files for labels or evaluation.
- Do not scale macro or build interactions outside a training fold.
- Do not re-run `features/02_make_label_sample.py` (it overwrites the labels) or edit `results/labels/headline_sample_human.csv`.
- Do not overwrite the primary `f1_*` files when building the finbert-tone features.
- Do not change the frozen design without logging a new trial; log the LSTM drop decision before viewing Phase 4 results.
- Pull before editing docs; check the first line of the root README after any merge.

**Suggested task order for Phase 3**
1. `requirements.txt` with pinned versions.
2. CPCV splitter (N=8, k=2, purge 5, embargo 20) with a label-window overlap unit test.
3. Fold-wise transformer: macro z-score on training folds, clip |z| at 5, 8 interactions (used by XGBoost and LSTM alike).
4. MLflow setup: SQLite backend, tags `trial_id`, `trial_family`, `counts_toward_N`; log git hash and data checksums.
5. Ridge F0/F1, then XGBoost F0/F1/F2, Random Forest F0/F1, LSTM F0/F1; same splits and seeds for every run.
6. Alt-sentiment features (finbert-tone) and the XGBoost robustness runs.
7. Milestone CSV export of the MLflow runs to `results/`.

**Acceptance checks for Phase 3**
- No training label window overlaps a test date (unit test).
- Identical splits and seeds across models and tiers; every run has a `trial_id`.
- Transformer statistics are fit on training folds only (test with a shifted-fold check).
- LSTM windows contain no NaN; no window needs rows before 2019-03-04.
- Weekly rank IC computed on non-overlapping cross-sections, averaged per date across the 7 paths before testing.
- Runs exported to a tracked CSV in `results/`.

## 10. Reproducibility
- **Environment:** Python 3.12.9 for the 2026-10-14 to 2026-10-15 build; Python 3.14.8 (Fedora) from 2026-10-20. Packages (identical in both snapshots): torch 2.14.1+cu130, transformers 5.19.0, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1, xgboost 3.4.1, mlflow 3.17.1. GPU: NVIDIA RTX 4050 Laptop, 6.1 GB VRAM.
- **Commands (repo root, in order):** `python features/00_snapshot.py`; `01_finbert_score.py` (once; refuses to overwrite); `01b_finbert_sanity.py`; `02_make_label_sample.py` (not after labeling); `03_f0_technical.py`; `04_sentiment_features.py`; `05_macro_features.py`; `06_targets_panel.py`; `07_phase2_qa.py`; `08_power_sim.py`; `09_label_headlines.py`; `10_finbert_f1_ci.py`; `11_compare_scorers.py`; `12_score_finbert_tone.py`. Details in `docs/SETUP.md`.
- **Seeds and pins:** label sample drawn with random_state 42 (shuffled with 7); power simulation seed 7; F1 bootstrap seed 42 (5,000 resamples); look-ahead tests use seeds 0 (F0), 1 (F1), 2 (F2) and 3 (labels). ProsusAI/finbert revision `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`; finbert-tone revision `4921590d3c0c3832c0efea24c8381ce0bda7844b`; distilroberta revision `ae0eab9a` (8 characters recorded).
- **Data checksums (sha256, first 12 characters):** `ohlcv_daily.csv` f7394c8da7e4; `ohlcv_warmup.csv` 418574f039d8; `fred_daily_full.csv` 49221fa15d4f; `news_final30.parquet` 441e773db0af; `news_daily_coverage.csv` 08402f10599e; `final_30_tickers_v2.csv` b29b4b5e1c9f. Full values in `results/phase2_snapshot.json`.
- **Re-run time and cost:** FinBERT scoring 27 s per scorer on the local GPU; no paid services. Feature script and labeling times were not recorded.

## 11. Timeline and Effort
| Date | Milestone / commit | Notes |
|---|---|---|
| 2026-10-14 | Phase 1 closed (`ae19c97`, tag `phase1-complete`); `CONTEXT.md` added (`a1a5be2`) | Phase 2 start |
| 2026-10-15 | Local build: snapshot, FinBERT, F0, F1, F2, targets and panel, QA 23/24, power simulation | Pushed on 2026-10-16 |
| 2026-10-16 | Scripts 00-08, results and Decision Log pushed (`ae44484`) | |
| 2026-10-19 | `docs/` folder (`86eef84`); restructure (`ed01f69`); path and CONTEXT fixes (`00c8858`, `8fd994d`); `.gitignore` fix (`9762d66`) | Docs setup |
| 2026-10-20 | QA script off-topic reporting (`24ef9d3`); README and log updates (`c69a8db`, `e03fd69`, `29ab118`, `6e569d4`) | Copilot-assisted edits |
| 2026-10-20 | 200 hand labels (`71d4388`); second scorer, scripts 10-12, QA rule, snapshots (`168badc`, `285ae20`) | FinBERT F1 0.516; QA 24/24 |
| 2026-10-20 | `SETUP.md` and docs (`78b6a0e`); duplicate cleanup (`25ac6da`); merge (`3a9af53`); close-out docs (`ed7aa62`); README (`c853f35`); merge (`c80280a`) | Phase 2 closed on `dev` |
- **Planned vs actual:** no planned duration is recorded in the repo. Actual: 7 calendar days (2026-10-14 to 2026-10-20). The main time sinks were the hand labeling, the validation shortfall (second scorer) and the docs restructure.

## 12. Repo and Process Notes
- **Branching:** at close, `main` was at `ae19c97` and `dev` at `c80280a`. Tags: `phase1-complete` (`ae19c97`), `phase2-complete` (`c80280a`). `main` = `97729b7` after PR #1 (2026-10-26).
- **Merge history:** two merges on `dev` on 2026-10-20 (`3a9af53`, `c80280a`) joined local commits with remote docs pushes; nothing was lost (checked by file sizes and diff stats).
- **Process incidents and rules added:**
  - Stale README on `dev` after a delegated edit: verify edits by diff and size; rule recorded in `AGENTS.md` (read the current version from GitHub before editing, never overwrite from a stale copy).
  - Duplicate Decision Log entries: append once and re-read the tail.
  - Diverged push: pull before committing when docs may have been updated remotely.
  - Label file overwrite risk: `02_make_label_sample.py` must not be re-run; the human labels are frozen in `headline_sample_human.csv` (rule in `AGENTS.md` and `SETUP.md`).

## 13. Sign-off Checklist
- [x] All gate checks pass (or exceptions documented): QA 24/24; FinBERT F1 shortfall documented with the fallback satisfied
- [x] README updated; Decision Log updated
- [x] Deliverables committed or backed up (git-ignored data included): code and results committed; `data/` backed up 2026-10-26
- [x] Open decisions assigned to a phase
- [x] Branches merged and tagged: `phase2-complete` on `c80280a`; `dev` merged to `main` via PR #1 (2026-10-26)
- [x] Hand-off notes used to start Phase 3 (2026-10-26)
