2026-09-26 | Dropped NS1/NS2/NS3 news-source ablation; merged to a single FNSPID + NYT source.

2026-09-26 | Stock universe reduced from 50 to 30. Timeline changed from 2016–2026 to 2019–2023.

2026-09-26 | Ablation matrix restructured into feature-tier × model-family axes. Phases 6–7 scoped down to a local-only dashboard; cloud deployment cut. TFT (E6) confirmed as stretch goal, not required for the core conclusion. No sector cap: coverage gate + market-cap ranking decide the final mix.

2026-09-27 | Market-cap ranking switched to batched download × shares-outstanding proxy; 26 delisted/renamed tickers left unranked.

2026-09-28 | Macro set expanded from 5 to 9 FRED series; BAA10Y replaces the BAML high-yield spread (its FRED history is a rolling ~3-year window).

2026-09-29 | Daily OHLCV confirmed as price granularity. FinBERT text: FNSPID title only, NYT headline + abstract. Macro: CPI converted to YoY; CPI/UNRATE/FEDFUNDS shifted to approximate release dates. NYT matching rewritten (word-boundary, case-sensitive, tiered) after substring false positives.

2026-10-02 | Cleaning rules fixed (tag-only NYT matches dropped, news sections only, dedupe). Trading-day alignment fixed (FNSPID t+1, NYT 16:00 ET). Coverage gate re-run on cleaned data: CSCO, JPM, NVDA failed; MSFT, NFLX, DIS <100% months.

2026-10-07 | Strict 100%-month rule applied (NVDA documented exception): CSCO, JPM, MSFT, NFLX, DIS replaced by CMCSA, TXN, PYPL, WFC, QCOM; pipeline re-run. Phase 1 QA passed 31/31; Phase 1 closed.

2026-10-09 | Backtest benchmark changed from SPY to equal-weight 30-stock universe; F0 model, random ranking and a simple reversal/momentum rule added as baselines. SPY dropped because the universe is not representative of the index.

2026-10-09 | Pre-registered hypotheses H1 (F1>F0) and H2 (F2>F1, XGBoost). Decision rule: paired weekly rank-IC difference must have a BH-adjusted two-sided p < 0.05 AND a block-bootstrap 95% CI excluding zero; H1 requires this in ≥3 of 4 families. Null results reported as findings.

2026-10-09 | Significance: weekly non-overlapping rank IC; paired difference tested via block bootstrap (primary) and HAC/DM with HLN correction (cross-check); BH correction over 5 primary tests; power analysis before modeling.

2026-10-09 | Targets: target_ret5 = adj close t→t+5 trading days (evaluation/P&L only); target_rank = centered cross-sectional percentile rank (primary training target, all models); target_ret5_xs = demeaned, vol-scaled return (XGBoost robustness only). Backtest tests 1-day execution delay.

2026-10-09 | Features: technical features converted to stationary ratios/returns; technical and sentiment features cross-sectionally rank-normalized per date; macro z-scored over time on training folds only; prices fetched from 2018-07 for rolling-window warm-up (separate file, see 2026-10-13 warm-up entry); identical normalized inputs for all models.

2026-10-09 | Sentiment: 6 daily features (sent_mean, sent_ewm5, sent_mom, abn_count, has_news, days_since_news); per-ticker 60d z-score then cross-sectional rank; no synthetic imputation; FNSPID t+1 kept; robustness runs without META and without NVDA gap months.

2026-10-09 | FinBERT: ProsusAI/finbert (pinned revision), max_length 160, fp16, run once and cached; no fine-tuning; 200-headline stratified hand-label validation (macro F1 ≥ ~0.65 target, Cohen's kappa if two labelers); second scorer only as robustness if validation fails.

2026-10-11 | Macro (F2): stationary signals plus 8 pre-specified macro × {beta, vol} interactions; beta and vol added to F0; no sector dummies; H2 flagged as exploratory/likely null.

2026-10-13 | CPCV: N=8 date-based groups, k=2 (28 splits, 7 paths); purge 5 trading days (label horizon); embargo 20 trading days (≥ LSTM lookback), 60-day embargo sensitivity on XGBoost; same splits/seeds for all runs; per-date IC averaged across paths before testing; unit test for label-window overlap.

2026-10-13 | No separate holdout (power: ~250 weekly cross-sections in total; 2023 holds ~33% of FNSPID volume; CPCV gives 7 paths). Safeguards: frozen design, no post-hoc changes without logging as new trial, all trials tracked for deflated Sharpe, yearly breakdown exploratory. Nested tuning: inner 4-fold purged blocks (LSTM 2), metric = weekly rank IC, identical search budget per tier, small regularized grids, 3 seeds averaged.

2026-10-13 | Metrics: primary = weekly rank IC (decides H1/H2); secondary = ICIR, IC hit rate, quintile returns/spread, OOS R² on target_rank, net Sharpe (bootstrap CI), max drawdown, turnover, break-even cost, beta/alpha vs equal-weight; directional accuracy dropped (pairwise accuracy optional); group-level SHAP + group permutation importance.

2026-10-13 | Portfolio: weekly (5-day) rebalance, 5 staggered start offsets averaged; main = dollar-neutral long-short top/bottom quintile (6/6, equal weight); secondary = long-only top quintile vs equal-weight 30 and rank-weighted dollar-neutral; entry at close t, 1-day-delay sensitivity; backtested per CPCV path (7), median + range reported.

2026-10-13 | Costs: charged on traded notional only; base 5 bps/side + 0.5% annual borrow on shorts; sensitivity grid 0/5/10/20 bps and 0.25/0.5/1/3% borrow; Feb–Apr 2020 3× stress; break-even cost reported (gross return ÷ turnover); optional entry/exit buffer variant.

2026-10-13 | Exposure diagnostics (exploratory, outside BH family): Newey-West regression on equal-weight-30 return; Fama-French + MOM + ST-reversal regression; weekly net sector exposure and sector-neutral IC (static GICS mapping, groups ≥3 stocks); top-3 P&L concentration; beta-neutral variant if |β|>0.15 or significant.

2026-10-13 | Multiple testing: primary family = 5 IC tests (H1×4 families, H2), BH q=0.05 on two-sided bootstrap p-values, BY as conservative check; H1 passes if ≥3/4 BH-adjusted p<0.05; all other tests = separate exploratory BH family. Deflated Sharpe: weekly net SR, nominal N counted from tracker (core + robustness + variant runs; cost grids and nested tuning excluded), effective-N sensitivity, bar DSR ≥ 0.95; trial_id logged for every run.

2026-10-13 | Experiment tracking: MLflow only (SQLite backend, local artifacts); W&B dropped. Parent run per model×tier×variant, child run per CPCV split; tags trial_id/trial_family/counts_toward_N feed deflated Sharpe N; data checksums + git hash logged; runs never deleted; milestone CSV export committed to a tracked folder (e.g. results/), not under the git-ignored data/.

2026-10-13 | Dashboard: read-only viewer of frozen precomputed results (Postgres → FastAPI → React, local); 4 pages (Results, Backtest, Rankings, Explainability/Exposures); no inference/auth/live data; run IDs + data checksum shown; limitations banner; built after Phase 5 freeze, capped ~10% time, first item cut if behind schedule.

2026-10-13 | Deep models: LSTM spec frozen (20d lookback, date-batched, 3 seeds, ~1 GPU-day cap); time-based fallback (if LSTM F0/F1 not done by end of Phase 3, H1 rule becomes ≥2 of 3 families, BH over 4 tests); TFT stretch outside primary family. Robustness (XGBoost F0/F1 only): NVDA gap masked, META excluded, target_ret5_xs, 60d embargo, summary_extra; consistency = same sign + overlapping CI; exploratory family.

2026-10-13 | Limitations documented: survivorship (458 survivors), market-cap proxy look-ahead, FNSPID-availability selection (13 large caps excluded), FNSPID = 98.2% of news (NYT 1.8%), uneven day coverage, sector skew, mega-cap-only validity, short regime-specific sample (power), t+1 conservative timing, vendor/vintage/FinBERT-domain caveats, static GICS snapshot, simplified trading assumptions. Claims scoped to this universe and period.

2026-10-13 | Warm-up data: 2018-07 prices (separate file ohlcv_warmup.csv) and untrimmed 2017+ macro are used only to compute rolling features, never for labels or evaluation. News stays 2019–2023 (no 2018 news exists in FNSPID/NYT pulls). Phase 1 QA window check on ohlcv_daily.csv unchanged.

2026-10-13 | First ~60 trading days of 2019 dropped from ALL tiers (F0/F1/F2) because trailing-60-day sentiment features are not fully formed there; this keeps paired F1-vs-F0 tests on identical dates. Implemented as a single FIRST_MODEL_DATE (61st trading day of 2019), not a hard-coded calendar date.

2026-10-14 | Warm-up data fetched and verified (ohlcv_warmup.csv: 30 tickers × 126 days; fred_daily_full.csv: 2018-07-01 → 2023-12-31, 0 NaN); boundary join checked (max |move| 3.91%); Phase 1 QA re-run 31/31; Phase 1 closed.

2026-10-15 | Phase 2 F0: 12 technical features built (returns 1/5/10/20/60, SMA20/50 ratios, MACD/close, RSI14, vol20, log volume ratio, beta60 vs equal-weight), rank-normalized per date. Correlation prune rule (>0.95) not triggered; max pairwise |corr| 0.945 (sma50_ratio vs macd_norm); all 12 kept. Adjusted close confirmed (AAPL 37.44 on 2019-01-02).

2026-10-15 | FinBERT run once: ProsusAI/finbert revision 0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031, fp16, max_length 160, 141,667 texts, 0 truncated. fp16 vs fp32 check on 500 texts: max score diff 0.0058, argmax agreement 100%. Observation: NYT scores are more negative than FNSPID (mean -0.33 vs +0.06; 50.4% vs 14.9% classed negative). META is 63% NYT, so source mix is a confound; handled by the per-ticker z-score and the existing META-excluded robustness run. No design change.

2026-10-15 | Sentiment build details (within the frozen design): z-score over trailing 60 trading days using news days only, min 5 observations, std floor 0.10 (undefined -> 0; 6 rows from FIRST_MODEL_DATE onward). abn_count = z of log1p(n) over 60 days, min 20 days, std floor 0.10. sent_ewm5 = ewm halflife 3 on z (no-news = 0); sent_mom = ewm span 3 minus span 20; days_since_news capped at 10. Ranking: sent_mean ranked only among stocks with news that date, no-news stocks = 0 (centre); the other four ranked across all 30 with average ties; has_news unchanged.

2026-10-15 | LSTM input window: features computed from 2019-03-04 (FIRST_LSTM_INPUT_DATE, 19 trading days before FIRST_MODEL_DATE 2019-03-29) as LSTM inputs only; those rows have model_row = False. FIRST_MODEL_DATE unchanged.

2026-10-15 | Macro (F2) stored raw as 10 stationary signals: 5d change in VIX and 10Y, curve slope and its 5d change, 20d change in BAA10Y, 20d USD return, 21-trading-day changes in CPI YoY, UNRATE, FEDFUNDS. WTI uses the 20d DOLLAR change, not a percent return (price was negative on 2020-04-20), replacing the earlier "20-day return of WTI". Phase 3 transformer z-scores on training folds only, clips |z| at 5, then builds the 8 pre-specified interactions {dVIX5, d10Y5, dBAA20, WTI chg20} x rank-normalized {beta60, vol20}. Known outliers: WTI chg -56.5 (2020-04-20), UNRATE chg +10.4 (Apr 2020).

2026-10-15 | Targets built from the main price file only (warm-up never used): target_ret5 (close t -> t+5), target_rank = (rank - 0.5)/30 - 0.5, target_ret5_xs = demeaned return / (vol20 x sqrt(5)). Last 5 trading days dropped. Panel: 35,790 model rows, 1,193 dates, 2019-03-29 to 2023-12-21.

2026-10-15 | Target tails inspected: extremes are real events (QCOM Apr 2019 Apple settlement, +51.7% 5d; META Feb/Oct 2022; NEE Sep 2023 -22.7%). No data change. target_ret5_xs range -12.3 to +18.9, so it is clipped at +/-5 for the XGBoost robustness run only (Phase 3). Primary target_rank unaffected.

2026-10-15 | Sample-size correction: 1,193 model dates = about 239 non-overlapping weekly cross-sections (docs said ~245). Power simulation (239 weeks, block bootstrap L=4, 500 resamples, 300 sims, seed 7; results/power_simulation.csv): 80% power needs a true IC gain of about 0.015-0.032 depending on F0/F1 IC correlation (0.7-0.9) and alpha (0.05-0.01). A null H1 is plausible and will be reported as a finding. Design unchanged.

2026-10-15 | Phase 2 QA gate (07_phase2_qa.py): 23/24 passing; remaining check is the 200-headline FinBERT validation (labels pending).

2026-10-19 | Docs restructure: CONTEXT.md and DECISION_LOG.MD moved to docs/; root README.md stays as the scope reference; project docs added (README, AGENTS, PLAN, BACKLOG, DESIGN, BRAND, SESSIONS).

2026-10-20 | FinBERT validation: 200 headlines hand-labeled by the author (blind to scores; label p/n/u, relevant 1/0). Pre-declared extension rule: if the 95% bootstrap CI of macro F1 includes 0.65, label 200 more (new seed, no overlap). No LLM labels used for validation.

2026-10-20 | FinBERT validation result: macro F1 0.516 (95% bootstrap CI 0.44-0.59), accuracy 0.545, kappa 0.230 vs 200 hand labels; target ~0.65 not met, CI entirely below 0.65, so the extension rule is not triggered. Main error: 44 of 67 positive headlines scored neutral (positive recall 0.30); relevant=1 only F1 0.518. Per protocol (2026-10-09), a second scorer is queued as a robustness run (XGBoost F0/F1 only); primary design unchanged, ProsusAI/finbert remains the primary scorer. Candidates chosen by validation labels only (not IC or returns). A null H1 will be interpreted with this measurement caveat.

2026-10-20 | Second scorer (robustness only): candidates compared on the 200 hand labels. ProsusAI/finbert F1 0.516, Spearman 0.449; yiyanghkust/finbert-tone F1 0.581, Spearman 0.564; mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis F1 0.502, Spearman 0.460. FinBERT validation: macro F1 0.516 (95% bootstrap CI 0.44-0.59), accuracy 0.545, kappa 0.230; CI entirely below 0.65, so the extension rule is not triggered. Selected finbert-tone (revision 4921590d3c0c3832c0efea24c8381ce0bda7844b, loaded with explicit BertForSequenceClassification because its config.json lacks model_type) by validation labels only; all 141,667 articles scored (results/finbert_tone_revision.txt). ProsusAI/finbert stays primary; finbert-tone is a robustness variant (XGBoost F0/F1, exploratory family, counts toward N). Its F1 is optimistic (selected on the same 200 labels). A null H1 will be interpreted with this measurement caveat.

2026-10-20 | Environment changed: Fedora, Python 3.14 (previously 3.12.9). Cached ProsusAI/finbert scores not recomputed; snapshot re-recorded (previous kept as results/phase2_snapshot_2026-10-15.json).

2026-10-20 | Phase 2 QA gate check 24 now implements the written acceptance rule: macro F1 >= 0.65 OR a second scorer queued (finbert_tone_revision.txt and finbert_tone_scores.parquet present). F1 is still printed. QA gate 24/24.

2026-10-20 | LSTM fallback: no calendar deadline set; LSTM F0/F1 are committed to be completed. If LSTM is ever dropped, the time-based fallback (H1 needs 2 of 3 families, BH over 4 tests) applies and the decision must be made and logged before any Phase 4 significance results are viewed.

2026-10-20 | Phase 2 closed on dev: QA gate 24/24 and all acceptance checks met (no look-ahead, no NaNs, identical F0/F1/F2 rows, warm-up separation; FinBERT validation fallback satisfied by the queued second scorer). Primary scorer ProsusAI/finbert (F1 0.516); finbert-tone robustness scores ready. Merge of dev into main and the phase2-complete tag are done separately by the author; the merge commit is recorded in docs/SESSIONS.md. Phase 3 (models) is next. Phase progress reports are kept outside the repo.
2026-10-26 | Phase 3.0 close-out: requirements.txt (pinned, full pip freeze) verified in a clean venv on Fedora (pip check clean, versions match the Phase 2 snapshot, 07_phase2_qa.py 24/24). dev merged into main via PR #1 (merge commit 97729b7); tag phase2-complete stays on c80280a. data/ backed up outside git. No design change.

2026-10-27 | Phase 3.1 CPCV splitter implemented (models/cpcv.py, tests/test_cpcv.py, 7676aac), inside the frozen design (N=8, k=2, purge 5, embargo 20). Implementation choices: (1) positions are indexed on the full 1,217-date panel calendar, not calendar days, so a label window [p, p+5] is five trading rows; (2) purge is conservative (closed interval): a training row whose window touches any test date is removed; (3) embargo is applied after each test block only; (4) groups are 8 contiguous blocks of the 1,193 model dates (one of 150, seven of 149); (5) backtest path j uses the j-th split containing each group, giving 7 paths and 56 split-group pairs each used once. Unit tests: 8 passed, including two mutation tests (no-purge and no-embargo splitters must be caught). No design change.

2026-10-27 | Phase 3.2 fold-wise macro transformer implemented (models/transform.py, tests/test_transform.py, b3334ba), inside the frozen design (macro_recipe.json: fit z-score on the training fold only, clip |z| at 5, build products after scaling). Implementation choices: (1) mean and std are fit on the training dates of each CPCV split only, with ddof=0 to match sklearn StandardScaler, and a zero std is replaced by 1; (2) the fit uses unclipped values and the clip is applied after scaling; (3) the transformer scales all 1,217 dates and the 8 interactions multiply the scaled macro value by the rank-normalized beta60 or vol20 from the panel; (4) F2 is 36 features (12 F0 + 6 F1 + 10 scaled macro + 8 interactions). Observation: when 2020 is held out (split (1,2)), d_unrate_21 has training std 0.16, the May 2020 value reaches z = 64 before the clip, and 125 dates are clipped (21 in split (3,4) where 2020 is in training); this is reported in the Phase 3 report and read alongside H2. Unit tests: 7 passed (15 total), including a leaky all-dates fit that the checks must catch. No design change.

2026-11-03 | Phase 3.3 MLflow tracking implemented (models/tracking.py, tests/test_tracking.py, 668271f), inside the frozen design (README 2.7: MLflow only, SQLite backend, parent run per model x tier x variant, child run per CPCV split, tags trial_id / trial_family / counts_toward_N, git hash and data checksums logged). Implementation choices: (1) every parent run carries trial_id = model_tier_variant, trial_family (core, robustness, tuning, cost_grid, smoke), counts_toward_N, git_commit, git_dirty, data_snapshot_sha256, splits_sha256, seeds and the six data checksums as data_sha_<file>, and stores results/phase2_snapshot.json as an artifact; (2) N for the deflated Sharpe is the number of distinct trial_id values with counts_toward_N = true (core and robustness), so reruns of one configuration do not inflate N and tuning and cost-grid runs are excluded; (3) child runs carry only split_idx and test_groups and run sequentially because SQLite can lock under concurrent writers; (4) seeds are fixed at (42, 43, 44) and the splits hash b53636f3906a is pinned by a test, so any change to the purge, embargo or grouping fails the suite; (5) tests use a temporary database, so the real mlflow.db is never touched. Unit tests: 10 passed (25 total). No design change.

### 2026-11-20 — Weekly evaluation schedule implementation

Pinned the previously unspecified sampling anchor to offset 0 from the
first model date, 2019-03-29, selecting every fifth trading day globally.
This gives 239 evaluation dates through 2023-12-19. Fold evaluation uses
the intersection with this global schedule; the schedule never restarts
inside a fold.

Timing: implemented and tested after viewing daily smoke-test ICs, but
before calculating the weekly smoke-test ICs. No alternative offsets
were evaluated in this workflow.

Verification: 11 runner metric/schedule tests pass; full suite 36 passed,
1 existing MLflow/SQLAlchemy deprecation warning.

One-split fixed-alpha Ridge diagnostics, split (3, 4):
F0 weekly IC -0.002818; F1 weekly IC 0.011057; paired difference +0.013875
over 60 dates. Diagnostic only; no hypothesis conclusion or design
selection based on these values.

### 2026-11-21 — Ridge tuning protocol

Inner folds: 4 chronological blocks of each outer training set, with
purge 5 / embargo 20, as in models/tuning.py. Grid for both F0 and F1:
alpha in (1, 10, 100, 1000, 10000, 100000). Selection metric: mean weekly
rank IC over the inner validation dates on the global schedule,
averaged across the 4 inner folds. Ties go to the larger alpha.
No outer test results are used in selection.

### 2026-11-21 — Ridge core runs (F0, F1)

Ran tuned Ridge F0 and F1 as core trials across all 28 CPCV splits, at
code commit 9fd7e04 with a clean tree. Parent runs: F0 8054a55e618243589403b90f947af2ae,
F1 34814df7be4449919f7043cfaae61043. N is now 2. Splits hash b53636f3906a.

Protocol exactly as pre-registered in the Ridge tuning protocol entry:
grid 1 to 100000, 4 inner purged folds, mean weekly rank IC, ties to the
larger alpha. No design changes made after viewing results.

Observations only, no hypothesis test: mean split weekly IC F0 -0.01903,
F1 -0.01771 (raw average over splits, not the path-level paired test).
Selected alpha was spread across the grid; it hit the lower edge (1) in 7
(F0) and 6 (F1) splits and the upper edge (100000) in 4 (F0) and 7 (F1).
Grid left unchanged. Reported for the Phase 3 report.

### 2026-11-26 — XGBoost tuning protocol

Written before any XGBoost run; no XGBoost results exist yet. The frozen
design fixes the nested protocol but not the grid, so this grid is chosen
here and applied identically to F0, F1 and F2. It is small and heavily
regularized because the Ridge core runs often selected strong shrinkage
(weak signal); that general observation is the only Ridge information used.

Fixed settings: xgboost 3.4.1, objective reg:squarederror on target_rank,
learning_rate 0.03, subsample 0.8, colsample_bytree 0.8, reg_lambda 10,
tree_method hist, no early stopping.

Grid: max_depth {2, 3} x n_estimators {100, 300} x min_child_weight
{50, 200} = 8 configurations, the same for every tier.

Seeds 42, 43, 44. Inner validation IC is the mean over seeds; final test
predictions are the mean of the three seeds' predictions.

Inner folds and metric: as for Ridge (4 purged blocks, purge 5 / embargo
20, mean weekly rank IC on the global schedule). Ties go to the simpler
config: fewer trees, then shallower, then larger min_child_weight.

F2: the macro transformer is fit on each training set, including every
inner training fold, never on validation or test dates.

No change to this protocol after viewing XGBoost results; any change is
logged as a new trial first.

### 2026-11-30 — XGBoost F0 and F1 core results

Run under the 2026-11-26 protocol with no changes (code commit 36de277,
clean tree, seeds 42, 43, 44, splits hash b53636f3906a). Both runs have
28 FINISHED children; artifacts and weekly coverage checks passed.

F0: parent 1189c981849d4e3d9afaccfb7c41dd69, mean split weekly IC +0.00455.
F1: parent dd5d972181c0482b99a5f329229fbd4b, mean split weekly IC -0.00397.
These are descriptive; paired tests and H1 are decided in Phase 4.

Limitation: the selected configs sit at the edge of the pre-registered
grid. F0 chose 300 trees in 27 of 28 splits and F1 in 22 of 28, so the
best setting may lie beyond the grid. The grid was not widened; any
widening would be a new logged trial.

N = 4 after these runs (ridge F0/F1, xgboost F0/F1). MLflow store backed
up 2026-11-30 (mlflow.db sha256 566691e3fea8; mlruns archive checked).

### 2026-12-03 — Runner refactor verification and weekly-coverage fix

Commit 46a4f3b (2026-12-02, written with Copilot and Antigravity agents)
refactored the Phase 3 runners. Reviewed against 51bd747. Changes: the CPCV
outer loop is now one shared function (run_cpcv_experiment in
models/runner.py) and Ridge and XGBoost are callbacks on it; models/tuning.py
has one select_xgb_config (the duplicate definition was removed) and
XGB_SEEDS now comes from SEEDS (same values, 42/43/44); cpcv.py and
transform.py gained input validation only (assert became ValueError); count_trials
now counts FINISHED runs only; fitted models are also saved as run
artifacts; models/phase3_qa.py (core-run completeness check) and
requirements-core.txt were added.

One intended semantic change: inner-fold ICs with any non-finite date now
invalidate that candidate (error if all candidates are invalid) instead of
being skipped by the pandas mean. No NaN occurred in the original core runs
(all 28 children finished with finite weekly ICs), so selection is unchanged.

Commit 0503311 fixes a bug in the new runner: the weekly coverage check
required all 239 global weekly dates in every split. It now checks only that
split's own test dates.

Verification: 66 tests pass; splits hash still b53636f3906a and seeds
(42, 43, 44); smoke runs on split 18 (3, 4) at 0503311 match the original
core runs exactly: Ridge F0 -0.018969225064886897 (core 9fd7e04) and XGBoost
F0 0.006384872080088987 (core 36de277).

The existing core runs were not re-run and stay at their original commits;
new runs record later commits. No design change, no result changed. N = 4.

### 2026-12-03 — Copilot agent workflow and documentation consolidation

Decision: code is written with GitHub Copilot using nine specialist agents in .github/agents/ (experiment-runner, leakage-auditor, data-pipeline-engineer, test-engineer, documentation-specialist, release-manager, security-reviewer, cloud-engineer, thesis-writer). Perplexity checks diffs and fixes errors. Kedrick runs core runs, approves changes, merges and tags.

The project docs were consolidated from eleven files to five active ones: README.md, AGENTS.md (root), docs/STATUS.md (replaces PLAN, BACKLOG, SESSIONS and the status parts of CONTEXT), docs/PROJECT.md (frozen design, data and limits from CONTEXT, plus the BRAND wording rules) and docs/DECISIONS.md (renamed from DECISION_LOG.MD). Superseded files, including the old scope README, SETUP and DESIGN, are in docs/archive/ and are not read by agents unless asked. Phase reports (Phase 1, 2, 3a) are stored in docs/reports/, reversing the 2026-10-20 decision to keep them outside the repo.

Safeguards: one concern per commit; agent diffs read before running (46a4f3b contained one runner bug, fixed in 0503311); leakage-auditor on any change to models/; core runs only on a clean tree. No change to the frozen design, results or N (= 4).

features/*.py received an import-path header edit only (try relative import,
fall back to `from config import *`); __init__.py files were added to
features/ and fetch_and_validate/. No feature logic changed and Phase 2
outputs were not regenerated.

### 2026-12-04 — XGBoost F2 core results

R1 completed under the 2026-11-26 protocol (code commit db15f5724bb8cb56bc31663b04c64fa6962c59d6, clean tree, seeds 42, 43, 44, splits hash b53636f3906a). Parent b4e7c626d1664357b55439dbb12274c6 has 28 FINISHED children, 36 features, trial_family=core, counts_toward_N=true, and git_dirty=false. The mean child weekly IC equals the parent mean split weekly IC: -0.00693425930359715. Splits contain 59 or 60 weekly test dates.

The selected configuration used 300 trees in 19 of 28 splits (upper edge), depth 3 in 13, and min_child_weight 50 in 12 (lower edge), all from the pre-registered grid. Grid unchanged; widening it would require a new logged trial. N = 5.

The MLflow store was backed up after the run to ~/nuroquant_backups: mlflow_20261204_1453.db (sha256 9bc0ce6d6ba136a45a30ec44057e0addff0b91f2e25fe96d880c5c7e2cdb86dd) and mlruns_20261204_1453.tar.gz (sha256 e729581d2943e7996e06e56f46590981f2d49bbc086454bd15e0a19d2d99801e). No design change.

### 2026-12-04 — Random Forest F0/F1 tuning protocol

Pre-registered before implementing Random Forest tuning or viewing any RF
results. The same grid and compute budget apply independently to F0 and F1.

Estimator: `RandomForestRegressor` with `criterion="squared_error"`,
`bootstrap=True`, `max_depth=None`, `max_samples=None`,
`min_samples_split=2`, `n_estimators=200`, `n_jobs=-1`; use each fixed
seed (42, 43, 44) as `random_state`. No early stopping.

Grid: `min_samples_leaf` {5, 20} x `max_features` {"sqrt", 0.5} = 4
configurations. Tune independently for each outer CPCV split and tier.
For each configuration, fit all three seeds on each of the 4 inner purged
folds (purge 5 trading days, embargo 20); select by the mean weekly rank IC
across the 4 folds and 3 seeds using the global weekly schedule. Each
candidate must have finite weekly IC throughout; do not skip invalid
folds or dates. Final outer-test predictions are the mean of the three
seed predictions fit on the full outer training set.

Tie rule: configurations within 1e-12 of the best mean IC tie. Prefer
larger `min_samples_leaf`, then `"sqrt"` over `0.5` for `max_features`.
This deterministically prefers the more regularized/smaller-feature
configuration.

Budget per outer split and tier: 4 configurations x 4 folds x 3 seeds =
48 tuning fits, plus 3 final seed fits; 200 trees per fit. Across F0 and
F1 core runs (28 outer splits each), the cap is 2,688 tuning fits plus
168 final fits (2,856 fits; 571,200 trees). No grid expansion or extra
search is allowed after results are seen; any change must be logged as a
new trial first. Seeds, splits, metric, purge and embargo remain pinned.

### 2026-12-04 — Random Forest MLflow artifact policy

Fitted RF models are not saved as MLflow child-run artifacts because their
pickled size is disproportionate to the prediction and parameter artifacts.
RF child runs retain predictions, parameters, metrics, and inner-fold scores.
If RF feature importance is needed, refit the model from the logged config
and fixed seeds. RF_GRID, RF_FIXED, seeds, tie rule, tuning, and predictions
are unchanged. models/runner.py is unchanged.

### 2026-12-10 — Run names, canonical parents and reproducibility reruns

Pre-register a tracking and selection change before implementation or reruns.
Future parent run names use `{model}_{tier}_{variant}_{family}_{YYYYMMDD-HHMM}`;
child names use `{parent_name}_s{split_idx:02d}`. A `run_label` tag repeats
the name. Existing run IDs and `trial_id = {model}_{tier}_{variant}` remain
unchanged; each new run still gets its own MLflow ID.

Rerun Ridge F0/F1, XGBoost F0/F1/F2 and Random Forest F0/F1 on one clean,
committed code revision. These reruns retain the existing trial IDs. N counts
distinct `trial_id` values among FINISHED runs with `counts_toward_N=true`;
reruns of these seven trials therefore do not increase N. The grid, seeds,
splits, splits hash and metric remain pinned.

New rerun parents carry `supersedes=<old_run_id>`. Reject a missing
`supersedes` run or a different trial ID before creating a new parent.
Only after verification may a new parent be tagged `canonical=true`. For a
trial, QA and export select its one FINISHED, counting canonical parent; more
than one is an error. If none exists, require exactly one FINISHED counting
parent. A canonical parent's `supersedes` must exist and have the same trial
ID. Match children only to the selected parent. Keep all old runs and their
tags and metrics unchanged, including failed, stale and duplicate runs.

The RF F0 reference is `555dad184ada4a6f96b351bf8c494a04`; its FINISHED
duplicate `208d5df5fef74bada23f359b3e7010a8` remains in MLflow without new tags.
The RF F1 reference is `b7c147e5fa9d4b609f5f1ed0f0cf0674`. FINISHED duplicate
`9acdf29a510443f48c40a10d818a896b` also remains in MLflow without new tags.
Both RF F1 parents have mean split weekly IC -0.00650335185449531 (delta 0.0), 28
FINISHED children, 18 features, `git_dirty=false`, splits hash prefix
`b53636f3906a` and seeds 42, 43, 44; each parent's mean equals its child mean.

Before promotion, verify 28 FINISHED children, a clean tree and the expected
commit, splits hash, seeds, feature count and parent/child mean agreement.
Each rerun's mean split weekly IC must match its reference within 1e-12; RF
F1 must match both old parents within 1e-12. Split 18 must exactly match
XGBoost F0 0.006384872080088987 and Ridge F0 -0.018969225064886897. Stop
the queue on any difference or failed check; do not promote the affected run.
Investigate and record the discrepancy before proceeding.

A read-only run index may map readable names to IDs and statuses without
changing the MLflow store; defer it to R5 if it threatens the schedule.
No existing run is renamed, tagged, deleted or otherwise changed.

The pre-change backups in `~/nuroquant_backups` have names containing
`20261209_2322`. Their observed file modification times are 2026-12-09
23:26:57 +0800 for `mlflow_20261209_2322.db` and 2026-12-09 23:29:00 +0800
for `mlruns_20261209_2322.tar.gz`; the observed dates do not support a
2026-12-10 backup date. SQLite `PRAGMA integrity_check` returned `ok` for the
database backup. SHA-256: database
`5b73679ebd96a99db15d9ada4417f91d4bc6a6e127cc70044b8141e7afa1efe6`;
artifact archive
`79a899925a76636ae30cc0601d31a00f4dd16e9cb40c902278780cc40150a707`.

All supersedes references below are FINISHED and have
`counts_toward_N=true`. IC is the stored parent mean split weekly IC.

| trial_id | Reference run ID | Mean split weekly IC |
|---|---|---:|
| ridge_F0_main | 8054a55e618243589403b90f947af2ae | -0.019028446996528288 |
| ridge_F1_main | 34814df7be4449919f7043cfaae61043 | -0.017710486317413034 |
| xgboost_F0_main | 1189c981849d4e3d9afaccfb7c41dd69 | 0.004552924467236037 |
| xgboost_F1_main | dd5d972181c0482b99a5f329229fbd4b | -0.003974602974129282 |
| xgboost_F2_main | b4e7c626d1664357b55439dbb12274c6 | -0.0069342593035971525 |
| random_forest_F0_main | 555dad184ada4a6f96b351bf8c494a04 | 0.002887698734402228 |
| random_forest_F1_main | b7c147e5fa9d4b609f5f1ed0f0cf0674 | -0.00650335185449531 |

### 2026-12-10 — Seven-run code audit

Reviewed the shared runner, tracking, CPCV, fold transformation, tuning,
model entry points and their feature/panel construction. The panel has
1,193 model dates with 30 tickers each, no non-finite F0/F1 features or
primary targets, and exact agreement with five-day close returns and their
cross-sectional ranks. The six source hashes match the Phase 2 snapshot.

Added fail-closed checks for non-finite IC inputs, model rows and F2 macro
inputs; clean-tree enforcement for core runs; and hashes for the actual
panel and, for F2, macro and recipe inputs. No grid, seed, split, metric,
feature or training calculation was changed. No model run was performed.

The pre-registered supersedes/canonical workflow is not implemented in the
runner or QA/export and blocks the planned reruns. CPCV can train on dates
later than a test date; this is the frozen evaluation design, not a
strictly chronological live simulation.

One initial negative test opened the default MLflow store before the
clean-tree check stopped it; no run was created. SQLite writes from opening
the store were not checked. The corrected test and subsequent tests use
temporary stores or mocks.


### 2026-12-10 — Plan change: fresh MLflow store instead of canonical parents

This replaces the supersedes/canonical design in the entry "Run names,
canonical parents and reproducibility reruns" of the same date. Reason: with
one clean store there are no duplicate parents to resolve, so no
`supersedes` tag, `canonical` tag, selection helper or promotion script is
needed. That unfinished work is shelved in a git stash and is not used.

The old store was moved, not deleted, to
`~/nuroquant_backups/legacy_store_20261210_1133/` (`mlflow.db` SHA-256
`d196b2cb2575da8b9b4828d6cf1e90a5700881f45107cd3a638a4f2a2a8730ef`, plus
`mlruns/`). It is the record of all earlier runs, and every earlier run ID
cited in this log refers to that archive.

All seven core trials (Ridge F0/F1, XGBoost F0/F1/F2, RF F0/F1) are rerun
into a new `mlflow.db` on code revisions that carry the readable run names
(`9951dd8`) and the audit guards (clean tree for core runs, input hashes,
non-finite checks). Parents get a timestamped readable name, children are
named from the parent with a split suffix, and a matching `run_label` tag
is set; `trial_id` is unchanged. The trial counter N is rebuilt from the
new store. The grid, seeds, splits and metrics are unchanged.

Matching the old parent means is no longer a gate; the baselines in the
entry above are kept for reference only. A Ridge F0 split-18
smoke run completed in the new store (parent and child both FINISHED). An
XGBoost F0 split-18 smoke run is planned before the core queue. Each rerun is verified from MLflow:
FINISHED parent, 28 FINISHED children, expected feature count,
`git_dirty` false, splits hash and seeds, and parent mean equal to the child
mean.


### 2026-12-11 — Seven core trials rerun in the fresh store

Run on commit `cda53d3` (clean tree, `git_dirty` false) in a new
`mlflow.db`. An earlier attempt was interrupted with Ctrl+C and its store
moved to `~/nuroquant_backups/aborted_core_20261211_1336/`; none of its runs
are used. Grid, seeds, splits, purge/embargo and metrics are unchanged.

| Parent | mean_split_weekly_ic |
|---|---|
| ridge_F0_main_core_20261211-1338 | -0.019028446996528288 |
| ridge_F1_main_core_20261211-1338 | -0.017710486317413034 |
| xgboost_F0_main_core_20261211-1339 | 0.004552924467236037 |
| xgboost_F1_main_core_20261211-1359 | -0.003974602974129282 |
| xgboost_F2_main_core_20261211-1409 | -0.0069342593035971525 |
| random_forest_F0_main_core_20261211-1419 | 0.002887698734402228 |
| random_forest_F1_main_core_20261211-1433 | -0.00650335185449531 |

Verified from MLflow: all seven parents FINISHED with 28 of 28 FINISHED
children, `git_dirty` false, and each parent mean equal to the mean of its
children (to float precision). Seeds are `42,43,44` for XGBoost and Random
Forest and empty for Ridge. Feature counts are 12 (F0), 18 (F1) and 36 (F2);
all runs use 28 splits and 4 inner folds. Panel, data-snapshot and splits
SHA-256 hashes are recorded as tags. The trial counter N is 7. These are
descriptive results from one run per trial, not evidence of predictive
skill.

### 2026-12-18 — LSTM implementation choices (approved)

Implement only the frozen LSTM F0/F1 protocol: 20-day date-batched windows;
hidden size `{32, 64}` × layers `{1, 2}` × output dropout `{0.2, 0.4}` (8
configs); AdamW with fixed learning rate `0.001` and weight decay `0.01`;
MSE on `target_rank`; maximum 50 epochs and patience 5. Dropout is applied
to the final LSTM output before its linear layer, including one-layer
models; `nn.LSTM`'s own dropout is unused.

For each fit, reserve the latest approximately 15% of its eligible training
dates for early stopping and exclude the five trading dates immediately
before that slice from optimizer training. Do not use outer test dates in
any fit. Inner validation folds are used only to score candidates. The
three outer-training refits use the same tail-slice and early-stopping rule;
their test predictions are averaged. Use one complete date (all 30 stocks)
per optimizer step. Use the existing normalized F0/F1 inputs without extra
scaling.

Use the two inner purged folds, CPCV `N=8, k=2`, purge 5 and embargo 20,
weekly rank IC, and the full 8-config grid with the same search budget for
F0 and F1. Average each config's inner weekly rank IC across folds and seeds.
Treat scores within `1e-12` as ties and prefer fewer layers, then smaller
hidden size, then higher output dropout. Use seeds `(42, 43, 44)` from
`models/tracking.py`; seed Python, NumPy and torch, enable deterministic
cuDNN and disable benchmarking. Require CUDA by default and fail clearly if
it is unavailable; permit explicit device injection for unit tests. Do not
use DataLoader workers.

The model label is `lstm`, variant `main`; the resulting trial IDs are
`lstm_F0_main` and `lstm_F1_main`. Leave tracking code unchanged. Record the
grid, seeds, device, torch version, epochs used, and individual fit times.
Count core trials only toward N and record per-fit timing.

Fit-count assumptions per tier: each of 28 outer splits runs
`8 configs × 2 inner folds × 3 seeds = 48` tuning fits and 3 final seed
refits, or 51 fits per split. This is 1,428 fits per tier and 2,856 across
F0/F1. Tuning fits do not add to N; each core tier adds one `trial_id`.
No experiment or timing run is authorized by this entry.

### 2026-12-18 — LSTM timing and budget gate

Single fits on real data took 6.748 s (F0, grid index 0), 6.272 s
(F1, index 0) and 4.629 s (F0, index 7). Cost is driven by the number
of early-stopping epochs, not config size.

Two-split smoke dry runs on splits 0 and 1 took 252 s for F0
(`lstm_F0_dry_smoke_20261218-2114`) and 247 s for F1
(`lstm_F1_dry_smoke_20261218-2119`). Extrapolating from two to 28
splits and allowing for variation and overhead projects about 1 to 1.2
hours per tier, below the ~1 GPU-day cap. The budget gate passed; retain
the full 8-config grid with identical tier budgets.

An interrupted 19-second launch left a FAILED duplicate of the F0 smoke
run with the same minute-resolution name; it is ignorable and retained.
Smoke runs have `counts_toward_N=false` and do not consume trial slots.

### 2026-12-19 — LSTM F0/F1 core results

| Tier | Parent ID | Parent run name | Mean split weekly IC | Duration |
|---|---|---|---:|---:|
| F0 | `d10ac3d73ea44caba89cbfc464a00b45` | `lstm_F0_main_core_20261218-2223` | -0.01451 | 75m53s |
| F1 | `b1a8caaec8b14c11b5c17a5be8355a4a` | `lstm_F1_main_core_20261219-1952` | -0.01263 | 69m44s |

Both runs used commit `798f793`, with 28 splits per tier and 56 FINISHED
children in total. Both have `counts_toward_N=true`; the finished-trial
count is 9. These results are descriptive.

### 2026-12-19 — LSTM verification, grid selections and fresh-store backup

The short audit is complete. For each tier, the parent and child mean split
weekly IC agree to about `1e-17`: F0 -0.014512 and F1 -0.012629 (rounded).
Each tier has 28 FINISHED children, 56 in total. F0 has `n_features=12` and
F1 `n_features=18`; both use seeds 42, 43 and 44, device `cuda`,
`git_dirty=false` and a splits hash beginning `b53636f3`. The finished-trial
count is N = 9. These results are descriptive, not a Phase 4 hypothesis test.

Grid selections counted from the printed split lines:

| Tier | Hidden 32/64 | Layers 1/2 | Dropout 0.2/0.4 | Smallest config | Largest config |
|---|---:|---:|---:|---:|---:|
| F0 | 18/10 | 12/16 | 11/17 | 4 | 1 |
| F1 | 11/17 | 11/17 | 16/12 | 7 | 5 |

The grid is unchanged; widening it requires a new logged trial. The Random
Forest two-split dry run was not run; its core runs were verified instead.
Random Forest grid-edge selections are not in context.

Fresh-store backup: `~/nuroquant_backups/fresh_store_20261219/`. The
`mlflow.db` SHA-256 is
`3a2f66feb18fe6f390c9ae86eb109e5725e5a06b9990659d3ef776670854c24d`.
The backup also includes `mlruns/`, which holds the prediction artifacts.
Individual artifact checksums are not in context.

### 2026-12-20 — Pre-registration: XGBoost F1 finbert-tone robustness

Pre-register one exploratory robustness trial: `trial_id=xgboost_F1_tone`,
`family=robustness`, `variant=tone`, F1 only. Do not run F0: it has no
sentiment features, so it would reproduce the primary result. This F1-only
scope supersedes the older F0/F1 wording for the finbert-tone run.

The single change from the primary XGBoost F1 run is replacing the
ProsusAI/finbert scores with `finbert_tone_scores.parquet` (141,667 rows,
same `news_id` set) in the F1 sentiment features. Use the isolated
`f1_sent_*_tone.parquet` outputs to build `panel_phase2_tone.parquet`.
Before running XGBoost, verify that the tone panel matches the primary
panel's shape (36,510 × 24), columns and index; only `sent_mean`,
`sent_ewm5` and `sent_mom` should differ.

Keep the primary F1 XGBoost grid, seeds, splits, tuning and transformer
unchanged. Compare results as exploratory; call them consistent only when
they have the same sign and overlapping confidence intervals. The
completed trial counts toward N; N becomes 10 on completion.

Motivation: FinBERT validation macro F1 was 0.516, below the 0.65 target.
This scorer comparison helps distinguish weak sentiment measurement from
weak ranking signal. The run is pending; no results are registered here.

### 2026-12-20 — XGBoost F1 finbert-tone robustness result

The pre-registered `xgboost_F1_tone` robustness trial FINISHED. Parent run
`xgboost_F1_tone_robustness_20261220-2303`
(`98a81635951f420ab86c5f077e686cfb`) used code commit `3d0f72d`,
`counts_toward_N=true`, `git_dirty=false`, 28 splits, 18 features, seeds
42, 43 and 44, and a splits hash beginning `b53636f3`. Runtime was 5m28s.
The tone panel hash is
`68fdcc5265d899824065b925ff567b4f132163165e7f694a188d2f6ade17bdef`;
the primary panel hash begins `22c1c0f1`.

Mean split weekly IC was -0.004421, equal to the child average. Thirteen of
28 split ICs were positive. The 300-tree grid edge was selected in 21 of
28 splits, compared with 22 of 28 in primary XGBoost F1. The finished-trial
count is N = 10.

This result is descriptive only. Formal comparison, including the
pre-registered consistency criterion (same sign and overlapping confidence
intervals), remains for Phase 4.

### 2026-12-21 — Pre-registration: remaining XGBoost R4 robustness variants

Pre-register the following exploratory XGBoost robustness trials. Each
completed trial counts toward N. Compare each with its corresponding primary
XGBoost result as exploratory; call the results consistent only when they have
the same sign and overlapping confidence intervals.

| Variant | Tier | Single change |
|---|---|---|
| `target_ret5_xs` | F0, F1 | Train and tune on `target_ret5_xs`, clipped at +/-5. Evaluate weekly rank IC against realized `target_ret5`, as before. |
| `embargo60` | F0, F1 | Use a 60-trading-day embargo on both outer CPCV splits and inner tuning folds; retain the 5-day purge and all other settings. The split hash changes by design. Computed on splits only (no model run): expected SHA-256 `69eec147bb8d5fdd5010cf1c16d0197d0d2395948c43ff6e15adfa1e4c859420`; default-embargo hash remains `b53636f3906a`. |
| `no_meta` | F0, F1 | Use a separate 29-ticker panel excluding META and recompute `target_rank` over those 29 tickers; keep dates unchanged. |
| `nvda_gap` | F1 only | In a separate F1 panel, set NVDA sentiment features to NaN in the gap months. If they are already NaN, log the no-op and do not run. |
| `summary_extra` | F1 only | Add FNSPID `summary_extra` to the text composition. Decide and record the exact composition before its run. |

2026-12-27 clarification for `nvda_gap` (F1 only): mask NVDA rows only in
the 11 zero-news months 2020-07, 2020-08, 2020-10, 2020-12 and
2021-01 through 2021-07. The sparse months 2020-09 and 2020-11 are not
masked. Set all six F1 sentiment columns to NaN on those rows: `sent_mean`,
`sent_ewm5`, `sent_mom`, `abn_count`, `days_since_news` and `has_news`.
Thus `has_news` is NaN, not 0, on masked rows.

For each trial, keep every setting not specified in its single-change
description unchanged. Do not start a trial until its panel/target or split
configuration is verified; `nvda_gap` must not run when it is a no-op, and
`summary_extra` must not run before its text composition is recorded.

### 2026-12-22 — XGBoost target and embargo robustness results

The four pre-registered exploratory trials FINISHED, each with 28 FINISHED
children, `counts_toward_N=true`, `git_dirty=false` and parent mean split
weekly IC equal to the child mean to floating-point precision. All used git
commit `9a2df290568cb52c71c7d0e7895f0ffc6fe8cd0a` and panel SHA-256
`22c1c0f1dcdbc83dc2dcd08406ffdba452f61c2722aa7fe4292758d39e033f6d`.
The 300-tree grid-edge counts come from the child run parameters.

| Parent run | Parent ID | Mean split weekly IC | 300 trees |
|---|---|---:|---:|
| `xgboost_F0_target_ret5_xs_robustness_20261221-2217` | `3b7ad0cab6fb43778ad05301fd4bc561` | +0.012217 | 23/28 |
| `xgboost_F1_target_ret5_xs_robustness_20261221-2223` | `23e92ebab4fb4f8ead1ac25c627d3040` | +0.005888 | 20/28 |
| `xgboost_F0_embargo60_robustness_20261221-2229` | `046172e51f424281a1236357174aabc3` | +0.001653 | 26/28 |
| `xgboost_F1_embargo60_robustness_20261221-2235` | `db13b87aaa1b4ae4aaeaea6238b06754` | -0.004888 | 20/28 |

Target trials used splits SHA-256
`b53636f3906a1f9136788a6e989b1d75d6d50aa46e095b6741f331a8089786e4`;
embargo trials used
`69eec147bb8d5fdd5010cf1c16d0197d0d2395948c43ff6e15adfa1e4c859420`.
The finished-trial count is N = 14. These means are descriptive only;
the pre-registered same-sign and overlapping-CI comparison remains for
Phase 4.

2026-12-27: The runner needed `--allow-nan-sentiment` to execute the pre-registered NVDA gap mask unchanged; its registered definition is unchanged.

### 2026-12-27 — XGBoost META and NVDA gap robustness results

The three pre-registered exploratory trials FINISHED, each with 28 FINISHED
children, `counts_toward_N=true`, `git_dirty=false` and parent mean split
weekly IC equal to the child mean to floating-point precision. Each used a
splits hash beginning `b53636f3`. The 300-tree grid-edge counts below come
from the child run parameters in the read-only MLflow store.

| Parent run | Parent ID | Mean split weekly IC | Positive splits | 300 trees |
|---|---|---:|---:|---:|
| `xgboost_F0_no_meta_robustness_20261227-2114` | `42d7e95fec5846e1abab67fafde25424` | +0.006812 | 17/28 | 26/28 |
| `xgboost_F1_no_meta_robustness_20261227-2119` | `b61a40e183a54db3a4f072ddaa15e3e8` | -0.003433 | 12/28 | 22/28 |
| `xgboost_F1_nvda_gap_robustness_20261227-2134` | `48f060449da644088191f3a274b66aec` | -0.002771 | 12/28 | 21/28 |

Both `no_meta` runs used commit `059edbf` and panel SHA-256
`8c21aa86cf625f11128bc033b36d226296e16d3a57c0e7c7e328038cf80e993e`.
The `nvda_gap` run used commit `53aa136`, panel SHA-256
`f0c322383ec0a26d7997851a560a21ac358c1529b216558de245cb47740678e2`
and `allow_nan_sentiment=True`; all six sentiment columns were masked on
232 NVDA model rows. The first `nvda_gap` attempt was rejected by the
validator because of the registered NaN mask; no model was trained and no
run was recorded. Commit `53aa136` fixed the runner with an explicit opt-in,
without changing the registered mask.

The finished-trial count is N = 17. These results are descriptive only;
the pre-registered same-sign and overlapping-CI comparison remains for
Phase 4. The `summary_extra` trial remains pending; its text composition has
not yet been recorded.

### 2026-12-27 — Random Forest F0/F1 smoke dry runs

The two-split pipeline checks FINISHED on splits 0 and 1, with two FINISHED
children per parent. They are not results.

| Tier | Parent run | Parent ID | Mean split weekly IC |
|---|---|---|---:|
| F0 | `random_forest_F0_dry_smoke_20261227-2200` | `61e8de5393c743fbb16b5c6f35b39eda` | +0.016051 |
| F1 | `random_forest_F1_dry_smoke_20261227-2201` | `acd4969f827247179043145301af278b` | +0.005907 |

Both used `counts_toward_N=false`, `git_dirty=false`, commit `ffb138e`,
splits hash `b53636f3...`, panel hash `22c1c0f1...`, `target_rank` and a
20-day embargo. F0 used 12 features and F1 used 18. The reported combined
runtime was 1m47s. N remains 17.

### 2026-12-27 — Pre-registration: XGBoost F1 summary-extra robustness

Pre-register one exploratory trial, `xgboost_F1_summary_extra`, family
`robustness`, F1 only. For FNSPID, score the title followed by `. ` and
`summary_extra` when the summary is non-empty; otherwise score the title
alone. NYT headline-plus-abstract text is unchanged. Preserve `news_id` and
the existing feature dates.

Use ProsusAI/finbert revision `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`,
`max_length=160` and score `p_pos - p_neg`. Keep FNSPID t+1 alignment, F1
feature construction, XGBoost grid, seeds, splits, tuning, target and embargo
unchanged. Title comes first. The retained FNSPID title-only inputs had 0%
truncation; with the appended summary, 37,786 of 139,075 inputs (27.17%)
exceed 160 tokens. For these retained titles, truncation cuts the summary
tail, not the title.

Summary availability is uneven: by publication year it is 61.28% in 2019,
74.83% in 2020 and 100% in each of 2021–2023; META is 0%. This is a known
year and ticker confound, so any result cannot be attributed to text content
alone.

Use isolated outputs: `data/features/finbert_scores_summary_extra.parquet`,
`results/finbert_summary_extra_run.json`,
`data/features/f1_sent_raw_summary_extra.parquet`,
`data/features/f1_sent_ranked_summary_extra.parquet` and
`data/features/panel_phase2_summary_extra.parquet`. Do not overwrite primary
files. Record the scores-file SHA-256 in the scoring metadata and log it with
the trial.

**Provenance gate:** The project copy of the FNSPID paper was not found in
the workspace. The public paper, Dong et al., section 3.1 and appendix A.2
([arXiv 2402.06698](https://arxiv.org/html/2402.06698)), says LSA summaries
were generated from scraped article text after raw-data collection.
It does not establish that each scraped article was the version available at
its publication time. Contemporaneity is therefore unverified; post-date
information has not been ruled out. Before scoring, establish and record
whether the summaries use only information available at the article date.
If they use later information, stop and report; do not score. Do not score
while contemporaneity remains unverified.

Verify the one-to-one mapping to retained articles and the variant panel
before the run. The completed trial counts toward N. Report results
descriptively; assess consistency with primary F1 in Phase 4 using the
pre-registered same-sign and overlapping-confidence-interval criterion.

### 2026-12-27 — Summary-extra provenance assumption

This decision supersedes the provenance gate above: contemporaneity is an
accepted assumption and limitation, not a block on scoring. The
[FNSPID paper](https://arxiv.org/html/2402.06698), section 3.1 and appendix
A.2, describes collecting article text from URLs and then using four
extractive Sumy summarizers (LexRank, Luhn, LSA and TextRank), with a
three-sentence target and a weight model emphasizing the related stock.
Extractive summaries select sentences from the scraped article body rather
than adding outside information. This does not establish when the scraped
body became available: it may include post-publication revisions. That risk
is unverifiable for this dataset and is accepted as a limitation, not as
evidence that the summaries are contemporaneous.

The extract script maps FNSPID `Lsa_summary` to `summary_extra` in
`data/news/fnspid/processed/fnspid_final30.csv`. The summarizer for this
trial is therefore LSA and that choice is fixed. The registered composition,
alignment, scoring, output paths and descriptive-only analysis are unchanged.
