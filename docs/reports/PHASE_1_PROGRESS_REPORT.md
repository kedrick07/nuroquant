# NuroQuant — Phase 1 Progress Report (Data Collection & Preprocessing)

## 0. Report Header
| Field | Value |
|---|---|
| Phase | 1 — Data collection and preprocessing |
| Report date | 2026-10-14 |
| Phase period | 2026-09-26 (scope reset) to 2026-10-14 (close, after warm-up data) |
| Author | Kedrick Selvanesan |
| Git reference | `main` = `dev` at `ae19c97` ("fully completed phase 1"); tag `phase1-complete` on `ae19c97` (confirmed after close) |
| Status | Complete with one documented exception (NVDA coverage) |
| Gate result | Phase 1 QA (`16_phase1_qa.py`): 31/31 passed on the real data |

> Record as of 2026-10-14. Updates after close:
> - Tag `phase1-complete` exists on `ae19c97`.
> - `data/` was backed up outside git on 2026-10-26.
> - Python and package versions and data checksums are recorded in `results/phase2_snapshot.json` (Phase 2).
> - The weekly cross-section count is about 239, not ~245 (counted from the real panel in Phase 2).
> - Open decisions were resolved or reassigned as shown in section 8.

## 1. Executive Summary
Phase 1 produced a clean, look-ahead-safe dataset for a 30-stock large-cap universe over 2019–2023: 37,740 price rows, 141,667 news articles and 9 daily macro series. The universe was cut from 50 to 30 tickers, and the timeline from 2016–2026 to 2019–2023. The coverage gate was tightened to 100% month coverage, with one deliberate exception (NVDA, 81.7%). Warm-up prices and untrimmed macro were added on 2026-10-14 for rolling-window features. The next phase must know three things: news is 98.2% FNSPID, no news exists before 2019, and the first ~60 trading days of 2019 are excluded from modeling.

Headline numbers:
- Prices: 30 tickers x 1,258 trading days (2019-01-02 to 2023-12-29).
- News: 141,667 articles (FNSPID 139,075 / NYT 2,592); 81.4% of ticker-days have news.
- Macro: 9 series, 1,826 calendar days, 0 NaN.
- Warm-up: 3,780 price rows (126 days) and 2,010 macro days.

## 2. Objectives vs Outcomes
| # | Planned objective | Outcome | Evidence | Status |
|---|---|---|---|---|
| 1 | Select a defensible stock universe | 30 tickers, locked 2026-10-07 | `data/universe/final_30_tickers_v2.csv`, README 2.1.1 | Done |
| 2 | Daily OHLCV prices | 37,740 rows, adjusted | `ohlcv_daily.csv`, QA Prices checks | Done |
| 3 | News from FNSPID + NYT with no look-ahead | 141,667 rows, `feature_date` assigned | `news_final30.csv`, QA News checks (0 violations) | Done |
| 4 | Macro series with release lags | 9 series, CPI as YoY, lags applied | `fred_daily.csv`, QA Macro checks | Done |
| 5 | Coverage panel for no-news handling | 37,740 rows (ticker x day) | `news_daily_coverage.csv`, QA Coverage checks | Done |
| 6 | One QA gate for the whole phase | 31 checks, 31 pass | `16_phase1_qa.py` | Done |
| 7 | Warm-up data for rolling features | Prices from 2018-07, macro from 2018-07 | `ohlcv_warmup.csv`, `fred_daily_full.csv`; boundary join -3.91% to +3.50% | Done (2026-10-14) |

## 3. Deliverables Inventory
| Path | Contents | Used by Phase 2 | Git-tracked |
|---|---|---|---|
| `data/universe/final_30_tickers_v2.csv` | Final 30 tickers | Yes (ticker list) | No (`data/` ignored) |
| `data/prices/ohlcv_daily.csv` | 37,740 rows, 2019-01-02 to 2023-12-29 | Yes | No |
| `data/prices/ohlcv_warmup.csv` | 3,780 rows, 2018-07-02 to 2018-12-31 | Yes, feature warm-up only | No |
| `data/macro/fred_daily.csv` | 1,826 days x 9 | QA only | No |
| `data/macro/fred_daily_full.csv` | 2,010 days x 9 (from 2018-07-01) | Yes, use this for macro features | No |
| `data/news/news_final30.csv` / `.parquet` | 141,667 rows, unique `news_id` | Yes, FinBERT input | No |
| `data/news/news_daily_coverage.csv` | n_articles, n_fnspid, n_nyt, has_news per ticker-day | Yes | No |
| `fetch_and_validate/` scripts 1–16 | Pipeline and QA | Re-run reference | Yes |
| `README.md`, `DECISION_LOG.MD`, `.gitignore` | Scope, decisions, ignore rules | Yes | Yes |

**Risk:** every data file is git-ignored. Keep a separate backup (external drive or cloud) and record checksums before Phase 2 starts.

News schema: `news_id, feature_date, ticker, source, text_type, text, published_utc, outlet, url, match_tier, assignment_rule`.

## 4. Scope and Design Changes
| Date | Change | From -> To | Reason | Impact on later phases |
|---|---|---|---|---|
| 2026-09-26 | News sources | NS1/NS2/NS3 ablation -> single FNSPID + NYT | Simplify the study | Sentiment is effectively FNSPID headlines |
| 2026-09-26 | Universe | 50 -> 30 tickers | Coverage and compute | Lower power (see limitations) |
| 2026-09-26 | Timeline | 2016–2026 -> 2019–2023 | FNSPID coverage | Short, regime-specific sample |
| 2026-09-26 | Ablation design | One matrix -> feature tier x model family | Cleaner comparisons | 9 core runs |
| 2026-09-26 | Phases 6–7 | Cloud deployment cut; local dashboard only | Time | Dashboard built last, first to cut |
| 2026-09-27 | Market-cap ranking | Batched download x shares-outstanding proxy | Speed | 26 delisted tickers unranked; look-ahead in the screen |
| 2026-09-28 | Macro | 5 -> 9 series; BAA10Y replaces BAML HY spread | BAML history is a rolling ~3-year window | Use BAA10Y as the credit signal |
| 2026-09-29 | FinBERT text | FNSPID title only; NYT headline + abstract | FNSPID summary only 79% filled, 0% for some tickers | `summary_extra` kept for robustness run |
| 2026-09-29 | Macro transforms | CPI -> YoY; CPI/UNRATE/FEDFUNDS shifted to release dates | Avoid look-ahead | No further lagging needed in Phase 2 |
| 2026-10-07 | Reliability filter | 85% month gate -> strict 100% (NVDA exception) | Avoid gaps in sentiment | CSCO, JPM, MSFT, NFLX, DIS replaced by CMCSA, TXN, PYPL, WFC, QCOM |
| 2026-10-09 | Benchmark | SPY -> equal-weight 30-stock universe | Universe is not index-representative | Phase 5 baselines: EW-30, F0, random, reversal |
| 2026-10-09 to 10-13 | Evaluation design frozen | Hypotheses, CPCV (N=8, k=2), BH, deflated Sharpe, MLflow only (W&B dropped) | Pre-registration | Phases 3–5 follow README 2.6 |
| 2026-10-13 | Warm-up data | Documented: separate files, no 2018 news | Rolling windows need history | See section 9 |
| 2026-10-13 | First ~60 trading days of 2019 | Dropped from all tiers via one `FIRST_MODEL_DATE` | 60-day sentiment windows not formed | ~245 weekly cross-sections remained (counted as 239 in Phase 2) |
| 2026-10-14 | Warm-up fetched and verified | Planned -> done | Close Phase 1 | Ready for feature code |

## 5. Errors, Bugs and Debugging Record
| ID | Symptom | Root cause | Fix | Verified by | Lesson for later phases |
|---|---|---|---|---|---|
| E1 | First coverage gate looked too good | Substring NYT matching: "San Francisco" -> Cisco, "intelligence" -> Intel, "pineapple" -> Apple, "visas" -> Visa | Rewrote matching: curated, case-sensitive, word-boundary patterns per ticker, tiered | Re-ran gate on cleaned data (2026-10-02): CSCO, JPM, NVDA failed; MSFT, NFLX, DIS under 100% months | Never trust raw substring matches; test text matching on known false positives |
| E2 | NYT matches that came only from the organizations tag | Tag does not mean the article is about the company | Keep only headline/abstract matches; tag-only rows saved to `nyt_dropped_orgtag_only.csv` | Cleaning report | Keep dropped rows for audit |
| E3 | FNSPID duplicates, some tickers fully duplicated | Repeated URLs and titles | Dedupe by (ticker, URL), then (ticker, day, normalized title); drop titles under 15 chars | ~10.7% of rows removed | Dedupe before any count feature |
| E4 | Possible look-ahead in news | FNSPID timestamps are date-only (99.6% midnight) | t+1 rule for FNSPID; NYT converted to US Eastern, after 16:00 ET, weekend or holiday -> next trading day | QA: 0 violations on all three alignment checks | Do not change alignment without logging a new trial |
| E5 | Script 12's lag diagnostic over-reports same-day | Counts weekend articles as same-day | Use script 16 figures (NYT same trading day: 63.2%) | README note | Quote QA numbers, not script 12 |
| E6 | 14 FNSPID rows after the last trading day | Late-December 2023 articles | Dropped | Row count reconciliation (141,667) | Check end-of-sample rows when aligning |
| E7 | FB tickers missing for META | FNSPID tags Facebook/Meta as `FB` (Feb–Jun 2020 only) | Mapped `FB` -> `META`; 866 raw -> 430 after dedupe | Coverage report | META news is 63% NYT; its raw article count jumps in Mar–May 2020 from the source switch, so avoid raw counts |
| E8 | Macro source dropped history | BAML high-yield spread has a rolling ~3-year FRED window | Switched to BAA10Y | 1,746 observations, 0 NaN in the panel | Check FRED history length before choosing a series |
| E9 | UNRATE appeared before it was public | Monthly series dated by reference month | Shifted ~7 days; CPI +14, FEDFUNDS +1 | QA: Apr-2020 spike not before 2020-05-08 (05-07 = 4.4, 05-08 = 14.8) | Release lags are approximations, not exact BLS dates |
| E10 | Market-cap ranking too slow, and 26 tickers unrankable | One download per ticker; delisted/renamed after 2023 | Batched download x current shares proxy | Ranking completed; unranked tickers were never reached | The ranking only orders the screen |
| E11 | Planned warm-up conflicted with QA | QA fails prices outside 2019-01-01..2023-12-31 | Saved warm-up to a separate `ohlcv_warmup.csv` | QA stays 31/31 | Keep warm-up files separate from evaluation files |
| E12 | Macro warm-up missing | Script 6 fetched from 2017 but wrote only the trimmed panel | Added a second output `fred_daily_full.csv` (from 2018-07-01) | 2,010 days, 0 NaN; matches `fred_daily.csv` on 1,826 overlapping days (max diff 0.0) | Early-2019 macro changes use the full file |
| E13 | Possible price break at the warm-up join | Two separately fetched files | Boundary check on all 30 tickers | 2018-12-31 -> 2019-01-02 moves from -3.91% to +3.50%, none over 10% | Re-run the check if prices are ever re-fetched |
| E14 | README reverted twice | Stale local copy won a merge; a patch file replaced the whole README | Restored from history (`2d00696`, then `920979b`) | File sizes and first line checked | Run `git pull` before editing; check the first line of README after every merge |

Other notes:
- Two daily moves over 25% in prices were reviewed: CRM +26% on 2020-08-26 and META -26% on 2022-02-03. Both look earnings-driven and are kept as real.
- DHR's Veralto spin-off (ex-date 2023-10-02) shows no price cliff in the adjusted series.
- WTI goes negative on 2020-04-20. This is real, so avoid log or percent transforms on it.

## 6. Data and Model Quality
**QA result:** 31/31 checks across universe, prices, macro, news (no-lookahead re-check), coverage panel and the join test.

**Documented exceptions**
- NVDA fails the coverage gate at 81.7% of months. It has 11 missing months (2020-07, 2020-08, 2020-10, and 2020-12 to 2021-07), inside a thin FNSPID patch. Treat these as price-only (`has_news = 0`).
- META: low day coverage (42.1%) and mostly NYT news. AMZN 49.2% and AAPL 52.7% day coverage are also low.
- 18.6% of ticker-days have no news. They keep score 0 with `has_news = 0`; there is no synthetic imputation.

**Look-ahead controls**
- FNSPID t+1, NYT 16:00 ET cutoff (QA: 0 violations each).
- Macro release lags (QA UNRATE check).
- Warm-up data is used for features only, never for labels or evaluation.

**Skew to remember:** FNSPID volume rises by year (2019: 21,045; 2020: 23,131; 2021: 18,422; 2022: 29,988; 2023: 46,489). Use `has_news`, mean sentiment, or per-ticker-normalized counts, not raw counts.

## 7. Known Limitations and Risks Carried Forward
| # | Limitation / risk | Severity | Affects | Mitigation |
|---|---|---|---|---|
| 1 | Survivorship (458 survivors of 500) | M | Backtest returns | Claim scope; do not say "no survivorship bias" |
| 2 | News is 98.2% FNSPID | H | H1 interpretation | Say "headline sentiment from FNSPID" |
| 3 | Universe chosen partly by FNSPID availability (12 large caps screened out) | M | Generalization | State in thesis |
| 4 | Short, regime-specific sample (~245 estimated; 239 counted in Phase 2) | H | Power for H1/H2 | Power simulation; report null results as findings |
| 5 | Sector skew (about 10 tech names, 1 bank, 1 utility) | M | Exposure analysis | Sector-neutral IC; exploratory |
| 6 | FNSPID date-only timestamps (t+1) | L | Understates sentiment value | Conservative; documented |
| 7 | Market-cap screen uses a look-ahead proxy | L | Selection only | Documented |
| 8 | Macro as-currently-published; approximate release lags | L | F2 | Documented |
| 9 | FinBERT trained on sentences, not headlines | M | F1 quality | 200-headline validation |
| 10 | Data files git-ignored | M | Loss of data | Backup and checksums |

## 8. Open Decisions and Blockers (carried to Phase 2)
| Decision | Needed by | Recommended option | Status after close |
|---|---|---|---|
| Hand-label the 200-headline FinBERT sample (and decide on a second labeler) | Before F1 features | Start now, in parallel with the scoring run | Done 2026-10-20 (single labeler) |
| Finalize technical feature list and check correlations (drop above 0.95) | Before F0 | Build the full set, then prune | Done 2026-10-15 (max corr 0.945, none dropped) |
| Power simulation to confirm minimum detectable IC difference (~0.02-0.034 estimated) | Before modeling | Run before Phase 3 | Done 2026-10-15 (0.015-0.032) |
| Static sector mapping and snapshot date | Phase 4 exposure work | One GICS snapshot, groups of at least 3 | Open (Phase 4) |
| LSTM fallback deadline date | End of Phase 3 | Set a calendar date now | Resolved 2026-10-20: no calendar deadline; any drop decision is logged before Phase 4 results are viewed |
| Ken French factor data covers 2019-2023 and aligns to the trading calendar | Phase 4 | Check early | Open (Phase 4) |

## 9. Hand-off Notes for Phase 2
**Inputs ready**
- Prices: `ohlcv_warmup.csv` + `ohlcv_daily.csv` (concatenate on date and ticker for features).
- Macro: use `fred_daily_full.csv`. Macro is calendar-daily, so reindex to trading days.
- News: `news_final30.parquet` and `news_daily_coverage.csv`.

**Conventions**
- Create `features/config.py` with `FIRST_MODEL_DATE` (the 61st trading day of 2019), paths and the ticker list. Never hard-code a calendar date.
- All tiers (F0, F1, F2) are filtered to the same dates from `FIRST_MODEL_DATE`.
- Article score = p_pos - p_neg. FinBERT: ProsusAI/finbert, pinned revision, max_length 160, fp16, run once and cache.
- Rolling windows use past data only. Scalers are fit inside training folds.
- Labels: `target_ret5`, `target_rank`, `target_ret5_xs`. Drop the last 5 days of 2023 and dates with fewer than 30 valid labels.

**Do-not-do list**
- Do not use raw article counts as features.
- Do not use log or percent transforms on WTI.
- Do not use the warm-up files for labels or evaluation.
- Do not overwrite `README.md` from a stale local copy.
- Do not change the frozen design without logging a new trial.

**Suggested order**
1. Create `features/` and `config.py`.
2. Technical features (F0) from warm-up + main prices; rolling beta to the equal-weight universe return.
3. FinBERT scoring and caching (slowest step); label 200 headlines in parallel.
4. Sentiment features (6), per-ticker 60-day z-score, then cross-sectional rank.
5. Macro features and 8 interactions from the full macro file.
6. Targets, then unit tests.

**Phase 2 acceptance checks**
- No look-ahead: features at date t use only data up to t.
- No NaNs on or after `FIRST_MODEL_DATE`.
- F0, F1 and F2 share identical (date, ticker) rows.
- Warm-up ends before 2019-01-02, with the same 30 tickers.
- FinBERT macro F1 on the 200-headline sample is at least ~0.65, or a second scorer is queued.

## 10. Reproducibility
- Re-run order for a new ticker list: scripts 7 -> 9 -> 10 -> 11 -> 12 -> 13 -> 14 -> 16.
- Warm-up prices: `python fetch_and_validate/7_fetch_price_ohlcv.py --start 2018-07-01 --end 2019-01-01 --out data/prices/ohlcv_warmup.csv`.
- Macro: `python fetch_and_validate/6_fetch_macro_fred.py` writes both macro files.
- QA: `python fetch_and_validate/16_phase1_qa.py`.
- Python and package versions and data checksums were not recorded at close; they were added in Phase 2 (`results/phase2_snapshot.json`).

## 11. Timeline
| Date | Milestone | Commit |
|---|---|---|
| 2026-09-26 to 09-29 | Scope reset, universe screen, macro and text decisions | (decision log) |
| 2026-10-02 | Cleaning and trading-day alignment fixed; gate re-run | (decision log) |
| 2026-10-07 | Strict 100% rule, 5 replacements, QA 31/31 | (decision log) |
| 2026-10-09 | Data fetching and validation pushed | `fbfc6d2` (main) |
| 2026-10-13 | Evaluation design frozen; README rebuilt; decision log updated | `81743819`, `2d00696`, `920979b` |
| 2026-10-14 | Warm-up data, `.gitignore`, Phase 1 closed; `dev` merged into `main` | `68341ea`, `e1e9cc4`, `ae19c97` |

## 12. Repo and Process Notes
- `main` and `dev` are both at `ae19c97`. Phase 2 work will go on `dev`; merge to `main` when Phase 2 is tested.
- `.gitignore` is 308 bytes (expanded 2026-10-14). `data/` is ignored; the MLflow export must go to a tracked folder such as `results/`.
- `README_update_patch.md` was merged into the README and deleted.
- Process rule: `git pull` before editing, and check the README's first line after any merge (see E14).

## 13. Sign-off Checklist
- [x] QA gate passes (31/31; NVDA exception documented)
- [x] README and Decision Log updated
- [x] Data files backed up outside git, with checksums (backup confirmed 2026-10-26; checksums in `results/phase2_snapshot.json`)
- [x] Open decisions assigned to Phase 2
- [x] `dev` merged into `main`
- [x] Tag `phase1-complete` created (on `ae19c97`)
- [x] Hand-off notes used to start Phase 2 (2026-10-14)
