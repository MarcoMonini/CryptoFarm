# Strategy backtest tables

Produced by `scripts/sweep_report.py` and `scripts/strategy_focus.py` from the sweeps in
`analysis_cache/sweeps/` (which are not tracked: they are tens of MB and regenerate). The reasoned
reading of these numbers is in
[`.claude/docs/backtest-strategie.md`](../.claude/docs/backtest-strategie.md).

All the measurements are on BTC/USD at 15 minutes from 2017-01-01 to 2026-08-24, capital 100 always
reinvested, 0.1% commission per leg except where stated.

| file | what it holds |
|---|---|
| `riferimento_15m.csv` | passive holding per period and per year: the yardstick for everything else |
| `panoramica_15m.csv` | one row per strategy: best, median, worst, profitable share, share beating passive holding |
| `frequenza_15m.csv` | all the configurations grouped by trades per year — the relationship that explains more than any other |
| `sensibilita_15m.csv` | for every parameter and every one of its values: median, best, profitable share |
| `escursione_15m.csv` | how much each parameter moves the result with all the others held fixed |
| `stabilita_15m.csv` | the year-by-year return of each grid's best configuration |
| `fuori_campione_15m.csv` | chosen on 2017-2021, returned on 2022-2026, with the median of the top ten |
| `walk_forward_15m.csv`, `walk_forward_dettaglio_15m.csv` | annual re-optimisation on the years already seen |
| `commissioni.csv` | the best configurations rerun at 0%, 0.04%, 0.075%, 0.1%, 0.2% commission |
| `intervalli.csv` | the same configurations rerun from 5m to 1d, without retouching the parameters |
| `*_ETHUSD.csv` | the same views on the control market: Bitfinex's ETH/USD, 2017-2019 (§9 of the document) |
| `lab_panoramica_*.csv` | two-sided strategies: best, median and profitable share per interval |
| `lab_effetto_short_*.csv` | the same configuration with and without the short side |
| `lab_ablazioni_*.csv` | each filter switched off in turn: what ADX, regime, volume and cloud are worth |
| `lab_classifica_*.csv` | historical and new ones over the same period and at the same cost |
| `lab_fuori_campione_*.csv` | chosen on 2021-2023, returned on 2024-2026, for both families |
| `lab_leva_costi_*.csv` | the best ones at 1×, 2× and 3× leverage and at three levels of commission and funding |
| `zones_project.csv`, `zones_project_trades.csv` | `scripts/zones_scan.py`: the same study over the 13 indicators of `trading/project_features.py`, BTC and ETH 5m/15m, store to 2026-08-19. Every zone past discovery with its t on every period, and one trade an episode for the 20 that hold, with the first study's column each is closest to |
| `zones_study_project.html` | the reading of `zones_project*.csv`, in the style of the first report: twenty zones hold, each one a first-study zone in a new unit (Spearman 0.75 to 0.998); trades entered a candle after the signal, and so none of this project's family 1 zones clears the fee beyond its error (+0.27 to +0.48% on 15m, +0.48 to +0.80% at the next open); new, momentum by price location holds, at or under the fee. Open it in a browser |
| `winrate_folds.csv` *(local only, gitignored: 23,494 rows; `python -m scripts.winrate_folds`)* | `scripts/winrate_folds.py`: every cell of both zone studies (42 indicators × windows × bands × H, 5m/15m) read on BTC and ETH in one direction, with its worst and median fold's win rate over 8 yearly folds 2017-08 → 2025-06, its worst lift over every candle of the fold, and the held-out 2025-06 → 2026-08. Best worst fold on both pairs: 56%. No cell reaches 60% |
| `oi_zones.csv`, `oi_zones_trades.csv`, `oi_zones_folds.csv` *(the last local only, gitignored: 6,104 rows; `python -m scripts.oi_zones`)* | `scripts/oi_zones.py`: five open-interest columns (change, z-score, change while price falls / rises, against traded value) through the zones search on BTC and ETH 5m/15m, 2021-12 → 2025-06. No zone passes discovery (the first two files are empty for that reason), and in seven half-years no cell beats every half-year on both pairs: **0 of 4,248**, against **11 of 1,856** for two price columns read the same way as a control |
| `open_close_<interval>.csv`, `open_close_<interval>_sintesi.csv` *(produced on the machine with the store; not yet run)* | `scripts/open_close_lab.py`: «Open/Close EMA», one row per symbol × configuration × execution × period, and the medians across symbols. Maker fee 0.02% with the fill model; windows against buy & hold instead of one whole-period benchmark. Reading in `.claude/docs/open-close-ema.md` |
| `atr_baseline_BTCUSDT_15m.csv` | `scripts/atr_exit_lab.py --stage baseline`: «ATR Bands» in its three executions over discovery / validation / forward, by quarterly windows with the extension rule, at the 0.02% maker fee. The first honest numbers since the fill was fixed: profit factor 0.96-1.05, the three executions indistinguishable and their order flipping between periods, and the *when* at the 24.8th percentile against shifted holds in discovery |
| `atr_exits_BTCUSDT_15m_<period>.csv` | the screening table of `atr-bands-exits.md` §5.4: 45 defensive-exit cells × where each fires in winners, small losers and large losers (with Wilson intervals), what it saves, what it gives up, and Δ net / Δ bar-level drawdown / Δ win rate. **No cell survives its controls**: the best has DSR 0.66 at the honest trial count |
| `atr_c11_BTCUSDT_15m_<period>.csv` | the C11 continuation map: mean of `final result − current result` by state (bars since entry × unrealised in ATR₀ units), on a 6 × 6 grid with a floor of 200 bars a cell. The exit region is where it is negative |
| `atr_gate_15m.csv` | the bear-market gate G as a variant of its own, on BTC and ETH over the three periods: **drawdown down and net up in 6 of 6 cells, and the matched-exposure percentile up in all six** (BTC discovery 24.8 → 69.3, ETH discovery 14.8 → 91.8). The column that matters is `percentile_quando`, because G cuts the time long from ~50% to ~27% and being out lowers a drawdown by itself |
| `atr_exits_scelta.json` | the cell declared **before** ETHUSDT was read, which is what makes that reading a confirmation: `--conferma` refuses to run without it and a second `--scelta` does not overwrite it. Declared C2b at 12 ATR₀; ETH discovery returned the wrong sign, so it is flagged BTC-specific and not adopted |
| `zones_study.html` | **not from this repository's measurements**: TradingVision's indicator-zones study (PR #22, 2026-10-09), on BTC and ETH 5m/15m, zones chosen on 2017–2020 and read on 2021–2025. Of 115 zones 43 hold; only a price far below its VWAP/EMA/KAMA/PSAR clears the 0.20% round trip. Open it in a browser |
| `live_bot_architecture.html` | **not a measurement**: the OKX live bot's architecture as decided up to 2026-12-08, drawn for a reader who does not know the system — block, cycle, candle-memory, strategy-state, one-candle and deploy diagrams, with collapsible hints and a glossary. The source of truth stays `.claude/docs/live-bot-okx.md`. Open it in a browser |

The `lab_*` views are on BTC/USD 2021-2026 (and ETH/USD 2017-2019 as a control), 0.05% commission per
leg plus 0.03% a day of carry: the reading is in
[`.claude/docs/strategie-nuove.md`](../.claude/docs/strategie-nuove.md).

## Batch backtest runs

`batch_backtest/` holds the runs of `scripts/atr_batch_backtest.py` and of the page's «Batch
backtest» view, one folder each (`meta.json`, `summary.csv`, `batches.csv`, `trades.csv`,
`curves.parquet`, `report.md`; columns in `.claude/docs/batch-backtest.md` §4). The folders are
**gitignored**: a 15m run's curves are a few MB. A run that decides something goes into its document
as its `report.md`, or is added with `git add -f`.

`atr_param_grid/` holds the runs of `scripts/atr_param_grid.py`: `report.md` and `meta.json` are
tracked, the CSVs (~30 MB of batches a run) are gitignored and regenerated in about 80 s. The reading
is in [`.claude/docs/atr-param-grid.md`](../.claude/docs/atr-param-grid.md).

## Cross-sectional rotation and the meta filter

Two families produced by different scripts, answering different questions from the previous ones. The
reading is in [`.claude/docs/ricerca-quant-ml.md`](../.claude/docs/ricerca-quant-ml.md).

| file | what it holds |
|---|---|
| `cs_majors_1d.csv` | rotation over the *majors* at daily scale: it chooses **which** asset, not when |
| `cs_majors_1d_oos.csv` | the same grid, chosen in sample and returned out of it |
| `cs_pairs.csv` | the pairs universe |
| `cs_pairs_2024.csv` | the same pairs on 2024 alone |
| `cs_wide_1d_oos.csv` | the wide 15-asset universe, out of sample |
| `meta_donchian_breakout_4h*.csv` | the meta-labeling secondary on top of Donchian Breakout at 4h |
| `meta_trend_pullback_4h*.csv` | the same on top of Trend Pullback at 4h |

Produced by `scripts/cross_section.py` and `scripts/meta_gate.py`:

```bash
.venv312/bin/python -m scripts.cross_section --universe majors --interval 1d --grid
.venv312/bin/python -m scripts.meta_gate --strategy donchian_breakout --interval 4h --oos 2024-01-01
```

Two warnings that apply to every table in this folder:

**The rotation's reference is the equal-weight universe, not BTC.** It carries the same survivorship
bias, so the comparison isolates what the rotation adds. Against BTC the rotation wins in 95.6% of the
configurations; against the universe, in 44.4%.

**The best row of a grid is not a result.** It is the luckiest cell: the correlation between
in-sample and out-of-sample return over the rotation's top ten configurations is **−0.69**.
`scripts/multiplicity.py` (DSR and PBO) exists to say how much of a maximum is the grid.
