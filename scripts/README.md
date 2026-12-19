# `scripts/` — the measurements

Twenty-two command-line modules, plus the package's `__init__.py`. None is imported by the package: `src/cryptofarm/` does not know they
exist. They go the other way — they read the store, run strategies and models, and **produce the
numbers that appear in the documents in `.claude/docs/`**. They are launched as modules
(`.venv312/bin/python -m scripts.entry_lab`), never as files.

One test (`tests/test_scripts_importabili.py`) only verifies that each of them imports: it is the
minimum net against a module that breaks with nobody noticing for months.

## The benches

| file | lines | what it measures | document |
|---|---|---|---|
| `analysis.py` | 612 | the measurements behind `strategy.md`, in reusable form | `strategy.md` |
| `strategy_sweep.py` | 592 | systematic backtest of the menu strategies as the parameters vary | `backtest-strategie.md` |
| `sweep_report.py` | 456 | reads the sweep tables and derives the **answers** from them, instead of the rows | `backtest-strategie.md` |
| `strategy_focus.py` | 150 | the three checks made **after** choosing a configuration | `backtest-strategie.md` |
| `strategy_lab.py` | 360 | bench for the two-sided strategies: grids, intervals, costs, assets | `strategie-nuove.md` |
| `lab_report.py` | 471 | what holds, what is noise, what the short adds | `strategie-nuove.md` |
| `confluence_lab.py` | 620 | the confluence over a wide grid and over a basket | `strategia-confluenza.md` |
| `confluence_audit.py` | 450 | the same configurations over many assets, in and out of sample | `strategia-confluenza.md` |
| `swing_lab.py` | 178 | deciles, P&L and random control of the swing model | `modello-swing.md` |
| `entry_lab.py` | 143 | what the slow model's gate is worth, and what trading more costs | `modello-ingresso.md` |
| `rl_lab.py` | 183 | does the RL policy beat passive holding? and chance at equal exposure? | `politica-rl.md` |
| `cross_section.py` | 232 | cross-sectional rotation: choosing *which* instead of *when* | `ricerca-quant-ml.md` |
| `meta_gate.py` | 361 | meta-labeling on top of a real primary strategy | `ricerca-quant-ml.md` |
| `multiplicity.py` | 203 | multiplicity correction for grids already measured: DSR and PBO | `ricerca-quant-ml.md` |
| `ai_voter.py` | 287 | the model voter trained **on the confluence's own trades** | `strategia-confluenza.md` |
| `zones_scan.py` | 139 | the zones study of `reports/zones_study.html` over this project's own indicators | `reports/zones_study_project.html` |
| `winrate_folds.py` | 222 | the win rate of every zone cell in each of 8 yearly folds, a candle late, with 2025-06 on held out | `reports/winrate_folds.csv` |
| `open_close_lab.py` | 424 | «Open/Close EMA» on a grid declared before looking: 21 configurations × 4 intervals × 15 symbols, four executions (gross, taker, maker with fills, maker with taker fallback), windows against buy & hold, the *when* against shifted holds | `open-close-ema.md` |
| `atr_exit_lab.py` | 1116 | «ATR Bands»: the three executions by quarterly windows, 45 defensive-exit cells screened on the trade book, the bear-market gate as a variant of its own, the C11 continuation map, the random-walk null and the matched-exposure control. `--scelta` declares the cell before `--conferma` may read ETHUSDT once | `atr-bands-exits.md` |
| `atr_batch_backtest.py` | 206 | «ATR Bands» against buy & hold in 3- and 6-month batches over the whole store, each extended until its open trade closes, with and without the gate G; prints the summary and saves the run under `reports/batch_backtest/`. **The standard comparison**; the defensive stop is on by default (`--stop nessuno` turns it off, `--stop percentuale` is the % mode); the Turtle hold (no upper-band sale while BTC's daily Turtle flag is on) is on by default, `--no-turtle` turns it off; `--side short` runs the mirrored short (entries only while G is closed); `--update` refreshes the store first, `--selfcheck` runs without it | `batch-backtest.md` |
| `atr_regime_lab.py` | 171 | «ATR Bands» with G replaced by an SMA/EMA crossover (50/100, 50/200, 100/200), long and short, plus the short only in the down-trend Turtle, all from 2018-03-05 on 15 symbols; the verdicts declared in `atr-regimes.md` §3. `--diagnosi`: each daily regime's arithmetic and log drift and the passive long / short through it | `atr-regimes.md` |
| `atr_short_lab.py` | 241 | «ATR Bands» short: the four conditions declared in `atr-short.md` §3 for BTC, the confirmation on ETH, the other symbols reported; an **audit of every trade** against its candles (fills inside the bar at the band or the open, stops after a close above `KAMA + k·ATR`, no cover while the Turtle is on, no short with G open, no overlap, the net formula), exit code 1 on a violation; year by year, by exit reason, the worst trades (`--simboli` for a subset) | `atr-short.md` |
| `atr_param_grid.py` | 270 | «ATR Bands» KAMA window × ATR window × G's mean through the batch backtest, every symbol in the store, 1- and 3-month batches; ranks the cells inside each symbol, reads one coordinate at a time and checks 2018-2020 against 2021-2026. `--report` re-reads a run, `--selfcheck` runs without the store | `atr-param-grid.md` |
| `atr_ride_lab.py` | 455 | «ATR Bands»: what happens after the upper-band sale, on discovery only (BTC 2021-2023). `--explore`: the ride approximated on the baseline's trades; `--reentry`: the user's re-entry on a later close above the band, as a full path, with a matched-exposure control; `--outer`: the outer bands KAMA ± M·ATR (breakout entry, crash exit with a disarm until KAMA), self-checked against the baseline; `--stop`: the library's defensive stop, 6 ATR against 3-6% under the entry | `atr-ride-exit.md` |
| `atr_trend_lab.py` | 438 | «ATR Bands» on the batch backtest through one bar engine plugged into `esegui(libro=...)`, asserted equal to the library first. `--early`: the defensive stop at the close against a stop resting at the last bar's level, 6 and 9 ATR; `--missed`: the rising months' log return split by the book's state, and the user's two windows day by day; `--flags`: three daily trend flags and their forward returns; `--variants`: ride, pullback and G override while a flag is on (`--simbolo` for another asset) | `atr-trend-capture.md` |
| `oi_zones.py` | 281 | the zones study on the perpetual's open interest, with price columns as a control: nothing holds | `reports/oi_zones*.csv` |

## The tools

| file | lines | what it is for |
|---|---|---|
| `tune_defaults.py` | 406 | chooses the widgets' starting values and **regenerates `trading/tuned_defaults.py`** |
| `import_candles.py` | 139 | builds the 5m store from a local dataset, where `data.binance.vision` is unreachable |
| `okx_candles.py` | 211 | OKX's candle and funding history (public endpoints) into `market_data/okx/`, for comparing the live bot's source with Binance's; `--selfcheck` runs without the network |

## Where the output goes

**`reports/`** (tracked) keeps the final tables, the ones the documents quote.
**`analysis_cache/`** (gitignored, ~31 MB) keeps the raw sweeps and the intermediate results: they
are tens of MB and regenerate by rerunning the script.

## Three things to know

**The grid maximum is not the answer.** It is the luckiest cell: on this data choosing the maximum
transfers worse than the median, and on the rotation the correlation between in-sample and
out-of-sample return is **−0.69**. `tune_defaults.py` therefore chooses one coordinate at a time, on
the **percentile rank within its own symbol**, and adopts a value only if it passes two checks.
`multiplicity.py` exists for the same reason: it says how much of a result is the grid.

**The expensive part of `confluence_lab` does not depend on the grid.** The frozen voters have a
state that depends only on (symbol, interval): `stati_dei_votanti` computes it once and reuses it
across all the cells. Measured over 11,520 bars: 351 ms per cell against 104 ms.

**The strategy benches price at the maker fee** (`pnl.FEE_PERCENT`, 0.02% per side) since
2026-12-01. `strategy_sweep` used 0.1 and `strategy_lab`, `confluence_lab` and `meta_gate` 0.05: every
number in the documents before that date reproduces with `--fee 0.1` / `--fee 0.05`. The model labs
(`swing_lab`, `entry_lab`, `rl_lab`) keep the cost their artifacts were trained with.

**`--selfcheck` runs without the store.** `confluence_lab`, and for the same reason the trainers in
`ml/`, accept it: they build fake data and verify the mechanics. It is the way to try a change
without the 4 GB of candles.
