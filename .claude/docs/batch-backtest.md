# The batch backtest: the standard comparison against buy & hold

Date: **2026-12-04**. Built for «ATR Bands», with the method written so that any long-only strategy
can be put through it. Code: `src/cryptofarm/trading/batch_backtest.py` (the library),
`scripts/atr_batch_backtest.py` (the command line), `src/cryptofarm/trading/batch_view.py` (the page
view), `pnl.batch_estesi` (the windows). Tests: `tests/test_batch_backtest.py`.

**Status: built and run.** The first real use was the parameter grid of 2026-12-04
(`atr-param-grid.md`): 27 cells × 15 symbols, 1- and 3-month batches from 2018-04.

## 1. Why batches

A strategy compared with buy & hold over **one** period is judged by its start date: start just
before a +8,000% run and nothing that is ever out of the market can win; start at a top and anything
that sits in cash wins. The answer depends on the calendar, not on the strategy.

The batch backtest asks the same question many times instead: the history is cut into **consecutive
calendar batches**, and in each one the strategy is compared with holding the asset **from the
batch's first bar to its last**. What is read is how often it wins, by how much, and in which kind
of batch — rising or falling — not one total.

This replaces, for «ATR Bands», the three-period reading of `atr-bands-exits.md` (discovery
2021-2023, validation 2024 → 2026-08-19, forward), which started in 2021 and left 2017-2020 out.
Those three periods remain the right tool for *choosing* something (an exit, a parameter) without
overfitting; the batches are the tool for *comparing with holding*.

## 2. The rules (agreed with the user, 2026-12-03 and 2026-12-04)

1. **Two batch lengths, 3 and 6 months, read side by side.** Batches are anchored on 1 January: 3
   months are the calendar quarters (`2019-Q2`), 6 the halves (`2019-H1`). Any length that divides
   12 works (`--months 1 2 3 4 6 12`).
2. **A batch that ends inside a trade is extended until that trade closes**, and the next batch
   starts at that exit. A batch that ends flat closes on its nominal date. No trade is dropped, and
   none is marked to an arbitrary price at a boundary — for a band strategy without a stop, the trade
   straddling a boundary is usually the loser still waiting for its exit. **Buy & hold is measured
   over the same, possibly extended, dates.**
3. **The two variants share their batches.** A batch ends only when both «ATR Bands» and «ATR Bands
   + G» are flat, so the two can be compared on identical dates against an identical buy & hold. If
   one variant enters on the bar the other exits, the batch is extended again.
4. **Indicators are continuous.** They are computed once over the whole store, so each batch starts
   with KAMA and ATR built on the previous batch's candles. Only the very first batch has a warm-up.
5. **The run starts when every indicator exists.** That means KAMA, ATR and the bands after their
   warm-up (three times the longest window, counted from the store's first candle), **and** the
   gate's 100-day daily mean. Both variants start trading on the same bar. On BTCUSDT the store
   starts on 2017-08-17 and the 100th daily close exists on 2017-11-24, so the first batch is a
   partial 2017-Q4.
   *Why not start in August 2017 with the base variant alone*: G's variant would be flat for the
   first 100 days by construction, and a flat batch against a falling market counts as won. The
   comparison would then reward an indicator that cannot speak yet. A run started later than the
   store (`--since`) uses the candles before it as warm-up, so its first batch trades from its first
   bar.
6. **Won means `strategy − buy & hold > 0`.** A batch where the strategy stays flat (0%) while
   holding loses money is won. This is how the count has always worked, and it is what lets G show
   its value: in a falling batch it can win by staying out.
7. **Execution «Previous bar's band»** (`precedente`) by default: a limit order resting at the bands
   of the last closed bar, filled when the price reaches them, at the open on a gap. It is the order
   a bot can place. It pays the 0.02% maker fee on both legs. «Close» pays the 0.05% taker fee. A
   trade still open when the data end is marked to the last close and pays the taker fee on its exit.
   Since 2026-12-04 it is also the page's default (`config.ATR_BANDS_EXECUTION`) and the default of
   `strategies.atr_buy_sell_simulation`. The three executions are indistinguishable in the
   measurements (`atr-bands-results.md` §2), so this is a choice of realism, not of performance.
8. **G is a comparison, not the default strategy.** Every run reports both variants:
   - `atr` — «ATR Bands» alone;
   - `atr_g` — the same strategy with the bear-market gate G: no new long while BTC's daily close is
     under its 100-day mean, read on the last **closed** daily bar (`exit_conditions.gate_orso`). G
     blocks entries only; an open trade runs to its target.

   The `atr` rows also say **which of its own trades G would have blocked** and what they returned.
   That answers whether G also blocks useful periods.

9. **The defensive stop is on by default** (user, 2026-12-04; `atr-ride-exit.md` §2 E). A close
   under `KAMA − 6·ATR` sells at the next open, at the taker fee, and no entry is taken until a high
   reaches KAMA again. `--stop percentuale --stop-percent 5` is the fixed-% alternative and
   `--stop nessuno` turns it off; the page has the same selector in the parameters box. Both
   variants carry it. A run saved before that date reads back as `stop = None`, because it ran
   without one.
10. **The Turtle trend hold is on by default** (user, 2026-12-06; `atr-trend-capture.md`).
   `--no-turtle`, or unticking the view's «Turtle trend hold» checkbox, turns it off. It suspends the upper-band sale while the
   gate reference's daily close is in a Turtle trend (on at the 20-day high, off at the 10-day low).
   Both variants carry it, so `atr` and `atr_g` become ATR + Turtle and ATR + G + Turtle. On the
   whole BTC 15m store: +1,164% and +2,892%, against +59.5% and +354.1% without it. A run saved
   before that date reads back as `turtle = False`.

The baseline parameters are the ones the user froze on 2026-12-03: KAMA 96 (constants 2/30), ATR 32,
multiplier 3. At 15m that is 24 hours and 8 hours, chosen by calendar duration, not fitted. All of
them can be changed from the command line and the page. A changed parameter is a different strategy,
and **picking the parameters that look best on the heatmap is the measured mistake** of this project
(in-sample rank has never predicted out-of-sample rank here).

## 3. How to use it

### 3.1 The data, once: the whole store from August 2017

The candle store (`data/klines.py`) already downloads from the first month Binance publishes,
**2017-08**, and keeps one 5-minute file per symbol that every other interval is aggregated from
(15m, 1h, 4h, 1d: the aggregation is exact). The first download takes about ten minutes for the 15
default symbols. Later updates only fetch the missing months and the current days.

```bash
.venv312/bin/python -m cryptofarm.data.klines --update            # all 15 default symbols, from 2017-08
.venv312/bin/python -m cryptofarm.data.klines --manifest          # what is in the store
.venv312/bin/python -m cryptofarm.data.klines --update --symbols BTCUSDT ETHUSDT
```

The gate needs **BTCUSDT** in the store whatever symbol is traded: it is G's daily reference.

### 3.2 The command line

```bash
# BTCUSDT 15m over the whole store, 3- and 6-month batches, both variants, saved under reports/
.venv312/bin/python -m scripts.atr_batch_backtest

# refresh the store first (the symbols and the gate reference), then run
.venv312/bin/python -m scripts.atr_batch_backtest --update

# several symbols, another interval, a date range, other batch lengths
.venv312/bin/python -m scripts.atr_batch_backtest --symbol BTCUSDT ETHUSDT SOLUSDT --interval 1h
.venv312/bin/python -m scripts.atr_batch_backtest --since 2019-01-01 --until 2024-12-31 --months 3 6 12

# another execution or other parameters (a different strategy, not a tuning)
.venv312/bin/python -m scripts.atr_batch_backtest --execution chiusura --atr-multiplier 2.5 --gate-sma 200

# without the store, on synthetic candles: checks the whole path
.venv312/bin/python -m scripts.atr_batch_backtest --selfcheck
```

Every option, with its default: `--help`. Main ones:

| option | default | meaning |
|---|---|---|
| `--symbol` | `BTCUSDT` | one run per symbol |
| `--interval` | `15m` | any multiple of 5m |
| `--since`, `--until` | the whole store | first and last day, inclusive |
| `--months` | `3 6` | batch lengths, dividing 12 |
| `--execution` | `precedente` | `chiusura`, `banda`, `precedente` |
| `--kama-window`, `--kama-pow1`, `--kama-pow2`, `--atr-window`, `--atr-multiplier` | 96, 2, 30, 32, 3.0 | the strategy |
| `--gate-sma`, `--gate-symbol` | 100, `BTCUSDT` | G |
| `--fee` | the execution's own | fee per leg in %, overriding maker/taker |
| `--controls` | 200 | random block shifts per batch for the matched-exposure percentile |
| `--warmup` | 3 × longest window | warm-up bars |
| `--store-dir`, `--output` | `market_data/`, `reports/batch_backtest/` | where to read and write |
| `--no-save` | off | print only |

It prints the summary of each run and saves it. A 15m run over nine years takes a few seconds.

### 3.3 The page

```bash
streamlit run src/cryptofarm/trading/simulator.py
```

In the single-asset view, pick **«ATR Bands»** in the strategy box and switch on **«Batch backtest
vs buy & hold»**. The rest of the view is replaced by the batch backtest, with its own controls in
the sidebar:

- **Source**: *Run on the local store* (default) or *Saved run* (anything under
  `reports/batch_backtest/`, newest first). The page never downloads anything. With an empty store
  it says how to fill it;
- **symbol, interval, From / To.** The dates default to the whole store; the symbol and the interval
  start from the ones in the market box. Then the batch lengths (3 and 6 by default) and the execution
  (`Previous bar's band` by default);
- **ATR Bands parameters** (open): KAMA window, KAMA fast and slow constants, ATR window, ATR
  multiplier. Under them, the calendar span each window covers at the chosen interval and the
  warm-up it implies — 96 bars are 24 hours at 15m and 4 days at 1h, so the same numbers are a
  different strategy on another interval. **Reset to the baseline** puts back KAMA 96 (2/30),
  ATR 32 × 3.0. The baseline is frozen, not tuned (§6);
- **Gate G, fees and control** (folded): the gate's mean and reference, a custom fee per leg, the
  number of random shifts of the matched-exposure control;
- **RUN BATCH BACKTEST** computes. The result stays in the session, so changing a chart choice
  recomputes nothing. **Save this run** writes it under `reports/batch_backtest/`, exactly as the
  command line does.

**Side** (2026-12-07): *Long — the main strategy* (default) or *Short — every rule mirrored*
(`.claude/docs/atr-short.md`): short at the upper band, cover at the lower, a stop on a close above
`KAMA + k·ATR`, the down-trend Turtle, entries only while G is closed. On the short the batch
benchmark is the **passive short** (short at the batch's first close, covered at its last, −100% at
most), buy & hold stays in the tables and on the whole-run chart, the single batch draws short entries
▼ and covers ▲, and the strips read G closed and the down-trend Turtle. `--side short` on the command
line.

What it shows:

A switch at the top, **«Show «ATR Bands» without G too»**, is **off** by default (user, 2026-12-06):
the view shows «ATR Bands + G», the strategy as the page runs it, and the variant without the gate
appears beside it in the summary, the heatmaps, the excess bars and the batch only when it is on.

1. **Summary** — large numbers, one block per variant shown. The whole run: compounded strategy
   against buy & hold, maximum drawdown against buy & hold's, exposure, *when* percentile, trades
   and the mean net per trade. The trades: the **trade win rate** over every trade, the **mean and
   median gross per trade** (exit over entry price, before fees), and per batch length the **worst
   and best batch win rate** among the batches with a trade. Then per batch length: batches won, won
   in falling and in rising batches, up / down capture, and the share of batches with a lower
   drawdown than holding. A caption states the compounding: every trade goes all in with the whole
   account, so a batch's return compounds its trades from 100 and the run chains the batches. The
   full summary table (§4) is folded underneath.
2. **Every batch** — heatmaps year × quarter (3 months) and year × half (6 months), one panel per
   variant, side by side. The metric is selectable: excess over buy & hold, strategy return, buy &
   hold return, G minus ATR, strategy drawdown. Orange is below zero, blue above. `»` marks an
   extended batch, and hovering a cell gives its exact dates, returns, trades and the share of time
   G was open. Below the heatmaps: the excess batch after batch as bars, against buy & hold's own
   return, and the whole run on a log scale with the periods G was closed shaded.
3. **One batch** — pick the length and the batch. Above the chart, the batch's numbers as large
   figures: strategy against buy & hold, excess and whether it was won, trades and how many the
   defensive stop closed, win rate and profit factor, drawdown against buy & hold's, gross and net
   per trade and the exposure. The chart has three panels: the asset's **candles** with KAMA, the
   bands and the defensive stop level KAMA − k·ATR, every entry marked and every exit marked by why
   it closed (at the band, at the stop, still open at the end; hover for its net); the capital
   rebased to 100 against buy & hold; and three strips — G open, the **Turtle on** (no sale at the
   upper band) and the position. Above 2,500 bars the candles are grouped, so a 6-month batch at
   15m stays light. The batch's trades are in a folded table. «Show every batch side by side» draws
   all of them as small multiples. A run saved before the candles were kept shows the close.
4. **What G blocks** — per batch, the compounded net of the strategy's trades that G kept out of
   (above zero: G blocked profit), against the share of the batch G was open.
5. **Tables** — every batch of each length, every trade of each variant, and the three CSVs to
   download.

## 4. What is saved, and how to read it back

Each run is a folder `reports/batch_backtest/<SYMBOL>_<INTERVAL>_<execution>_<from>-<to>_<UTC time>/`:

| file | content |
|---|---|
| `meta.json` | the full configuration (enough to reproduce the run), the store's range, the run's range, the first bar a trade could open on, whether G's reference was there, the fees, the git commit, the creation time |
| `summary.csv` | one row per (batch length, variant), described below |
| `batches.csv` | one row per (batch length, variant, batch), described below |
| `trades.csv` | every trade of both variants: entry and exit time, bar and price, net and gross %, bars held, MAE/MFE in % and in ATR₀, the gate at entry, and the batch it belongs to for each length (`batch_3m`, `batch_6m`) |
| `curves.parquet` | per bar: open, high, low, close, KAMA, both bands, the stop level, both equity curves, the gate, the Turtle flag, both positions. The charts are drawn from here |
| `report.md` | the same in Markdown: configuration, summary, what G blocks, one table per batch length |

The columns of `summary.csv`:

- `batch`, `vinti_%`: batches, and the share won;
- `vinti_in_rialzo_%`, `vinti_in_ribasso_%`, with `batch_rialzo` and `batch_ribasso`: the share won
  in rising and in falling batches, and how many of each;
- `eccesso_mediano_pt`, `eccesso_medio_pt`: median and mean excess;
- `cattura_rialzi`, `cattura_ribassi`: the strategy's mean return in rising (falling) batches over
  buy & hold's;
- `dd_inferiore_%`: the share of batches with a lower drawdown than holding;
- `strategia_composta_%`, `buy_hold_composto_%`: the batches chained. They are the same for every
  batch length — a check, not a result;
- `dd_max_%`, `dd_buy_hold_%`, `n_trade`, `win_rate_%`, `esposizione_%`;
- `percentile_quando`: the matched-exposure percentile over the whole run;
- `batch_estesi`, `giorni_mediani`;
- on `atr` only: `bloccati_da_g`, `bloccati_vincenti`, `bloccati_netto_%`;
- on `atr_g` only: `g_meglio_di_atr_%`.

The columns of `batches.csv`:

- position: `durata_mesi`, `variante`, `numero`, `etichetta`, `anno`, `periodo`, `inizio`, `fine`,
  `fine_nominale`, `esteso`, `giorni`, `barre`;
- the comparison: `strategia_%`, `buy_hold_%`, `eccesso_pt`, `vinto`, `dd_strategia_%`,
  `dd_buy_hold_%`;
- the trades: `n_trade`, `win_rate_%`, `profit_factor`, `netto_medio_%`, `esposizione_%`,
  `gate_aperto_%`, `percentile_quando`, `aperto_alla_fine`;
- what G blocks: `bloccati_da_g`, `bloccati_vincenti`, `bloccati_netto_%`.

From Python:

```python
from cryptofarm.trading import batch_backtest as bb
ris = bb.carica("reports/batch_backtest/<run>")   # the same types esegui returns
ris.sintesi, ris.batch, ris.trade, ris.curve, ris.configurazione, ris.meta
bb.elenca_run()                                    # saved runs, newest first
```

The run folders are **not tracked by git** (`reports/batch_backtest/.gitignore`): the curves of one
15m run are a few MB. When a run decides something, copy its `report.md` into the document that
records the decision, or add the folder with `git add -f`.

## 5. Reading it honestly

- **A share of batches won is a count of a few dozen.** BTC has about 36 quarters and 18 halves from
  2017-Q4. One batch is 3–6 percentage points of the share, so a difference of one or two batches is
  noise. Compare 3 against 6 months for *consistency*. If a reading holds at one length and not at
  the other, it is fragile.
- **Rising and falling batches are different questions.** A strategy that is out of the market part
  of the time loses most rising batches by construction. Read `vinti_in_rialzo_%` and
  `vinti_in_ribasso_%` separately, and the two captures. A strategy that takes 0.6 of the rises and
  0.3 of the falls loses almost every bull batch and can still be worth it.
- **Being out lowers a drawdown by itself.** G cuts the time in position roughly in half. Its lower
  drawdown is evidence only together with the matched-exposure percentile (`percentile_quando`):
  the same holds shifted at random, exposure and durations kept. At 50 the *when* is chance. The
  per-batch percentile rests on a few dozen trades, so read it as a direction, not a test.
- **"What G blocks" is the strategy's own trades, not ATR minus ATR + G.** When G reopens while the
  strategy alone would still be inside a blocked trade, ATR + G can open a trade the strategy alone
  never had. That is why the G variant is re-simulated, and why its result differs from "ATR minus
  the blocked trades".
- **The batches chain.** Compounding the batch returns gives back the whole-run return, for every
  length and both variants, and the tests hold it. If a saved run ever disagrees with itself here,
  something is wrong with that run.

## 6. What is not done

- **Other strategies.** The window function (`pnl.batch_estesi`) is generic: it takes any list of
  `(entry bar, exit bar)` pairs. The equity, the gate and the blocked-trade reading are written for
  «ATR Bands»' trade book. Putting another long-only strategy through it means producing its trade
  list, not rewriting the method. `scripts/atr_exit_lab.py` keeps its own quarterly windows
  (`finestre_estese`) for its three periods. `scripts/open_close_lab.py` and the rotation view still
  use `pnl.finestre_contro_buy_hold`, fixed calendar windows without the extension rule. Moving them
  is open work.
- **The defensive exits and the re-arm** are out of this tool on purpose (user, 2026-12-04).
- **The order of magnitude of the ATR Bands parameters**: KAMA window, ATR window and G's mean
  measured on 2026-12-04 with `scripts/atr_param_grid.py` (`atr-param-grid.md`). The multiplier is
  still open.
