# `tests/` — 55 files, 1,606 cases (1,603 passed, 3 skipped with the store and without models)

> The numbers in brackets are the cases **collected** by pytest, not the functions written: where
> there is `parametrize` the two diverge a lot (`test_panels.py` has 25 functions and 559 cases).
>
> The four skips are the ones that need what a clone does not carry: a trained model (three in
> `test_panels.py`) and both entry artifacts (one in `test_simulator_page.py`). On a machine with the store and `models/` populated, fewer are skipped.
> Counted on 2026-12-06, after the short-history guards.

`conftest.py` replaces the exchange's BTC daily candles for every test: «ATR Bands» on the page has G
and the Turtle hold on by default and would otherwise ask the exchange on every run. The fake BTC rises
with a 30-day swing, so G stays open and the Turtle turns on and off.

`.venv312/bin/python -m pytest`. No test touches the network and none requires the candle store:
where data is needed, it is built in memory. That is a condition, not a convenience — it is the one
CI runs in and the one whoever has just cloned the repository must be able to run in.

## How they are organised

One file per module, with the same name (`test_confluence.py` ↔ `trading/confluence.py`), plus three
files that cover a **level** instead of a module.

### The three at level

| file | tests | what it protects |
|---|---|---|
| `test_simulator_golden.py` | 88 | the **behaviour** of 27 functions over four synthetic scenarios, against `data/simulator_golden.json` |
| `test_simulator_page.py` | 23 | the page **as a page**, run with `streamlit.testing.v1.AppTest`; the *Hourly rotation* view with synthetic candles injected in place of the exchange, and without data; every strategy on 20 candles and on none; «ATR Bands»' G and Turtle switches with BTC's daily candles faked, and refused |
| `test_short_history.py` | 50 | fewer candles than an indicator's window: `atr_ta` is NaN below its window and `ta`'s own above, ADX and Keltner are NaN, the indicator table builds on 0-5 candles, and every strategy in the menu runs on 1, 5 and 31 |
| `test_scripts_importabili.py` | 22 | that every module in `scripts/` at least imports |

`test_simulator_page.py` is the level the fault that took the simulator out of production passed
through: every function had its own tests and they all passed, while an unconditional
`load_signal_model()` prevented the page from opening. It also covers degradation without the store
and without models, which is the public service's condition.

### The model and its signals

`test_features.py` (7) · `test_labeling.py` (13) · `test_directional_change.py` (12) ·
`test_dataset.py` (14) · `test_evaluate.py` (14) · `test_validation.py` (16) ·
`test_execution.py` (7) · `test_signals.py` (10) · `test_model_discovery.py` (12)

`test_swing_target.py` (15) · `test_swing_features.py` (4) · `test_swing_signals.py` (8) ·
`test_swing_lab.py` (5) — the swing model, from target to serving.

`test_entry_trainer.py` (7) · `test_entry_signals.py` (10) · `test_entry_panel.py` (6) — the entry
model, which is the one at the head today.

`test_rl.py` (6) · `test_rl_signals.py` (8) — the RL policy.

### The strategies and the accounting

`test_confluence.py` (86) · `test_confluence_lab.py` (10) · `test_confluence_audit.py` (4) ·
`test_ai_voter.py` (3) · `test_voters.py` (13) · `test_mtf.py` (5) · `test_long_short.py` (25) ·
`test_portfolio.py` (13) · `test_rotation.py` (9) · `test_panels.py` (559) ·
`test_tuned_defaults.py` (177) · `test_strategy_sweep.py` (15)

### Costs, and «Open/Close EMA»

`test_costs.py` (14) — the commission base: `pnl.FEE_PERCENT` and its literal copy in `config` agree,
and every engine defaults to it; `maker_fills` bar by bar — an entry fills only on a later bar that
trades *through* the limit, a missed entry drops its exit, an unfilled exit goes to market at the
taker fee, and **a fill on the bar of the opposite signal stands** (dropping it read the future: it
removed the trades that reverse at once, and the maker execution beat the gross one); the windowed
comparison with buy & hold and `calmar` ·
`test_open_close_ema.py` (8) — with one length the strategy gives **exactly** the signals of the old
defective «Trend Zones» rule, checked against `ta`'s two EMAs; more votes trade less; no look-ahead ·
`test_open_close_lab.py` (2) — the bench's self-check (on candles where every limit fills, maker must
never beat gross) and the declared grid.

### «ATR Bands»: the trade book, the defensive exits and their bench

`test_trade_book.py` (23) — **the parity test**: the book's trades are the ones
`strategies.atr_buy_sell_simulation` makes, times and prices, for all three executions. It is what
replaces the hook the design wanted inside that strategy, now that the gate G lives in the book's
trace. Also: entry and exit never share a bar in either direction; `prossima_uscita` is the first
target bar from here; a penetration margin keeps a strict subset of the fills at the same prices (the
touch-versus-trade-through question of §8 item 4 is empty — over 2021-2026 on BTC 15m the two select
the identical 33,661 bars, because the band is a computed float and never ties with a low); the gate
always on changes nothing and always off trades nothing; MAE/MFE measured from the bar **after** the
entry, which is what a condition can see; a profitable trade is never called a large loser ·
`test_exit_conditions.py` (65) — **causality by truncation, cutting inside a trade**, parameterised
over all 45 cells: the candles are cut mid-trade, the frame rebuilt, and every condition must give
the same booleans up to the cut. A cut *between* trades passes even with a look-ahead, which is how
the same mistake was first written for `mtf`. Then each condition against its own sentence (C1 fires
on the Nth consecutive close, C4 at its limit or never, C9 arms on closed bars only), the three order
kinds and the fee each pays, and the rule that a market or stop exit may not pre-empt the target
inside the baseline's own exit bar — both levels are reachable in there and their order is unknown.
The gate G is read at the bar's open: an intrabar entry on the day's last bar must not see that
day's close ·
`test_atr_exit_lab.py` (10) — the bench's self-check, and everything §6 fixed before the run: the
frozen baseline, the periods, the worst-10% threshold, the 45 cells, the warm-up, the taker fee
folded into the exit price, and the windows that tile a period without ever ending inside a trade

`test_atr_filters.py` (31) — «ATR Bands»' daily filters, G and the Turtle hold. The page's strategy and
the trade book agree trade for trade with both on, in all three executions, with and without the
stop. No entry where G is closed, no target exit where the Turtle is on. The flag turns on at the
20-day high, holds through a dip and turns off at the 10-day low. A day's flag is read from the next
day's first bar. The batch backtest's `turtle=True` is the lab's ride. On by default on the page and in the batch
backtest, off in the library. The
page reads the daily candles it is given. Without them G is closed and the page says so, and the
chart's filter panel appears only when a switch is on. G as a crossover of two daily means is read by hand, one value a day, from the next day; entries only in the Turtle are a subset of the gated ones, on both sides. At 15m the page starts «ATR Bands» from the batch backtest's baseline.

`test_atr_trend_lab.py` (6) — the trend-capture lab (`scripts/atr_trend_lab.py`). With every
switch off its bar engine is the library's trade book on candles with the gate, and the batch
backtest's `libro` hook with that engine gives the same summary as without it. On hand-built
candles: the stop resting at the last bar's level fills inside the bar at the level (or at the open
on a gap), with the slip applied; the pullback buys the last bar's KAMA only while the flag is on;
the ride holds past the upper band until the flag turns off.

`test_atr_stop.py` (27) — the defensive stop of «ATR Bands». The page's strategy and the trade book
agree trade for trade with the stop on, on all three executions and both modes. On hand-built
candles: the stop fills at the next open with the taker fee, the disarm blocks entries until a high
reaches KAMA, and entries come back from the bar after. A crash while flat disarms only the ATR mode.
The stop is off in the library and on, at 6 ATR, on the page and in the batch backtest. No stop
before the ATR is seeded (with ATR 100 over KAMA 10 the two implementations once disagreed there); a
stopped trade's excursion ends at the stop's open; a trade open at the end pays the taker fee.

### The batch backtest

`test_atr_param_grid.py` (1) — the parameter grid's `--selfcheck` on synthetic candles: every cell
of a symbol starts on one bar and sees the same buy & hold, and the report reads.

`test_atr_short.py` (10) — «ATR Bands» short (`.claude/docs/atr-short.md`). The reflection mirrors
the indicators (KAMA reflects, the ATR does not change, the reflected lower band is the real upper
band). A second simulator written from the rule table on the real price, with no reflection, matches
every trade of the run bar for bar and price for price, for both variants, with stops, targets, the
down-trend Turtle and G closed all exercised. A short's net, its equity marked at the close and the
compounding by hand; each batch compounds its shorts and its benchmark is the passive short (−100% at
most). The curve is the real price with the stop above KAMA; the short offers the ATR stop only and
never trades without the daily reference. The batch chart and the page run the short side.

`test_batch_backtest.py` (29) — the windows first. Flat batches close on the calendar quarters and
halves, at the last bar before the boundary. A trade open at a boundary extends the batch to its
exit. Two variants share their batches, and an extension chains when one variant enters on the bar
the other exits. A trade still open at the end closes the last batch at the last bar. A long trade
swallows whole batches. Then the run. **The batches chain**: compounding them gives the whole curve
and buy & hold, for both lengths and both variants. Both variants are flat at every boundary, and a
batch's return is exactly the product of its trades' net. The run starts when G's 100-day mean
exists and nothing trades before. G enters only with the gate open, and the `atr` rows count exactly
the trades G kept out of. A flat batch in a falling market is won. Also: the fees per execution,
G absent without its daily reference, a later start warmed up on earlier candles, save and read
back. The command line on a store built in a temporary folder, and its `--selfcheck`. The page:
«ATR Bands» → toggle → run → save → reopen as a saved run, through `AppTest` with the store dir
monkeypatched, and the warning when the store is empty. The ATR parameter fields reach the run's
configuration, their calendar span is shown, and «Reset to the baseline» puts the defaults back. The
matched-exposure control ignores a hold on a window's start bar, which earns nothing inside it. The
summary's trade win rate, mean and median gross and worst / best batch win rate are read from every
trade and every batch, and a run saved before them still tabulates. The curve carries the candles,
the levels (the stop at KAMA − k·ATR) and the Turtle flag; the batch chart draws candles, levels and
exits by reason, shows the variant without G only when asked, and falls back to the close for a run
saved without candles. On the page the variant without G appears only with its switch on.

### The hourly rotation

`test_hourly_rotation.py` (28) — the universe loader stopping at the first Binance ban and collecting other symbol errors; the view's period by hours or by dates, the store sliced by dates; the component ranks average back to the score; BTC as a reference only is never bought; the warm-up covers every component; universe rules and defaults (UNI in, AVAX a candidate, DOGE refused);
percentile ranks; one bar's rules in `decidi` (the k/m buffer, the minimum hold only when switched on,
ineligibility exiting inside it, regime off); the daily regime readable only after its bar closes;
**no look-ahead** with a cut inside a day for five variants; capital reconciling in maker and taker;
a bear market that never trades; the maker fill bar by bar; the stop level known one bar earlier.

### The research pages and the rules read on them

`test_decomposer.py` (5) — the decomposer page, its self-checks and its reading of the store ·
`test_zone_signals.py` (6) — «Zone Signals» on the simulator's chart ·
`test_swing_structure.py` (11) — the swing hierarchy dated live never revises a decision, every exit
is pinned to the first close past the stop or exactly `HORIZON` bars, and a confirmation bar is read
whole (two of these fail on the pre-fix code: keep them) · `test_oi_zones.py` (1),
`test_winrate_folds.py` (1) — the `_selfcheck` of the two zone benches in `scripts/`.

### The data

`test_klines_store.py` (12) · `test_positioning.py` (4) — no network: the dumps are built in memory.

## Six tests to read before changing their module

They are the ones defending against a defect that is **invisible when reading the code**, and
rewriting them without understanding them is the quickest way to reintroduce it.

- **`test_mtf.py`** cuts *inside* a long bar that has already begun. A cut aligned to the boundaries
  passes even with the look-ahead reintroduced, and that is how it was written the first time.
- **`test_tuned_defaults.py`** asserts on the widget's **key**, not on the value: Streamlit keeps
  state by key, and `AppTest` rebuilds state on every run, so it would not see the real defect (the
  fields staying put when the interval changes).
- **`test_panels.py`** counts the *Voters* panel's traces against `len(VOTANTI)`: it is the only list
  in the confluence that has to be kept aligned by hand.
- **`test_model_discovery.py`** verifies that an old artifact in `models/` does **not** bring a design
  already closed with a negative result back into service. It is the name, not the branch, that
  decides what gets loaded.
- **`test_swing_signals.py`** pins the exposure rule *and what it is not*: `sign(prediction)` is the
  natural reading of a target in [−1, 1] and is measured at a loss at every threshold.
- **`test_swing_target.py`** pins `labeling.TIME_WEIGHT` — the temporal smoothing at 0.7 — against
  its two copies, `swing_trainer.PESO_TEMPO` and `trading/config.SWING_TARGET_TEMPO`. Without it the
  three drift silently, and the page draws one label while the model trains on another. It also pins
  the label's monotonicity along the leg and the fact that `swing_target(verso="avanti")` looks only
  forward, which is the yardstick every IC in the documents is scored against.

## The golden master

`test_simulator_golden.py` **must pass before a change and pass again afterwards, without being
regenerated**. Regenerating (`SIMULATOR_GOLDEN_REGEN=1 pytest tests/test_simulator_golden.py`)
accepts any behaviour difference: do it only after verifying by hand that the difference is intended,
and check that the JSON diff contains only the expected lines.

The scenarios are not interchangeable: `close_ema_crossover_simulation` demands three EMA crossovers
in sequence and only fires on a real reversal, `close_bullish_ema_simulation` only in the sideways
one. Removing a scenario uncovers strategies without any test failing.

## Lint

`ruff check src scripts tests` and `black src scripts tests`. The configuration is in
`pyproject.toml` (120-character line).
