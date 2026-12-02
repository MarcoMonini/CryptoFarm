# Open/Close EMA, maker costs and a benchmark that does not depend on the start date

Branch **`claude/relaxed-planck-lna6pp`**, 2026-12-01. Three decisions taken with the user and one
strategy brought back. **Nothing in this document is measured on real candles yet**: the remote
session has no store and cannot reach Binance. What is here is the code, the tests, and a grid
declared before looking, so that the measurement on the user's machine cannot be steered by its own
results.

## 1. Why the old benchmark was set aside

Every verdict until now compared a strategy with buy & hold over **one** long window. That number
is decided by the start date: from 2017-01-01 BTC did +7,947%, and no strategy that is out of the
market part of the time can be expected to beat that, whatever its timing is worth. The user's
objection, verbatim in spirit: you cannot be asked to beat the asset bought at a fixed date before a
historic rally.

The replacement, in `trading/pnl.py`:

| function | what it answers |
|---|---|
| `finestre_contro_buy_hold(equity, closes, index, freq)` | strategy and buy & hold return **per calendar window** (`"MS"` month, `"6MS"` semester), each window restarting from the previous window's end. Windows do not overlap, so they can be counted |
| `sintesi_contro_buy_hold(windows)` | median excess, share of windows won, **upside and downside capture** — the strategy's mean return in rising (falling) windows over the asset's. Without the split, bull windows reward buy & hold by construction |
| `calmar(equity, index)` | CAGR over maximum drawdown |

The matched-exposure random control stays: it is the test of whether the *when* is skill. The
windows answer a different question — whether using the strategy is worth it against doing nothing.

## 2. Costs: the maker fee as the base, and the fill model that keeps it honest

**Decision (2026-12-01, with the user): the base commission is 0.02% per side**, the Binance USD-M
futures maker fee at VIP 0 (0.018% paying in BNB), in place of the 0.1% spot taker used so far.
Sources checked that day, all third-party and to be re-verified on binance.com before going live:
Binance spot VIP 0 is 0.1% maker and taker (0.075% with BNB); USD-M futures 0.02% maker / 0.05%
taker; Binance.US has 0% maker but serves US residents only; MEXC advertises 0% futures maker on
the web, with API rates reported higher — and a bot trades through the API.

- `pnl.FEE_PERCENT = 0.02` is the single source. `config.FEE_PERCENT` is a literal copy, because
  `config.py` imports nothing by design; `tests/test_costs.py::test_fee_constants_agree` pins them.
- **The page** has a *Fee per leg %* field in the single-asset view, starting at 0.02. It used to
  hardcode 0.1 with no widget. The rotation view's fee also starts at 0.02.
- **The strategy benches follow**: `strategy_sweep` (was 0.1), `strategy_lab`, `confluence_lab`,
  `meta_gate` (were 0.05), `cross_section` through `rotation`. Every number written in the
  documents before this date was measured at the old cost and reproduces with `--fee 0.1` or
  `--fee 0.05`.
- **The model strand does not follow**: `entry_trainer`, `rl_trainer` and `swing_lab` keep the cost
  their artifacts were trained and measured with. The entry model's threshold is a net return at
  0.2% a round trip; changing the cost there means retraining, not editing a constant.

**The maker fee alone would be the opposite mistake.** The engines fill at the signal price, so a
maker fee with no fill model charges the maker cost *and* assumes the taker's certain execution.
For a momentum rule that is the worst case: a limit order fills when price comes back — on the
trades that go wrong — and misses the ones that leave at once. `pnl.maker_fills` rewrites a list of
alternating signals as limit orders:

- an entry at price `p` fills on the first of the next `patience` bars whose low goes **below** `p`
  (`through=True`: touching is not enough, there is a queue in front). If it does not fill, the
  trade does not exist and its exit is dropped (`entry_fallback="skip"`), or it is taken at market
  at the last waiting bar (`"taker"`);
- an exit fills if the high goes above `p`; otherwise it closes at market — an exit cannot be
  skipped;
- an opposite signal arriving before the entry fills cancels both;
- the taker surcharge (`TAKER_FEE_PERCENT - FEE_PERCENT`, 0.03%) is folded into the fill price, so
  the existing engines keep one fee and their signatures.

**A defect found by measuring, the same day.** The first version cancelled the entry when the
opposite signal arrived on the **same bar** the limit filled. That bar's fill happens *inside* the
bar, before the close that produces the opposite signal, so cancelling it read the future — and it
removed exactly the trades that reverse at once, the losers. On a nine-year random walk the maker
execution came out at **+67.8% against −49.4% for the gross one** on the same signals, which is
impossible: on those candles every limit fills at its own price, so maker must be gross minus fees.
Fixed (`j <= t_opposto`), pinned by `test_a_fill_on_the_bar_of_the_opposite_signal_stands`, and the
bench's self-check now asserts that maker never beats gross on candles where every limit fills.

## 3. Open/Close EMA

The defective «Trend Zones» compared `EMA20` with a column called `EMA200` that was the EMA of the
**open** over the same window (`backtest-strategie.md` §8, fixed in `strategie-nuove.md` §1). That
defect measured something: on BTC 15m 2017-2026 it made **+10,672% at zero commission** and lost
everything at 0.1% per side, with ~680 trades a year, i.e. **~0.07% gross per trade**. At 0.04% per
side the measurement says −43.7%, and the arithmetic from the gross figure gives −44%, so the
per-trade reading is consistent. At 0.02% the same arithmetic gives roughly +900% over 9.65 years —
**an extrapolation, not a measurement**, and before any fill model.

Since the EMA is linear, `EMA(close, n) − EMA(open, n) = EMA(close − open, n)`: the rule is long
while **the exponentially weighted mean candle body is green**. `strategies.corpo_medio` computes it
in basis points of the close; `strategies.open_close_ema_simulation` trades it:

- up to three lengths vote; each votes up while its mean body is positive;
- enter when at least `voti_ingresso` vote up, exit when `voti_uscita` or fewer do. A lower exit
  count is hysteresis and is the structural lever against trading frequency;
- one length with the defaults is **exactly** the old rule: `tests/test_open_close_ema.py` checks
  the signals against `ta`'s two EMAs for three lengths.

On the page it is **«Open/Close EMA»**, with a *Mean candle body (bp)* panel and five fields:
three lengths (0 switches one off), votes to enter, votes to exit. Starting values are one length
of 10 with 1/0 — the original rule, not a recommendation. It is not in `tuned_defaults` because it
has not been measured.

## 4. The measurement, declared before running it

`scripts/open_close_lab.py`. Fixed in the code, and pinned by `tests/test_open_close_lab.py`:

- **grid**: lengths 5, 10, 20, 50, 100, 200 alone; (10, 50), (20, 100); (5, 20, 80), (10, 40, 160),
  (20, 80, 320); vote rules *all in / out at first dissent*, *all in / out when none*, *majority in
  / out when none* — **21 configurations** per interval;
- **intervals** 15m, 1h, 4h, 1d; **symbols** the fifteen of `klines.DEFAULT_SYMBOLS`;
- **periods**: discovery 2018-2022, confirmation 2023 → 2026-08-19, **forward** after 2026-08-19.
  Length 10 on BTC 15m has already been seen over the whole history, so for that cell only the
  forward window is clean;
- **four executions, always all of them**: `lordo` (zero fee, at the close: is there a signal?),
  `taker` (0.05% at the close: a market order), `maker` (0.02%, limit orders through
  `maker_fills`, missed entries dropped), `maker_ripiego` (missed entries taken at market);
- **reading**: per configuration, the median across symbols of trades a year, gross per trade,
  Calmar, monthly and semestral windows against buy & hold (median excess, windows won, up/down
  capture), and how many symbols end the period in profit;
- **the *when***: on `lordo`, the same position series shifted as a block by a random offset, 200
  draws. It keeps exposure, trade count and durations; only the timing changes;
- **transfer**: Spearman between the discovery rank and the confirmation rank, per interval. Below
  zero, picking the best configuration is worse than picking one at random, as already measured
  on the rotation (−0.69).

**Criterion, declared now.** A configuration is worth keeping only if, in confirmation and under the
`maker` execution, at least 10 of 15 symbols end in profit, the semestral windows won are ≥ 50% or
the downside capture is ≤ 0.5 with upside capture ≥ 0.5, and the *when* sits at or above the 95th
percentile. The selection is made on discovery by median rank across symbols, never by the
maximum, and the forward window is read once, after the choice.

```bash
.venv312/bin/python -m cryptofarm.data.klines --update              # the store, first
.venv312/bin/python -m scripts.open_close_lab --selfcheck           # runs anywhere, ~5 s
.venv312/bin/python -m scripts.open_close_lab --interval 4h         # one interval, fifteen symbols
.venv312/bin/python -m scripts.open_close_lab --all-intervals       # 15m is the slow one
```

Output: `reports/open_close_<interval>.csv` (one row per symbol × configuration × execution ×
period) and `_sintesi.csv` (medians across symbols), plus a printed table per interval and period
sorted by the maker Calmar.

## 5. What to expect, and what would be suspicious

- at 15m the gross edge per trade (~0.07%) is about the round-trip maker cost plus the fill
  penalty: **expect the maker execution to be far below the gross**, and the missed-entry count to
  be large. If maker comes out close to gross, check the fill model before celebrating;
- longer lengths and the hysteresis vote rules cut trades; this project has measured many times
  that cutting trades improves the net, so an improvement there is expected and is not evidence of
  a signal on its own — the *when* percentile is;
- a *when* percentile far above 95 on every configuration would be the first thing to audit for
  look-ahead, not the first thing to report.
