# «ATR Bands»: the stop at the level, and catching the strong rises (2026-12-06)

Two questions from the user, after the bear-market gate G and the 6-ATR defensive stop became the
strategy's defaults (`atr-ride-exit.md` §2 E):

1. **The early exit at the level.** Can the stop be placed the way the strategy's own entries are,
   as an order resting at the last closed bar's `KAMA − k·ATR` that fills when price reaches it,
   instead of a close under the current bar's level sold at the next open? Tried at 6 and 9 ATR.
2. **The rises that are lost.** In the batches where buy & hold makes very high returns the strategy
   captures a fraction of them. The user's examples are 15-18 Dec 2017, a trade before and then +20%
   missed in two days, and 20 Apr - 10 May 2020. Two re-entries were already tried and failed: a close
   above the band, and the outer band. The aim is not to enter early. It is to recognise a rise that,
   already under way, will go on.

Everything here runs through the standard batch backtest (`batch-backtest.md`): BTCUSDT 15m, the
whole store, 3-month batches, variant `atr_g`, maker 0.02% and a taker leg on stops, 200
matched-exposure controls. The lab is `scripts/atr_trend_lab.py`. One bar engine (`percorso`)
carries every rule and is plugged into `batch_backtest.esegui(libro=...)`. With every switch off it
reproduces `trade_book.costruisci(stop="atr")` trade for trade on the real store with G. That is
asserted before every report, and `tests/test_atr_trend_lab.py` holds it together with the hook.

## 1. The stop at the level: rejected, the close stays

| rule | total | max DD | rising won | trades | stops | pctl | 2018-20 | 2021-23 | 2024-26 |
|---|---|---|---|---|---|---|---|---|---|
| no stop | +285.8% | 57.1% | 5.3% | 778 | 0 | 88.5 | +98.6% | +58.8% | +39.6% |
| **6 ATR at the close** (default) | **+354.1%** | 57.1% | 10.5% | 906 | 278 | 96.5 | +154.4% | **+70.2%** | **+28.5%** |
| 6 ATR at the level | +213.0% | 48.9% | 15.8% | 1,024 | 522 | 99.0 | +201.4% | +24.9% | +24.1% |
| 6 ATR at the level, +0.05% slip | +141.1% | 49.9% | 15.8% | 1,024 | 522 | 99.0 | +179.4% | +14.6% | +13.2% |
| 9 ATR at the close | +227.3% | 55.9% | 5.3% | 788 | 27 | 87.0 | +90.4% | +38.5% | +41.6% |
| 9 ATR at the level | +248.6% | 54.3% | 0.0% | 864 | 171 | 95.5 | +140.9% | +46.3% | +32.2% |
| 9 ATR at the level, +0.05% slip | +220.1% | 54.5% | 0.0% | 864 | 171 | 95.5 | +134.6% | +41.7% | +28.9% |

The first row with the stop reproduces the library's numbers (+354.1%, 57.1%, 96.5), which is the
engine's parity seen from the batch side.

A low touches the level about twice as often as a close ends under it: 522 stops against 278. Every
touch is a taker exit and a disarm. At 6 ATR the level stop lowers the drawdown (57.1% → 48.9%), but
it loses 40% of the total before slippage and 60% with it. The gain sits in 2018-2020 alone. 2021-23
drops from +70.2% to +24.9% and 2024-26 drops too. A rule whose sign depends on the period is not
adopted. At 9 ATR both forms are worse than 6 at the close. The 0.05% slippage is an assumption:
a stop order fills at its level or worse, and on a crash bar it is usually worse.

## 2. Where the rises went

Every bar's log return is labelled with the book's state at the previous close: in a trade, G
closed, disarmed by the stop, flat after an upper-band sale, or flat waiting for the band.
`--missed` prints it. The labels are gross and approximate (an entry inside bar k counts from k + 1).
They answer where the return went, not what the strategy earned.

Over the 39 months in which buy & hold rose 10% or more, weighted by the size of the rise:

| state | share of the rise |
|---|---|
| in a trade | 20.3% |
| **G closed** | **37.3%** |
| **flat after an upper-band sale** | **33.4%** |
| disarmed by the stop | 7.1% |
| waiting for the lower band | 1.9% |

**The intuitive hypothesis is wrong.** Waiting for a band that a strong rise never touches costs
almost nothing (1.9%). Two things lose the rises:

- **G**, 37%. These are the rallies out of a bear market, which G is built to stay out of: Oct-Nov
  2017 (before G's 100-day mean exists), Apr 2018, Jan and Apr 2020, Jul 2021, Jul 2022.
- **The upper-band sale**, 33%: sold early in a rise that went on. This is the share a re-entry or a
  ride can win back.

The two examples:

- **15-18 Dec 2017.** The trade opened on the 12th was sold at the upper band at 00:15 on the 15th
  (16,503). Price then rose +7.4% and +9.1% in two days, and the book was "after band sale" for 47.5
  of those 48 hours. The lowest low stayed 1.1-1.6 ATR **above** the lower band, so no band entry
  could happen. It went 1.4-1.9 ATR **under** the last closed bar's KAMA, though, so a limit at KAMA
  would have filled. The entry on the 17th at 18,947 came at the top and was stopped the next day,
  correctly: the decline had started.
- **20 Apr - 10 May 2020.** G stayed closed until the 30th, because BTC was under its 100-day mean
  after the March crash. The +13.4% on 29 April happened with G closed. After G opened, the strategy
  traded the whole stretch, six trades and five of them sold at the band, each a small winner. It
  held the trend in pieces rather than riding it.

## 3. Higher-timeframe trend flags

The flags are three textbook definitions on BTC's daily bar. Their parameters are the standard ones
and were not swept. Each is decided at the daily close and read at the 15m bar's open on the last
closed day (`mtf.align_to_lower`, the same route as G):

- `turtle`: on at a close at the 20-day high, off at a close at the 10-day low (Donchian 20/10);
- `stack`: close > EMA20 > EMA50, EMA20 rising, ADX(14) > 25;
- `tsmom`: the close above the close 28 days earlier (time-series momentum).

`--flags` asks the user's question directly. On days when a rise has begun (trailing 5-day return
above +10%), does the flag separate the rises that go on? Average forward return over 20 days, flag
on against flag off:

| period | turtle on / off | stack on / off | tsmom on / off |
|---|---|---|---|
| 2018-2020 | +7.5% / −1.7% | +11.2% / −0.3% | +6.0% / +1.6% |
| 2021-2023 | +3.8% / **+6.7%** | +2.5% / **+6.8%** | +4.2% / **+5.0%** |
| 2024-2026 | +6.5% / −5.3% | +4.7% / +6.8% | +7.4% / −10.7% |

**As a forecast, no flag is reliable.** All three invert in 2021-2023, and the "off" samples are small:
on these days the flags are on 72-93% of the time, with only 22-102 days on per cell. On days with G
open, turtle and stack separate in 2018-2020 (+10.8% vs +1.6% over 20 days) and much less afterwards.

## 4. The flags wired in

Three uses of the flag, each acting **only while the flag is on**. This answers the user's objection
to the plain ride (`atr-ride-exit.md` §2 B), which changed every band exit:

- **ride**: the upper band does not sell. The trade ends at the 6-ATR stop, which follows KAMA up
  like a wide trailing stop, or at the first band touch after the flag turns off;
- **pullback**: a touch of the last closed bar's KAMA buys (a limit, maker), without waiting for the
  lower band. This is the re-entry the Dec 2017 example asks for;
- **G override**: the flag admits entries with G closed. This is the rally out of a bear market.

BTCUSDT 15m, 3-month batches, `atr_g`:

| rule | total | max DD | rising won | capture | exposure | pctl | 2018-20 | 2021-23 | 2024-26 |
|---|---|---|---|---|---|---|---|---|---|
| baseline (6 ATR at the close) | +354.1% | 57.1% | 10.5% | 0.2 | 20.8% | 96.5 | +154.4% | +70.2% | +28.5% |
| **turtle: ride** | **+2,892%** | **53.0%** | 11.1% | 0.6 | 32.7% | 98.5 | +480.8% | +197.9% | +27.0% |
| turtle: pullback | +344.9% | 55.8% | 10.5% | 0.2 | 28.1% | 98.5 | +158.0% | +18.9% | +28.8% |
| turtle: ride + pullback | +2,530% | 55.0% | 11.1% | 0.5 | 36.9% | 98.5 | +348.5% | +158.3% | +39.6% |
| turtle: pullback + G override | +237.9% | 54.4% | 10.5% | 0.3 | 34.4% | 96.5 | +238.0% | −28.7% | +24.6% |
| turtle: ride + pullback + G override | +2,040% | 57.6% | 16.7% | 0.6 | 45.3% | 98.0 | +438.1% | +62.6% | +50.5% |
| **stack: ride** | **+2,377%** | 56.1% | 10.5% | 0.5 | 30.6% | 98.5 | +558.0% | +147.7% | +11.6% |
| stack: pullback | +279.5% | 64.8% | 10.5% | 0.2 | 26.7% | 98.5 | +156.3% | +9.6% | +37.3% |
| stack: ride + pullback | +1,428% | 66.2% | 10.5% | 0.5 | 33.8% | 98.0 | +397.1% | +83.1% | +18.1% |
| **tsmom: ride** | **+3,971%** | 66.0% | 16.7% | 0.7 | 37.0% | 98.5 | +567.6% | +288.3% | +23.9% |
| tsmom: pullback | +132.5% | 71.0% | 10.5% | 0.2 | 30.7% | 93.5 | +69.4% | +20.4% | +16.0% |
| tsmom: ride + pullback | +3,168% | 72.7% | 11.1% | 0.7 | 42.9% | 98.5 | +306.7% | +236.4% | +48.6% |

(The G-override rows of stack and tsmom are in the lab's output. They are worse than the
pullback-only rows above them, with a drawdown of 65-80%.)

ETHUSDT 15m, same batches. The flags and G still read BTC's daily bar:

| rule | total | max DD | rising won | pctl | 2018-20 | 2021-23 | 2024-26 |
|---|---|---|---|---|---|---|---|
| baseline | +1,228% | 56.8% | 9.5% | 97.0 | +21.4% | +332.5% | +85.5% |
| **turtle: ride** | **+8,124%** | **53.0%** | **28.6%** | 98.5 | +374.7% | +270.9% | +221.0% |
| **stack: ride** | **+4,351%** | 55.0% | 19.0% | 98.0 | +404.2% | +207.2% | +97.5% |
| **tsmom: ride** | **+31,636%** | 57.7% | 33.3% | 99.0 | +613.3% | +523.4% | +269.8% |
| turtle: pullback | +460.0% | 67.8% | 9.5% | 95.0 | −13.5% | +220.2% | +42.8% |
| turtle: ride + pullback + G override | +4,240% | 60.6% | 28.6% | 97.5 | +344.1% | +102.7% | +197.4% |

### 4.1 Reading

- **The ride works, the pullback and the G override do not.** The pullback adds 400-600 trades and
  lowers the total on both assets. On BTC it cuts 2021-2023 by more than half with every flag. Buying KAMA in a trend is buying every dip
  in it, and most dips continue down to the band anyway. The G override brings back the
  bear-market rallies together with the bear market. Its 2021-23 on BTC is −28.7% with turtle, and
  its drawdown reaches 76-80% with tsmom. G is right to stay closed, even if 37% of the rise is lost
  behind it.
- **The ride is not one lucky cell.** It wins with all three flags, on both assets, in 2018-2020 and
  2021-2023 on BTC. It lowers or keeps the drawdown with turtle and stack, and the
  matched-exposure percentile rises (96.5 → 98.5 on BTC, 97.0 → 98.5-99.0 on ETH). It is not a few
  trades either. Without its five best trades the BTC turtle ride is still +534%, against +161% for
  the baseline without its own five best. Those best trades come from six distinct rises: Nov-Dec
  2017, May-Jun 2019, Dec 2020, Feb 2021, Jan and Oct-Nov 2023, Nov 2024.
- **What makes it work is the exit, not the forecast.** §3 shows the flags do not forecast the next
  20 days reliably. The ride does not need them to. It needs them to keep the position while a trend
  lasts. The 6-ATR stop then ends the trade at a mean of −0.03% when the trend turns, against +1.45%
  for the band exits. The payoff becomes asymmetric: many small stops and a few rises held for weeks.
- **Where it does not help.** BTC 2024-2026 is flat or a little worse (+27.0% / +11.6% / +23.9%
  against +28.5%). So is ETH 2021-2023 with turtle and stack (+270.9% / +207.2% against +332.5%).
  The rising batches won rise a lot on ETH (9.5% → 19-33%) and little on BTC (10.5% → 11-17%). On
  BTC most of the remaining gap is G's (§2), which no ride can win back.

### 4.2 What this is, and what it is not

- **A candidate, not a result.** Fifteen variants were measured on BTC and the same fifteen on ETH,
  with nothing held out: the flags were chosen after the diagnosis of §2 was read on the same store.
  What argues against the luck of one cell is that the parameters are textbook and were not swept,
  and that all three flags agree on the sign. Picking *one* flag would add a choice among three made
  on the same data.
- **Turtle is the conservative choice** if one has to be wired in. It has the lowest drawdown on both
  assets (53.0% / 53.0%, against 57.1% / 56.8% for the baseline). tsmom earns more but its BTC
  drawdown is 66%. This preference is stated here, before any new data is read.
- **What would make it a result:** the same ride, with the flag declared, on the other 13 symbols of
  the store and in 1-month batches (`atr_param_grid.py` already loops them), without touching the
  flag's parameters. The driftless random walk is not the right null here, because the ride's claim
  is about return, not drawdown. The matched-exposure percentile is reported above.
- **The page's default since 2026-12-06** (§6, user's decision): «ATR Bands» on the page and in the
  batch backtest is ATR + G + Turtle with the stop. That is a decision about what to show, not a
  measurement: the evidence is still the two assets above, and the other 13 symbols remain the test.

## 5. The four combinations on BTC

The same run, BTCUSDT 15m, 3-month batches, all four with the 6-ATR stop. «Turtle» is the ride
while the flag is on. `batch_backtest.esegui` with `turtle=True` gives these numbers exactly, and the
lab's engine gives the same:

| | total | max DD | batches won | rising won | falling won | exposure | trades | pctl | 2018-20 | 2021-23 | 2024-26 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ATR | +59.5% | 75.7% | 59.5% | 26.3% | 94.4% | 38.3% | 1,663 | 70.5 | +75.8% | −7.9% | +20.8% |
| ATR + G | +354.1% | 57.1% | 48.6% | 10.5% | 88.9% | 20.8% | 906 | 96.5 | +154.4% | +70.2% | **+28.5%** |
| ATR + Turtle | +1,164% | 71.7% | 54.1% | 27.8% | 78.9% | 53.3% | 1,233 | 99.0 | +386.7% | +45.3% | +31.3% |
| **ATR + G + Turtle** | **+2,892%** | **53.0%** | 48.6% | 11.1% | 84.2% | 32.7% | 573 | 98.5 | **+480.8%** | **+197.9%** | +27.0% |

Buy & hold over the same batches is +556.2%. The two filters do different jobs and add up. G takes
out the bear market and the drawdown with it. The Turtle holds the trends and multiplies the
return, but alone it leaves the drawdown at 72%. In the full strategy, 96 trades out of 573 last
more than three days. They net +4.9% on average and carry more than the whole log return, because
the rest net a little below zero together. The cost is in the falling batches: 88.9% → 84.2% won,
because holding a trend sometimes means staying in for the start of the fall, until the stop.

## 6. In the page

Picking «ATR Bands» shows two switches under the defensive stop, both **on by default** since
2026-12-06 (user: the strategy on the page is ATR + G + Turtle with the stop):

- **Bear-market gate G**: no new entry while BTC's daily close is under its 100-day mean;
- **Turtle trend hold**: no sale at the upper band while BTC's daily close is in a Turtle trend.

Both read **BTC's** daily bar, the last one closed, whatever the asset on the chart. That is how they
were measured, ETH included. With either on, the page fetches BTC's daily candles from
`ATR_FILTER_WARMUP_DAYS` (150) before the first candle to the last one (`simulator.giornaliere_filtri`,
cached, day-rounded ends). If the exchange refuses them, the page says so: G stays closed, so no trade
opens, and the Turtle stays off. A panel under the chart, *Filters: G (1) · Turtle hold (2)*, draws
each filter where it is on. Without it, a missing entry or a band touch that does not sell could not
be explained from the chart.

The two filters reach the strategy as one boolean per bar: `atr_buy_sell_simulation(ingresso=,
tieni=)` in all three executions, and `trade_book.costruisci(regime=, tieni=)` for the batch backtest.
The flag lives in `exit_conditions` (`turtle_giornaliero`, `bandiera_turtle`, next to `gate_orso`),
and the lab now uses it too. The batch backtest has `Configurazione.turtle` (the view's «Turtle trend
hold» checkbox, on by default; `--no-turtle` on the command line turns it off), applied to both
variants. A run saved before it reads back with `turtle = False`. The library keeps the plain rule
(`ingresso=None, tieni=None`), so the golden master and the sweeps are unchanged, and
`scripts/atr_param_grid.py` pins `turtle=False` to stay reproducible. The tests never reach the
exchange: `tests/conftest.py` fakes BTC's daily candles for every test. `tests/test_atr_filters.py`
keeps the strategy, the trade book and the lab equal and pins the flag.

The page counts **closed** trades. A trade the Turtle is still riding at the end of the window is not
in the table or in the totals.

## 7. How to run it

```bash
.venv312/bin/python -m scripts.atr_trend_lab --selfcheck                  # engine = library, random walk
.venv312/bin/python -m scripts.atr_trend_lab --early                      # §1
.venv312/bin/python -m scripts.atr_trend_lab --missed --flags             # §2, §3
.venv312/bin/python -m scripts.atr_trend_lab --variants                   # §4, BTC
.venv312/bin/python -m scripts.atr_trend_lab --variants --simbolo ETHUSDT # §4, ETH
```

Each stage takes a few minutes on the whole 15m store. `--early` and `--variants` assert the engine
against the library on the real store before printing.
