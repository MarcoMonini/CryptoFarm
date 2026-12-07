# «ATR Bands» short: the mirror of the main strategy, measured alone (2026-12-07)

The user's idea: the main strategy (ATR Bands long + G + Turtle hold + defensive stop) is blocked
while BTC is under its daily 100-day mean. **The inverse strategy trades only there, short, with
every rule mirrored.** It is measured **alone**: no long trade, no shared capital, no trade the long
strategy left open when G closed. The combined book comes later (user, 2026-12-07).

This document was written and committed **before** the first run on the store. §3 is the pass
criterion; §4 onwards is filled in after the run and must not move §3.

## 1. The rules

Parameters are the long baseline, unchanged: KAMA 96 (2/30), ATR 32 × 3, stop 6 ATR, Turtle 20/10,
G on BTCUSDT's daily close against its 100-day mean, execution «Previous bar's band».

| rule | long (the main strategy) | short (the mirror) |
|---|---|---|
| regime G | entries only while BTC's last closed daily close is **above** its 100-day mean | entries only while it is **at or under** it (G closed). With no daily reference, the short never trades, as the long |
| entry | buy limit resting at the previous bar's lower band `KAMA − 3·ATR`; fills when the low reaches it, at the band or at the open on a gap down | **sell limit resting at the previous bar's upper band `KAMA + 3·ATR`**; fills when the **high** reaches it, at the band or at the open on a **gap up** |
| exit (target) | sell limit at the previous bar's upper band | **buy-to-cover limit at the previous bar's lower band**, at the band or at the open on a gap down |
| defensive stop | a close under `KAMA − 6·ATR`, sold at the next open (taker) | a close **above `KAMA + 6·ATR`**, covered at the next open (taker) |
| disarm | after the stop, no entry until a high reaches the last closed bar's KAMA; a close that deep disarms even when flat | after the stop, no short until a **low** reaches KAMA; a close that high disarms even when flat |
| Turtle hold | flag on BTC's daily close: on at the 20-day highest close, off at the 10-day lowest; while on, the upper band does not sell | **down-trend flag: on at the 20-day lowest close, off at the 10-day highest**; while on, the lower band does not cover |
| after the Turtle turns off | nothing happens at once: the trade closes at the next target touch or at the stop | the same: the short covers at the next lower-band touch or at the stop |
| fees | 0.02% maker on band fills, 0.05% taker on stops and on a trade still open at the end | the same. **No funding in this round** (user: one step at a time) |

Unchanged: G gates entries only (a short open when G reopens runs on), the Turtle never touches
entries or the stop, entry and exit never share a bar.

**How it is built.** The short is the long rule on the price **reflected** around a constant,
`P' = 2M − P` with `M` the highest high of the store: high and low swap, KAMA reflects (its recursion
is affine), the ATR is unchanged, so the lower band of `P'` is the reflection of the upper band of
`P`, every touch, fill, stop and disarm maps to its mirror, and the 20-day high of `P'` is the 20-day
low of `P`. The trade book, the three executions, the stop and the Turtle are the long code, already
tested. Only the money is computed on the real price. Two things do **not** survive the reflection
and are not offered: the percentage stop (a percentage of `P'` is not a percentage of `P`) and any
rule that reads the price as a ratio. A separate simulator, written from the table above on the real
price with no reflection, must give the same trades bar for bar (`tests/test_atr_short.py`).

**Money.** All in on every trade, gains reinvested, leverage 1. A short of the whole account `C` at
entry `E`, covered at `X`: equity `C · (2 − f_in − X/E · (1 + f_out))`, marked at a bar's close `c`
as `C · (2 − f_in − c/E)`. Gross per trade `1 − X/E`. The loss has no floor in principle; the stop
bounds it in practice.

## 2. What it is compared with

- **The passive short of each batch** (user): short at the batch's first close, covered at its last,
  `1 − last/first`, no fee. It replaces buy & hold as the batch benchmark: won = strategy − passive
  short > 0. It is a weak benchmark in rising batches (the strategy is flat, the passive short
  loses), so it is read **apart in rising and falling batches**, as buy & hold is for the long.
- **Cash**: a batch with a positive return made money.
- **Buy & hold** stays on the whole-run chart (user).
- **The same short without G** (`atr` variant): the band rule shorting whenever it touches. A control,
  not a candidate.
- **Matched exposure**: the same short holds shifted in block over the run (`percentile_quando` on
  the inverted price), so 50 is chance.

## 3. Pass criterion (declared before the run)

Primary: **BTCUSDT 15m, the whole store**, variant «short + G closed», Turtle and stop on, maker fees,
no funding. It passes only if **all four** hold:

1. the compounded net over the whole run is **above zero**;
2. it is above zero **in each half** taken alone, 2017-2020 and 2021-2026 (the batches of each half
   chained), so one bear market cannot carry it;
3. the **median return of the batches that hold at least one trade is above zero**, at 3 and at 6
   months;
4. the matched-exposure percentile of the whole run is **at least 80**.

Confirmation: **ETHUSDT 15m**, criterion 1 with the same sign and percentile at least 50. The other
thirteen symbols are reported, not judged. Nothing is tuned: if it fails, the parameters are not
moved to make it pass here, which is what the in-sample / out-of-sample measurements of this project
say does not transfer.

Then funding, in a second step, on whatever is left.
