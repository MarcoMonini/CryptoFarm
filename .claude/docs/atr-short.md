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

## 4. Results (2026-12-07, `python -m scripts.atr_short_lab`)

Store to 2026-12-03 (BTCUSDT has a 30-day hole in November 2026). Fees as the long, no funding.

**The trades are what the rules say.** Two independent checks:

- `tests/test_atr_short.py` runs a second simulator written from §1 on the real price, with no
  reflection, and every trade of the run matches it — entry and exit bar, both prices, the reason —
  for both variants, with stops, targets, the Turtle and G all exercised;
- `scripts.atr_short_lab.audit` checks every trade of the real run against its candles: the entry
  fills inside its bar at the previous upper band or the open on a gap up, a stop covers at the open
  after a close above `KAMA + 6·ATR`, a target at the previous lower band, no cover at the band while
  the Turtle is on, no «+ G closed» short with G open, no overlap, the net matches the short's
  formula. **23,588 trades over 15 symbols, zero violations.**

### 4.1 The criterion: **not passed**

| BTCUSDT 15m, short + G closed | value | |
|---|---|---|
| 1. whole run, compounded | **+33.1%** (buy & hold +556%) | pass |
| 2. halves | 2017-2020 +30.6%, 2021-2026 **+1.9%** | pass |
| 3. median batch with a trade | 3 m **−1.70%**, 6 m **−1.73%** | **fail** |
| 4. when percentile | 97.5 | pass |
| max drawdown · trades · exposure | 55.6% · 549 · 26.0% | |

ETHUSDT confirms criterion 1 (+121.0%) and the percentile (98.0), but the second half is −36.1%.
**Condition 3 fails, so the short does not pass as declared.** The typical batch with a trade loses;
the run is positive because a few deep bear batches carry it. By year: 2018 +63.7% and 2022 +45.7%,
the two bear markets; 2020 −34.9%, 2023 −15.1%, 2024 −22.7%, 2025 −11.3%, the years G flipped and the
market went on up.

Across the store (reported, not judged): **6 of 15 symbols positive** (BTC, ETH, ADA +273%, DOT +284%,
LINK +4.7%, LTC +183%), 9 negative, five of them worse than −40%. The short **without** G loses on 14 of
15 (BTC −84.7%), so the regime is what makes the rule tradeable at all.

### 4.2 What decides it

| BTC, short + G closed | trades | win rate | mean net | compounded | median bars |
|---|---|---|---|---|---|
| cover at the lower band | 272 | 85.7% | +1.21% | +2,466% | 59 |
| defensive stop | 276 | 14.9% | −1.00% | −95.4% | 70.5 |
| still open at the end | 1 | | +11.44% | | |
| held by the Turtle (any exit) | 102 | 44.1% | +1.56% | +282% | 435.5 |

- **The stop closes half the shorts — and half the longs.** The first reading here called this a
  short-side asymmetry. It is not one: with the Turtle the long closes 48.5% of its trades at the stop
  and the short 50.3%. What differs is what a stop costs, −0.03% a trade on the long (mostly the trailing
  exit of a Turtle-held run) against −1.00% on the short. The cause is in `atr-regimes.md` §2: BTC's
  bear regime has no arithmetic drift, so there is no run for the stop to trail.
- **The worst trade is a gap through the stop**: 2019-10-26, −16.5% in five bars, the +40% day.
  A short's loss has no floor and the stop fills at the next open.
- **The Turtle helps**: the 102 shorts it held past the lower band compounded +282%.
- **The percentile does not say "profitable" here.** The short alone also sits at 90.5 while losing
  84.7%: the control shifts the holds over a nine-year bull run, so any short placed in falling stretches
  beats shorts placed at random. It says the timing is better than random, not that it makes money.
- **The passive short is wiped out** (−100%) in every batch where the price doubled, so its chained
  total is −100% and only the per-batch comparison is informative. Won against it: 54% of 3-month
  batches, 95% of the rising ones, 11% of the falling ones.

### 4.3 Where it stands

A short that is profitable over nine years on BTC and ETH and loses on most of the other thirteen,
whose typical batch loses, and which has not paid funding yet: **not a candidate as declared**. What
is left to decide is the user's: whether it is worth measuring the combined book (the short only
matters as a complement to the long in G-closed stretches, where the long is flat), or funding first,
which can only make it worse.
