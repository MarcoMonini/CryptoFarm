# «ATR Bands»: why the short is not the long's mirror, and G as a moving-average crossover (2026-12-07)

The short (`atr-short.md`) mirrors every rule of the long and lands nowhere near it: BTC +33% against
+2,892% for the long over the same store, a win rate around 50%, about 0.1% gross per trade. The
user's question: setting aside the obvious answer (the asset drifts up), **what went wrong?** A short
gated on the bear regime should have isolated the down-trends and ridden them. Two follow-up
questions: should the short only trade while the down-trend Turtle is on, and should G be a crossover
of two daily means (50/100, 50/200, 100/200) rather than the close against its 100-day mean?

§2 is the diagnosis. It is descriptive: it chooses nothing. §3 declares the crossover test before it
is run. §4 holds its results.

## 1. What is compared

Every number is BTCUSDT and ETHUSDT 15m, from the local store to 2026-12-03, at the page's defaults:
KAMA 96 (2/30), ATR 32 × 3, «Previous bar's band» execution, the 6-ATR stop with its disarm, maker fees.
The regimes are always read on **BTC's** daily close, on the last closed day. The daily tables use the
asset's daily close-to-close return, with the position taken the day after the signal and no fees.
They start where every regime can decide (2018-03-05, the first day BTC's 200-day mean exists). Scripts
for §2 are scratch: the numbers can be regenerated with `scripts.atr_regime_lab --diagnosi` (§3).

## 2. The diagnosis

### 2.1 The 15m rule has no direction and almost no edge, on either side

The band rule alone (no G, no Turtle, stop on) on BTC:

| | trades | win rate | gross / trade | net / trade | compounded |
|---|---|---|---|---|---|
| long | 1,663 | 61.1% | +0.12% | +0.07% | +59.5% |
| short | 1,705 | 57.5% | −0.01% | −0.06% | −80.3% |

Split by G's state at the entry, still with no G filter:

| BTC, plain rule | G open | G closed |
|---|---|---|
| long, gross / trade | **+0.26%** | −0.05% |
| short, gross / trade | −0.09% | **+0.08%** |

Read as `long = e + d`, `short = e − d` (e the rule's own edge, d the drift picked up while holding):

| | own edge e | drift d per trade |
|---|---|---|
| BTC, G open | +0.085% | **+0.175%** |
| BTC, G closed | +0.015% | **−0.065%** |
| ETH, G open | +0.14% | **+0.25%** |
| ETH, G closed | +0.015% | **−0.045%** |

The band rule is a short-horizon mean reversion. Its own edge is a few hundredths of a percent, under
the 0.04-0.07% a round trip costs. **What a trade earns beyond that is the daily drift it holds
through.** In G-open stretches that drift is +0.18-0.25% per trade. In G-closed stretches it is three
to five times smaller and of the opposite sign. The 50% win rate and ~0.1% gross are what the long
looks like too once its drift is taken away: the same rule without G and the Turtle wins 61% of its
trades and grosses 0.12%.

### 2.2 The long's return is the Turtle, i.e. the daily drift held for weeks

| BTC, ATR + G + Turtle | trades | compounded |
|---|---|---|
| long, held past the band by the Turtle | 169 | **+1,298%** |
| long, every other trade | 404 | +114% |
| short, held past the band by the down-trend Turtle | 147 | +58.9% |
| short, every other trade | 402 | −16.3% |

The long makes 1.56% a Turtle-held trade in log terms, and the short makes 0.31%. Neither side's
band trades are where the money is. The difference between the two strategies is the difference between
what an up-trend and a down-trend of BTC's daily close carry.

### 2.3 BTC's bear regime is a variance regime, not a drift regime

This is the answer to "it should have isolated the down-trends". On a chart, G-closed stretches fall:
their mean daily **log** return is negative. But a log return is the arithmetic return minus half the
variance, and crypto's variance is large. The arithmetic return is what a short earns before the
variance it pays itself. Mean daily return over the days each regime is on:

| BTC, daily | days on | arithmetic | t | log | σ²/2 |
|---|---|---|---|---|---|
| G open (close > SMA100) | 53% | **+22.0 bp** | 2.9 | +17.2 bp | 4.8 bp |
| G closed | 47% | **−2.8 bp** | −0.3 | −9.0 bp | 6.0 bp |
| Turtle up on | 40% | **+25.2 bp** | 2.9 | +20.5 bp | 4.8 bp |
| Turtle down on | 32% | **−1.1 bp** | −0.1 | −8.6 bp | 7.2 bp |

Across all 15 symbols (each asset's own return, BTC's regime), the median is:

| | G open | G closed | Turtle up | Turtle down |
|---|---|---|---|---|
| arithmetic bp | **+28.3** | **−3.5** | **+31.2** | **+14.2** |
| t | 2.1 | −0.3 | 2.3 | 0.7 |

- **The bear regime has no drift to harvest.** G-closed stretches lose −9 bp a day in log terms, but
  −6 bp of that is variance drag. The arithmetic drift is −2.8 bp, statistically zero. Compounded, a
  short earns about −(arithmetic) − σ²/2 = +2.8 − 6.0 ≈ **−3 bp a day**. A long earns +22 − 4.8 ≈
  +17 bp a day in its own regime. The price "falls" in a bear market mostly by swinging, and a short
  pays the swings as much as a long does.
- **Down-trends in crypto do not persist; up-trends do.** After a 20-day closing low, BTC's
  next-day mean is −1.1 bp. On the median symbol it is +14 bp: breakdowns are followed by bounces.
  After a 20-day closing high it is +25 bp on BTC and +31 bp on the median symbol. Time-series
  momentum in this market runs one way. The symmetric Turtle finds a real trend on the way up and
  noise on the way down.
- **Passive versions, no 15m rule at all** (no fees), BTC: short only while G is closed, rebalanced
  daily, **−37%**; held through each G-closed episode, +57%. Short only while the down-trend Turtle
  is on: **−30%** (ETH −24%). Long only while G is open: +1,688%.

So the mirror did exactly what it was built to do. **Its inputs are not symmetric.** G and the Turtle
were adopted because, on the long side, they select stretches with strong positive drift. Their
complement is not a stretch with negative drift. It is a stretch with no drift and more variance.

### 2.4 What is *not* the cause

- **The stop.** `atr-short.md` §4.2 read "the stop closes half the shorts" as a short-side asymmetry.
  It is not one. The long with the Turtle closes 48.5% of its trades at the stop and the short 50.3%;
  without the Turtle the shares are 30.7% and 34.5%. The difference is what the stop *costs*: −0.03%
  a trade on the long, where it is mostly the trailing exit of a Turtle-held run, and −1.00% on the
  short, where there was no run to trail.
- **The reflection.** An independent real-price simulator matches every trade (`atr-short.md` §4).
- **The fees.** The plain short's gross is already negative before them.

### 2.5 The answers this predicts

- **Short only while the down-trend Turtle is on**: the down-trend flag selects a mean of −1 bp a day
  on BTC and +14 bp on the median symbol, and the passive short through it loses. *Predicted: no better.*
- **G as a crossover**: the crossovers are slower than the close against its mean. Their bear state
  starts after most of the drop and runs into the recovery. On the daily table it has a **positive**
  mean log return on BTC for all six crossovers (from +0.3 to +4.5 bp; G closed: −9.0 bp), and on ETH
  it is less negative than G's (−10.1 to +1.5 bp, against −18.7 bp). Their
  bull state carries less drift too (long only while on: +170% to +343% against G's +1,688%).
  *Predicted: worse than G on both sides.*

These predictions were written after the daily tables were seen. The 15m test in §3 checks them on
the strategy; it does not search for a winner.

## 3. The test, declared before the run

`scripts.atr_regime_lab` runs the batch backtest (`trading/batch_backtest.py`) with G replaced, for
**both sides**, on the 15 symbols, from **2018-03-05** for every variant: the first day BTC's
200-day mean exists. Every variant, the current G included, is therefore measured on the same batches.
That makes the baseline numbers differ from `atr-short.md` §4, which start in 2017-11.

| variant | G open (long enters) / G closed (short enters) |
|---|---|
| `G` | BTC's daily close above / not above its 100-day SMA (today) |
| `SMA 50/100`, `SMA 50/200`, `SMA 100/200` | the fast SMA above / not above the slow SMA |
| `EMA 50/100`, `EMA 50/200`, `EMA 100/200` | the same with EMAs (`ewm(span, adjust=False)`) |
| `G + Turtle`, short only | G closed **and** the down-trend Turtle on |

Everything else is the default: the Turtle hold 20/10, the 6-ATR stop, KAMA 96, ATR 32 × 3, maker
fees, no funding. The crossovers are read like G, on the last closed daily bar (`gate_orso`).

**Short — a variant passes only if** all four conditions of `atr-short.md` §3 hold on BTC (whole run
positive; positive in each half, 2018-03 to 2020 and 2021 to the end; median batch with a trade
positive at 3 and 6 months; matched-exposure percentile ≥ 80), ETH confirms (whole run positive,
percentile ≥ 50), **and**, because eight variants are tried, at least **8 of the 15** symbols are
positive over the whole run.

**Long — a crossover replaces G only if** on BTC **and** ETH it beats G in the compounded total, in
each half, and in the median batch excess over buy & hold at 3 and 6 months, **and** it beats G's
compounded total on at least **10 of 15** symbols. Otherwise G stays.

Nothing else is tuned. If no variant passes, the parameters are not moved to make one pass.
