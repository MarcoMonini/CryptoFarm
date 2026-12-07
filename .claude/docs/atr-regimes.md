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

## 4. Results (2026-12-07, `python -m scripts.atr_regime_lab`)

From 2018-03-05 to 2026-12-03, every variant on the same batches; matched-exposure percentile with 200
shifts on BTC and ETH. The predictions of §2.5 held: **no crossover replaces G on the long side, and
no variant of the short passes.**

### 4.1 Long: G stays

| BTCUSDT, long | total | 2018-03→2020 | 2021→ | median excess 3 m / 6 m | max DD | pctl |
|---|---|---|---|---|---|---|
| **G** (close > SMA100) | **+2,445%** | +228% | +278% | −0.6 / +4.2 pt | **31.5%** | 98.0 |
| SMA 50/100 | +1,031% | +180% | +97% | +2.3 / −0.4 | 39.6% | 97.5 |
| SMA 50/200 | +388% | +49% | +59% | +2.6 / −2.0 | 44.2% | 94.5 |
| SMA 100/200 | +243% | +75% | −4% | +2.5 / −16.1 | 54.1% | 87.5 |
| EMA 50/100 | +1,055% | +137% | +137% | +2.1 / +1.2 | 37.8% | 96.5 |
| EMA 50/200 | +877% | +65% | +188% | +2.5 / −2.8 | 48.9% | 96.5 |
| EMA 100/200 | +437% | −6% | +178% | +0.1 / −2.9 | 52.8% | 94.0 |

ETH: G +6,571%, the best crossover (EMA 50/100) +4,759%. Across the 15 symbols, G's total is beaten by
SMA 50/100 and EMA 50/100 on **0 of 15** and by every other crossover on **1 of 15**. Every crossover
also has a deeper drawdown on BTC. The slower the pair, the worse: 50/100 keeps about three quarters
of G's log return on BTC, 100/200 under 40%. The crossovers do win the median 3-month batch excess on BTC.
That is the one place a slower regime helps: it stays in through the short dips that G's close leaves.
They lose it at 6 months, and they lose the total.

### 4.2 Short: nothing passes

| BTCUSDT, short | total | 2018-03→2020 | 2021→ | median batch with a trade 3 m / 6 m | pctl | symbols > 0 |
|---|---|---|---|---|---|---|
| **G** closed | +58.4% | +55.4% | +1.9% | −1.29 / −1.73% | 97.5 | 6 / 15 |
| SMA 50/100 | +23.5% | +93.1% | −36.0% | −1.02 / −1.55% | 94.5 | 5 / 15 |
| SMA 50/200 | +19.2% | +53.7% | −22.4% | −2.76 / −2.93% | 91.0 | 5 / 15 |
| SMA 100/200 | −2.9% | +38.8% | −30.1% | −1.06 / −3.40% | 87.0 | 4 / 15 |
| EMA 50/100 | +9.0% | +18.9% | −8.4% | +1.66 / −3.11% | 94.0 | 6 / 15 |
| EMA 50/200 | −2.9% | +9.4% | −11.2% | −1.29 / +0.14% | 89.0 | 7 / 15 |
| EMA 100/200 | −1.2% | +9.4% | −9.7% | −1.08 / −0.07% | 84.5 | 5 / 15 |
| G closed + down-trend Turtle | **+73.9%** | +76.1% | **−1.3%** | −2.26 / −3.38% | 97.5 | 7 / 15 |

- **No variant meets condition 3** (the median batch with a trade above zero at 3 *and* 6 months),
  and no variant is positive on 8 of 15 symbols. Every crossover is negative in the 2021-2026 half
  on BTC. G is the only regime whose second half is not negative, at +1.9%.
- **The short only in the down-trend Turtle** has the best BTC total, +73.9%, with a smaller drawdown
  (45.7% against 55.6%). It gets there with 145 trades: it trades a quarter as often, so it pays
  fewer stops. Its second half is still negative, its typical batch loses more, and on ETH it is no
  better than G (+67.9% against +67.7%). It moves the same few deep bear batches around. It does not
  find a new source of return, which is what §2.3 says it cannot find: after a 20-day closing low the
  drift is nil or positive.
- **ETH's second half is negative for every variant** (−12% to −44%), and over the whole run 8 to 11
  of the 15 symbols lose with every variant. Since 2021 the bear stretches of this market have been short and have ended in rallies.

### 4.3 What this settles

- **G stays the close against its 100-day SMA.** It is the fastest of the regimes tried, and here
  speed is what matters: BTC's drift arrives in bursts, and a regime that switches late gives up the
  start of every rise and keeps the start of every fall.
- **The short does not become a strategy by choosing its regime better.** The flaw is not in the
  switch. With every regime tried, the short sits on stretches whose arithmetic drift is close to
  zero, and a short cannot earn a drift that is not there (§2.3). What is left for a short in this
  market is the few deep bear phases, 2018 and 2022. A rule that only trades there is a bet on the
  next one, not an edge measured over many.
- **Not done, deliberately**: a different stop, band multiplier or Turtle windows for the short.
  Each would be fitted to the same handful of bear phases.

## 5. Selling the open trade when G closes (2026-12-07, a quick check)

The user asked what happens if a long still open when G closes is sold at once, instead of running to
its target or its stop. This was a quick check, not a declared test. The rule: at the first 15m bar
after a daily close under the 100-day mean, sell at the open, at market (taker). Everything else is
the default, over the whole store.

| | today | sell when G closes |
|---|---|---|
| BTC total · max DD | **+2,892%** · 53.0% | +2,450% · **49.9%** |
| ETH total · max DD | **+8,124%** · **53.0%** | +5,451% · 56.0% |
| trades sold by G · their mean net | | BTC 28 · −1.32%, ETH 32 · −0.81% |
| beats today's total | | **4 of 15** symbols |
| lowers the max drawdown | | 11 of 15 symbols, by a few points |

**It costs return on 11 of 15 symbols and buys a few points of drawdown.** The trades it closes are at a
loss when G closes, and left alone they recover more often than they fall further. That is what §2.3
predicts: the days after G closes carry no negative drift to escape. Not adopted. G keeps gating
entries only.
