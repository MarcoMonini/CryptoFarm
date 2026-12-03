# «ATR Bands»: defensive exits and the trade book — design, not implemented

Date: **2026-12-03**. Status: **nothing in this document is implemented.** It records what was
discussed with the user on 2026-12-03, after PR #17 gave «ATR Bands» three executions, and it is
written so that whoever picks it up can build it without re-deriving the reasoning. Section 8 also
collects the other items of that conversation that were agreed and left for later. The user's
answers to the first round of questions, given the same day, are in §9 and already applied here.
The user's bear-market gate is in §3.1; the re-arm options are in §4.2, recorded and deferred.

## 0. Where this starts from

- The user tested the three executions on the page and finds **«Previous bar's band»** the best:
  a limit order resting at the bands of the last closed bar (`esecuzione="precedente"`), with win
  rates up to ~80% in some periods. That is an observation on the page, **not a batch
  measurement**: no number for any of the three executions exists on the store yet.
- The weakness, in the user's words: when it loses, it loses a lot. The fixed-percentage stop was
  removed because it cut winners (measured: median −86.5% with a 5% stop against −50.5% without,
  `backtest-strategie.md` §4).
- **Constraint set by the user**: the position is always opened when the signal comes. Only the
  *exit* changes. The goal is a lower drawdown and stopping trades that are not coming back, **without
  touching the winners**.
- **Decided with the user** (§9): a large loser is the worst 10% of trades; no partial exits; the
  first study runs on **BTCUSDT at 15m**; neither PSAR nor price-based re-arm.
- **Order of work (user)**: first find conditions that actually avoid the bad trades (§3, and the
  bear-market gate of §3.1). The re-arm (§4.2) is recorded as options and comes only after a
  condition passes; without one it is pointless.
- Before reading a win rate as skill: on a driftless random walk the same rule has a 63-70% win rate
  (ATR 6, KAMA 100, ×3 → 63%; ×1.6 → 70%), because buying under the mean and selling over it without
  a stop gives many small wins and few large losses. **For the frozen baseline (KAMA 96, ATR 32, ×3,
  previous-bar execution) it is 62.7%** (20 driftless walks × 20,000 bars, zero fee, mean gross
  result −0.07% per trade: no edge, as it must be). A WR of 80% is above that baseline. One of 63%
  would not be.

## 1. How the strategy loses

Previous-bar execution, with the **baseline configuration frozen by the user on 2026-12-03: KAMA
window 96 (24 hours at 15m), ATR window 32 (8 hours), multiplier 3**, KAMA's fast/slow constants at
their defaults 2/30. Chosen by calendar duration, not fitted on the data. (The page was used before
with KAMA 100, ATR 6, ×3; some numbers below were derived for that one and are marked.)

- entry when `Low[i] <= Lower_Band[i-1]`, filled at `min(Open[i], Lower_Band[i-1])`;
- exit when `High[i] >= Upper_Band[i-1]`, filled at `max(Open[i], Upper_Band[i-1])`;
- `Lower/Upper_Band = KAMA ∓ k·ATR`, so the target sits about `2k` ATR above the entry when KAMA is
  flat (~6 ATR at k = 3).

There is no stop, so **every trade eventually exits at the upper band**. A loser is a trade whose
upper band came down below the entry price before the price reached it. Three shapes produce one:

1. **Sharp crash.** The ATR reacts (within a few bars at ATR 6, over a few hours at ATR 32), the bands
   widen, and a price far below the entry can be back "inside" the bands only because the ATR
   exploded. Conditions measured against the
   *current* bands go blind exactly here.
2. **Grinding decline with low efficiency.** KAMA's smoothing constant is
   `(ER·(2/(p1+1) − 2/(p2+1)) + 2/(p2+1))²`. In a choppy fall the efficiency ratio is low and KAMA moves
   at ~`(2/31)² ≈ 0.004` per bar, a time constant of ~250 bars. The upper band stays far above, and the
   trade waits for days while the price grinds lower. This is the shape behind the largest losses,
   and the one where "price below the lower band for a long time" is true.
3. **Change of structure.** The first bounce fails before reaching the mean, and the price makes a
   new low under the post-entry low: lower high, lower low. Not a dip any more, a trend.

A defensive exit has to recognise one of these **earlier than the upper band would**, and almost
never fire on a winner.

## 2. What success means

- **Primary**: the maximum drawdown of the **bar-level equity** (mark-to-market, `_bar_equity` in
  `scripts/strategy_sweep.py`), not of the realised trades. A losing trade does its damage while it is
  open.
- **Secondary**: net return, profit factor, Calmar (`pnl.calmar`), and the window-by-window comparison
  with buy & hold (`pnl.finestre_contro_buy_hold`, quarterly).
- **Explicitly not the target: the win rate.** Every defensive exit lowers it. It realises as losses
  trades that might have come back, and it can turn a slow winner into a loser. A rule that drops WR
  from 78% to 70% and halves the drawdown is a success.
- **"Does not touch the winners"** is made measurable in §5.4: the share of winners on which the
  condition fires before their exit, and the profit given up on them.

## 3. The candidate exits

Every condition is read on **closed bars only**, from the bar after the entry. "ATR₀" is the ATR of
the entry bar, frozen for the life of the trade.

| id | condition (fires at bar t) | parameters | origin |
|---|---|---|---|
| C1 | the close has been below `Lower_Band[t-1]` for ≥ N **consecutive** bars (variant C1b: ≥ N of the last m bars) | N (32, `ATR_WINDOW`, `KAMA_WINDOW`), m | user |
| C2a | `Close[t] < KAMA[t] − M·k·ATR[t]` (deep band, moving) | M (2, 3, 5) | user |
| C2b | `Close[t] < entry − D·ATR₀` (deep level, frozen at entry) | D in ATR₀ units | user, revised |
| C3 | **target under water**: `Upper_Band[t] < entry·(1 + 2·fee)` — reaching the target now would be a loss | margin | new |
| C4 | **no progress**: after T bars the trade has neither touched KAMA nor gained ≥ x·ATR₀ (MFE) | T, x | new |
| C5 | **failed bounce + new low**: after entry the price bounced without reaching KAMA, then closed under the lowest low since entry | swing level, or none | new |
| C6 | **efficient downtrend**: ER over n bars ≥ e, and KAMA's slope over s bars ≤ −σ·ATR | n, e, s, σ | new |
| C7 | **volatility regime change**: `ATR[t] / ATR₀ ≥ R` while under water | R | new |
| C8 | any of the above, **active only in an adverse regime** (higher timeframe or BTC) | regime definition | new |
| C9 | **break-even after MFE**: once MFE ≥ y·ATR₀, exit if the price comes back to the entry. Variant C9b: **decaying target** — after T bars under water the target drops from the upper band to KAMA | y, T | new |
| C10 | ~~**partial exit**: close a fraction f on the first defensive trigger, keep the rest on the target~~ — **excluded by the user** | — | new |
| C11 | **empirical optimal stopping**: exit where, given the state of the trade, holding has a negative expected value | state grid | new |
| G | **bear-market gate**: no new entries while BTC's daily close is under its 100-day mean (§3.1). An entry block, not an exit | — | user |

### C1 — time outside the band (the user's first proposal)

It catches shape 2 well: the price sits under a lower band that KAMA keeps high. Things to know:

- a crash widens the band and can bring the price back "inside" (shape 1), which resets a
  *consecutive* counter. At ATR 32 the band widens more slowly than at ATR 6, so this happens less,
  but C1b (N of the last m) stays the more robust version;
- with the frozen baseline the user's natural values are N = `ATR_WINDOW` = 32 (8 hours) and N =
  `KAMA_WINDOW` = 96 (24 hours);
- **N tied to a window changes meaning with the window**: 96 bars are 24 hours at 15m and 4 days at
  1h. Measure N in bars, but also check it against the holding-time distribution of the
  winners (§5.4): it only works if winners rarely spend N bars under the band.

### C2 — the deep band (the user's second proposal), and why the moving version may never fire

With the moving version C2a there is the same effect as the live band of PR #17. On a new low the
true range grows by Δ, the ATR grows by Δ/`ATR_WINDOW`, and the deep band `KAMA − M·k·ATR` moves down
by `M·k·Δ/ATR_WINDOW`. At **M·k ≥ ATR_WINDOW** the deep band falls as fast as the price, so a monotone
crash never reaches it — in exactly the case it is meant for.

- **At ATR 6 (the old page setting) that was fatal**: M = 2, k = 3 already gives M·k = 6.
- **At the frozen ATR 32 it is not**: the deep band follows a new low by 0.19 Δ at M = 2, 0.28 Δ at
  M = 3 and 0.47 Δ at M = 5 (plus KAMA's share), and only runs away at M ≥ 32/3 ≈ 10.7. With this
  baseline C2a can fire, and it goes back into the comparison on equal terms.

The **frozen version C2b** (`entry − D·ATR₀`) does not run away. It is a volatility-scaled stop fixed
at entry, so it is the percentage stop the user already rejected, rescaled. Whether it helps depends
on the **MAE distribution of the winners in ATR₀ units**. Measure that first:

- if 95% of winners never go below `entry − 6·ATR₀`, a stop at 6 costs at most 5% of the winners;
- if the distribution has no clear gap, no stop level will spare the winners, and the answer is C8
  or C11, not C2.

### C3 — target under water (specific to this strategy)

The exit level is `Upper_Band[t-1]`. When it falls below the entry (plus the round-trip cost), the
plan as written can only end in a loss. From that bar the trade is waiting to lose less, not to win.

- **Winners almost never meet the condition at their exit, by definition**: a winner exits at an upper
  band above the entry. It can still happen mid-trade, if KAMA dips and comes back up, so the share
  of winners that cross it must be measured.
- What to do when it fires is a separate choice: exit at once, or exit on the first bounce to KAMA.

### C4 — no progress (time stop)

Mean reversion is fast or it does not happen, and the classical defence is a time stop.

- **Choose T from the winners, not by hand**: the 90th-95th percentile of the winners' holding time,
  so that by construction at most 5-10% of winners are still open at T.
- **Random-walk prior for the frozen baseline**: winners' 90th percentile of holding time is 115 bars
  (about 29 hours at 15m), losers' median 162 bars. That separation exists **on a driftless walk**,
  so it is not evidence of anything by itself (see the random-walk null in §6).
- An alternative way to set T: 2-3 half-lives of the reversion, from an AR(1) fit of
  `(Close − KAMA)/ATR`.
- The "touched KAMA / MFE ≥ x·ATR₀" clause spares slow winners that are already on their way.

### C5 — failed bounce, new low (change of structure)

Shape 3 in rules:
- track the lowest low since entry, `L*`, and the highest high after `L*`, `H*`;
- the condition fires when `H* < KAMA` (the bounce died before the mean) **and** a close goes under `L*`.

Two implementations:
- **Plain running extremes.** Cheap, and live by construction.
- **`swing_structure.climb`.** Levels 0-1 only. Pivots are dated from their `confirmed` bar, and the
  confirmation lag at levels 2-4 is 19 / 63 / 199 bars, longer than most trades
  (`pivot-study.md`). Using the pivot's own bar instead of `confirmed` is look-ahead.

### C6 — efficient downtrend

Mean reversion assumes a range; a high efficiency ratio says the market is trending. ER is already
inside KAMA, so it costs nothing:
- the condition is `ER_n ≥ e` together with a falling KAMA, slope normalised by ATR;
- read during the trade, it says the "mean" being reverted to is itself sliding away.

### C7 — volatility regime change

`ATR/ATR₀ ≥ R` while under water flags shape 1: the market the trade was opened in is not the one it
is in now. Expect overlap with C2b. Measure whether it adds anything on top.

### C8 — conditioned on the regime (likely the best answer to "do not touch the winners")

A deep MAE in a bull market usually comes back; in a bear market it usually does not. Gate a stop
(C2b, C1, C4) by a regime flag, so that in a favourable regime the trade keeps today's behaviour
exactly:

- **higher timeframe**: price under a long EMA on the ×4 / ×16 interval, with a falling slope. Read
  through `mtf.align_to_lower`, which only reads the **closed** long bar;
- **market regime**: BTC under its 100-day mean, the bear switch of `hourly_rotation.py`. For alts
  this is the regime that matters;
- **read at entry or every bar**: at entry it decides which exit rule the trade gets (allowed: the
  position is still opened); read every bar it can arm a stop mid-trade.

### C9 — break-even after MFE, decaying target

- **C9**: a trade that has already gained y·ATR₀ is not allowed to turn into a loss. It affects a
  winner only if the winner comes back to its entry before reaching the target. Measure how often that
  happens.
- **C9b**: it does not cut the trade. It lowers the ambition: after T bars under water the exit
  becomes KAMA instead of the upper band, so the first decent bounce ends the trade. It shortens
  shape 2 without realising the loss at the bottom.

### C10 — partial exit (excluded)

**Excluded by the user on 2026-12-03: exits are all-or-nothing.** Kept here so the option is not
proposed again without this context.

It closes a fraction f on the first defensive trigger. That halves the damage of a false trigger on a
winner and halves the saving on a true one. It is the middle ground if no all-or-nothing rule
separates the classes. **It needs engine work**: `simulate_trading_with_commisions` is all-in /
all-out, and `simulate_trading_with_commisions_multiple_buy` adds, it does not scale out.

### C11 — empirical optimal stopping (the principled version of C1, C2b and C4)

Describe each bar of an open trade by a **state**:
- `k` = bars since entry;
- `d` = unrealised result in ATR₀ units;
- optionally one regime flag.

Then, on the discovery period, estimate on a coarse grid:

- `E[final result − current result | state]`: what holding from here has delivered on average;
- `P(trade ends a winner | state)`.

The exit region is where the first quantity is negative, with a confidence bound. This is the
continuation table behind the user's "10% of winners vs 80% of losers" question, read in money
instead of counts. It subsumes the time stop (axis `k`), the depth stop (axis `d`) and their
interaction.

**The risk is overfitting.** Keep the grid coarse: about 6 × 6 cells, and at most one extra
dimension. Require each cell to hold enough trades, smooth across neighbours, and validate on a
period not used to estimate it.

### A-priori ranking (to be overturned by the measurement)

1. **C11**, because it answers the question directly.
2. **C3**, because it fires by construction on trades whose plan is already a loss.
3. **C8 applied to C2b / C1**, because the regime gate is what spares bull-market winners.
4. **C5**, structure.
5. **C4**, time stop.
6. **C1b**.
7. **C6** and **C7** as additional evidence.
8. **C2a**: last at ATR 6, where it never fires in the crashes it targets; at the frozen ATR 32 it
   is viable again (see C2) and is measured like the others.

**Measured before all of them: the gate G of §3.1**, because the book has its flag at entry for free
(`regime0` in T) and it may remove the largest losses before any exit is needed.

### 3.1 G — block the strategy in a bear market (the user's option, 2026-12-03)

Not an exit: an entry block, proposed by the user as an option to avoid the largest declines.

- **Rule**: no new entries while BTC's daily close is under its 100-day mean, read on the last
  **closed** daily bar (`mtf.align_to_lower`). It is the bear switch of the hourly rotation, and
  `hourly_rotation.regime` already computes it. On BTC itself it is the asset's own mean.
- **It overrides "the position is always opened on the signal"**, by the user's choice. So it is
  measured as **a variant of its own** (baseline vs baseline + G), and combined with the exits only
  after each has been measured alone. Otherwise a gain cannot be attributed.
- **Open trades when the gate closes**, two options:
  - (i) left to their normal exit: the gate acts on entries only. The simplest; start here;
  - (ii) the gate arms a defensive exit: that is C8 read every bar.
- **Reopening**: on a daily close back above the mean. If the switch flaps around the mean, add
  hysteresis (two consecutive daily closes, or a band around the mean), and count the flips.
- **The first measurement costs nothing.** With `regime0` in T, the evaluator's row "entered with BTC
  under its 100-day mean" gives the share of winners and of large losers it would have blocked, and
  the net of the blocked trades. It is the first table to read. It is a screening estimate, not the
  result: when the gate reopens while the baseline is still inside a blocked trade, baseline + G can
  open a trade the baseline never had. The exact comparison is the re-simulation.
- **What it can and cannot do**:
  - the 100-day mean crosses late, after a good part of a crash: it avoids the long grinding declines
    (shape 2 of §1), not the first leg of a crash (shape 1);
  - in discovery (2021-2023) the gate is dominated by 2022: one bear market, effectively one
    observation of the regime. Validation (2024-2026) has fewer and shorter bear phases. A good number
    in discovery is one episode, not a law;
  - it also blocks the bear-market winners. **The user accepts that cost (2026-12-03): trading long
    in a bear market is judged too risky in principle.** G is therefore a risk rule, not an opinion
    to be tuned: it is judged on drawdown and on the time spent long in bear phases, and the
    blocked winners and the net return are reported as its price, not as a pass/fail condition
    (§6).
- **Faster variants**, same structure: the price under a medium-period EMA on a higher interval
  (×4, ×16), the same reading as re-arm R3 (§4.2.2).

## 4. Rules every defensive exit must share

### 4.1 How the exit is executed

The same principle as the previous-bar entry: the chart must show what a bot would have done.

- **Conditions read on the close** (C1, C3-C7, C9, C11): exit at the **open of bar t+1**, a market
  order, so a **taker** fee. Exiting "at the close of t" is acceptable only as the same market order
  sent right after the close; the two differ by the gap.
- **Price levels known in advance** (C2b, the break-even of C9): a **stop order** resting at the level.
  Filled at the level, or at the open when the bar gaps through it. Taker fee, and a slippage
  allowance (start with 0.05%).

### 4.2 Re-arming after a defensive exit — options only, deferred

**Status (user, 2026-12-03): options, written down so that what was said is not lost. The first step
is finding exit conditions that actually avoid the bad trades (§3, §3.1, screening in §5.4). Without
one, there is nothing to re-arm after, and the re-arm is not worked on.**

Why a rule is needed at all, when the time comes. In previous-bar mode the strategy re-enters as soon
as a low touches `Lower_Band[t-1]`. After a defensive exit the price is usually still under the band,
so **it would buy back on the next bar**, and the exit would only add commissions. The confluence
strategy hit exactly this (`stop / entry / stop / entry` one bar apart, `strategia-confluenza.md`;
CLAUDE.md, "entry is edge-triggered after an exit"). The re-arm is the only exception to "the
position is always opened on the signal", and it applies only between a defensive exit and the
re-arm.

**Re-arming does not buy.** It lets the next ordinary signal through: after re-arm, the entry still
waits for a low to touch `Lower_Band[t-1]`. A rule that re-arms above KAMA does not buy at KAMA; it
buys at the next dip to the band.

#### 4.2.1 Ruled out by the user

- **PSAR**, the old page's rule. It also flips on every bear-market bounce, so it would let through
  exactly the dead-cat bounces a defensive exit is meant to avoid, and its step and maximum (0.01 /
  0.4) were never measured.
- **Re-arming on price** (buy back once the price is some distance below the exit). In a decline that
  goes on, a cheaper price is exactly what keeps coming: the strategy buys and sells again on ever
  lower lows, each round trip a loss plus fees, which is worse than having held the first position.

#### 4.2.2 The options kept

The user's two first.

| id | re-arm when | the idea | params |
|---|---|---|---|
| R1 | **target touched**: `High[t] ≥ Upper_Band[t-1]`, the bar the cut trade would have exited | no protection after the cut trade: back to the baseline | — |
| R2 | **back above KAMA for N bars**: N consecutive closes above KAMA (user) | the decline has stopped: the price has recovered the mean and holds it | N |
| R3 | **higher-timeframe trend over**: a close above a medium-period EMA on a higher interval (user), e.g. EMA 50 at ×4 or ×16 | the trend that caused the exit has ended at the larger scale | EMA length, factor |
| R4 | **bear regime off**: BTC back above its 100-day mean | the re-arm side of the gate in §3.1 | — |

A priori weaker, kept for the record: back inside the band for q closes (mirror of C1); a confirmed
higher low (mirror of C5, dated by the `confirmed` bar); ATR back near its pre-exit level (mirror of
C7); a low efficiency ratio (mirror of C6); an N-bar cooldown, only as the reference for "does the
condition matter, or only the delay".

Notes:

- **R2.** In a grinding decline KAMA moves slowly (time constant ~250 bars at low ER, §1), so the
  price stays under it, and a close above it means something. N rules out one-bar pokes. The re-arm
  threshold (above KAMA) sits well above where most defensive exits fire (under the lower band): the
  hysteresis that stops the state from flapping is built in.
- **R3.** Read the higher interval's EMA on its **closed** bar, through `mtf.align_to_lower`. It
  lags: EMA 50 at 4h spans about eight days. Expect it to re-arm late; the cost is the signals it
  blocks.
- **Two readings of every rule**, to measure both:
  - **∨ R1**: the rule re-arms at the latest when the cut trade's target is touched. The defensive
    layer then stays inside the cut trade's life and the book evaluates it exactly (§4.2.3), but it
    protects nothing after that trade. If the decline goes on, the next band touch buys again;
  - **alone**: the rule can keep the strategy out after the cut trade would have closed, skipping
    baseline trades. That is closer to the user's intent ("avoid the continuation of the decline"):
    a temporary entry filter switched on by a defensive exit. More protection in a long decline, some
    winners missed, and it needs the full re-simulation.

#### 4.2.3 An implementation note for when it is built

The bands do not depend on the position. A trade re-entered inside the cut trade's life, between the
defensive exit and the bar `X_j` where the cut trade would have exited, meets the same exit rule on
the same bars, so it exits at `X_j` at the same price. With every rule ∨ R1, each defensive exit is
therefore an **independent episode** confined to the cut trade's life:

- no baseline trade is missed or shifted;
- the book's path rows hold every bar the episode needs, so exit + re-arm is evaluated exactly, one
  episode at a time (§5.5);
- one edge case needs a rule: while an episode is open, no entry on a bar that touches the upper band
  (the baseline cannot buy on its exit bar either).

A buy-back inside an episode beats holding only if it fills below the exit price by more than the
round trip: `r < x·(1−f_t)·(1−f_m)`, about 0.07% at taker 0.05% + maker 0.02%. R2 and R3 usually
re-arm above the exit price, so when they buy back inside the episode it is a cost on a true exit
and a partial recovery on a false one; their value is in what they keep out after it.

When measured: paired per episode (sign test, Wilcoxon, block bootstrap by month), reported split by
true and false exit, with churn (re-entries cut again), time out of the market, and the signals
blocked with what each would have returned (the shadow trades of §5.5). On BTC 15m expect of the
order of 45-90 episodes in discovery: enough for a large effect, not a small one.

### 4.3 Other shared rules

- **The exit says why.** Signals can carry a third element, `(when, price, text)`, which the chart
  shows on hover and `pnl` ignores (`[:2]`). Every defensive exit writes its id and the values that
  triggered it ("C1: 34 closes under the band, d = −7.2 ATR₀"). Without it the chart cannot be read.
- **Same-bar rule.** Entry and exit still never share a bar, defensive exits included.
- **Fees.** Defensive exits are taker. The page's single fee field is not enough for a mixed trade
  (maker entry, taker exit); see §8.

## 5. The trade book — the data structure for finding the conditions

The user's request: during a simulation, keep every trade with all its intermediate candles and
indicators, without recomputing them. The structure changes when the strategy's parameters change.
On it, measure how often each condition occurs in winners and in losers.

### 5.1 Layers and cache keys

```
candles (store)                                     key: symbol, interval, period
  └─ indicator frame F                              key: + (kama_window, pow1, pow2, atr_window)
       KAMA, ATR, ER, KAMA slope, RSI, volume z, regime flags (mtf), BTC regime
       ├─ signals S                                 key: + (multiplier, execution)
       │    per-bar entry/exit signals, fills, next_exit (§5.5)
       └─ trades T                                  key: + (multiplier, execution, fee model)
            one row per trade
            └─ path rows P                          same key as T
                 one row per (trade, bar), referencing F by global bar index
```

- **The multiplier is not in F's key**: the bands are `KAMA ∓ k·ATR`, applied on the fly. One frame
  serves every multiplier and every execution. That is how `_ColumnCache` in
  `scripts/strategy_sweep.py` already works; extend it rather than write a second cache.
- **The regime features go in F, not in P**: they depend on the candles, not on the trade.
- **Storage**:
  - in memory for the page and for one run;
  - parquet per key for the batch, under `market_data/cache/trade_book/` (gitignored like the rest of
    `market_data/`);
  - file name = a hash of the key, plus a JSON sidecar with the parameters in clear;
  - the parquet is rebuilt when the key changes; no invalidation logic beyond the key.

### 5.2 Contents

**T — one row per trade**:

| column | meaning |
|---|---|
| `trade_id` | — |
| `entry_bar`, `exit_bar`, `entry_time`, `exit_time` | global bar indices into F, and timestamps |
| `entry_price`, `exit_price`, `exit_reason` | the fills; `target`, or a condition id, or `open_at_end` |
| `gross`, `net` | returns |
| `bars_held` | — |
| `atr0`, `kama0`, `lower0`, `upper0` | state at entry |
| `mae`, `mfe` | in % and in ATR₀ units, low/high based |
| `bars_to_mae`, `bars_to_mfe` | — |
| `regime0` | the regime flags at entry |
| `class` | see §5.4 |

**P — one row per bar of each trade**, plus a tail of H bars after the exit, to see what happened
after:
- only the global bar index is stored, `bar = concat(arange(entry_bar, exit_bar + 1 + H))`, with
  per-trade offsets (CSR layout: `offsets[n_trades + 1]`);
- indicator values are read from F by that index and never copied;
- trade-relative columns are computed once: `k`, unrealised `d` in ATR₀, running MAE/MFE, consecutive
  and windowed counts of closes under the lower band, `ATR/ATR₀`, `Upper_Band/entry − 1`, the C5
  state.

Memory: the rows are about the time in the market. At 15m over five years at 50% exposure that is
~90k rows × ~20 columns, a few tens of MB. Do **not** use a padded `trades × max_length` matrix: one
2,000-bar trade would blow it up to hundreds of MB.

### 5.3 The condition library

```python
@dataclass(frozen=True)
class Condizione:
    nome: str                      # "C1", "C2b", ...
    griglia: dict[str, list]       # parameter -> values to try
    valuta: Callable               # (F, leg, **params) -> bool array over the leg's bars, causal
    uscita: str                    # "next_open" | "stop_level"
    livello: Callable | None       # for "stop_level": the price of the resting stop, per bar
```

- **A condition is written on a leg**, `(entry_bar, entry_price, atr0, last_bar)`, and reads F. It
  cannot be written on P alone: a re-entry inside an episode (§4.2) is a new leg with its own entry
  price, ATR₀ and bar count, and P only holds the trade-relative columns of the first leg.
- **P's precomputed columns are the fast path for the first leg.** A test checks that both paths give
  the same booleans.
- **The re-arm rules, when built, share the shape**: `Riarmo(nome, griglia, valuta)`, where `valuta`
  reads F and the exit's state (`x`, `ATR_x`, the exit bar) and returns the bars on which it re-arms.
  Whether R1 is OR'd in is a flag of the episode simulator, not of each rule (§4.2.2).

**The causality test is the one that matters.** Evaluate the condition on a book built from candles
truncated at bar t, and compare it with the full book: every row up to t must give the same booleans.
It is the same idea as the `mtf` test, which cuts *inside* a long bar.

Build the test for every condition, and cut inside trades, not between them.

### 5.4 The evaluator: the table the user asked for, and why it needs economic columns

**Classes**:
- **winners** (`net > 0`);
- **small losers**;
- **large losers**: the **worst 10% of `net`** (user, 2026-12-03). These are the ones that make the
  drawdown. The decile is computed per period (discovery, validation), and its threshold in % net is
  printed with the table;
- a **diagnostic sub-class**: winners whose MAE was deep (they recovered). These are the trades a stop
  kills.

Classes are always assigned on the **baseline trades** (no defensive exit): the question is which of
those trades a condition hits.

**Per condition and parameter value, one row**:

| column | meaning |
|---|---|
| fires in winners / small losers / large losers | share of trades where it fires before their exit, with a Wilson CI |
| bars to first fire | median per class. A rule that fires in 80% of the losers but after 90% of the loss saves nothing |
| loss saved | on the losers that fire: `(final loss − loss at the fire's exit price) / final loss` |
| profit given up | on the winners that fire: `final gain − result at the fire's exit price`, and how many winners become losers |
| Δ net return, Δ profit factor, Δ WR | counterfactual: every trade exits at its first fire, or at its original exit if it never fires |
| per-symbol and per-year sign of Δ | consistency |

**Two cautions**:
- **Counts alone mislead.** At 78% WR there are 3.5 winners per loser. "10% of winners vs 80% of
  losers" means **8 winners cut for every 16 losers saved per 100 trades**. Whether that pays depends
  on the money columns.
- **The counterfactual "every trade exits at its first fire" is exact under re-arm R1** (§4.2.3):
  with R1 nothing else in the sequence of trades changes. That is why screening needs no re-arm
  decision. Under another rule ∨ R1 the episode simulator (§5.5) is exact; a rule read alone needs the
  full re-simulation, which is also the check that the strategy loop and the book agree, and the source
  of the bar-level equity.

**Tiers**, in the order the user set:
1. **Screening.** The counterfactual on the book under R1, over every condition × grid value, plus
   the gate G read from `regime0`. Seconds. **This is the first step, and the only one until a
   condition passes it.**
2. **Re-arm**, only then: the shortlisted exits against the re-arm options of §4.2.2, paired per
   episode.
3. **Confirmation.** The finalists re-simulated inside the strategy loop (§7, step 4), with fees and
   bar-level equity.

**C11 also comes from P**: bin the rows by state, and for each bin take the mean of
`final result − current result` over the trades passing through it.

### 5.5 The signals layer and the episode simulator

**Signals S**: per-bar arrays over F, with T's key (multiplier, execution).

- `entry_signal[i]`, `entry_fill[i]`: the entry condition and its fill. For «Previous bar's band»,
  `Low[i] ≤ Lower_Band[i-1]` and `min(Open[i], Lower_Band[i-1])`;
- `exit_signal[i]`, `exit_fill[i]`, the same for the target;
- `next_exit[i]`: the first `j ≥ i` with `exit_signal[j]`, from one reverse scan. A trade entered at
  bar `b`, without a defensive exit, exits at `next_exit[b+1]`. That is the **shadow trade** of `b`:
  available for any bar in O(1), never stored per trade.

A few float arrays of length `n_bars`. The position does not enter them, because the bands do not
depend on it.

**Episode simulator**: `episodio(book, j, uscita, riarmo) -> Episodio`. It walks trade `j`'s bars from
its entry:

1. evaluate the exit condition on the first leg; at the first fire, record the exit fill (§4.1);
2. disarmed: evaluate the re-arm rule bar by bar, ∨ R1;
3. once armed, re-enter at the next ordinary entry signal. The new leg gets its own state (entry
   price, ATR₀, k = 0) and the same exit condition;
4. stop at `X_j`, applying the no-entry-on-a-target-bar rule (§4.2.3).

The episode simulator only serves the "∨ R1" reading. A rule read alone can keep the strategy out
after `X_j`, so it goes through the full re-simulation.

It returns every leg (entry, exit, reason), the episode ratio against the baseline, and the blocked
signals with their shadow results. A Python loop over one trade's bars, run only on the trades where
the exit fires: milliseconds for a period.

## 6. Statistics and guardrails

The project's history is the reason for this section. In-sample rank has not predicted out-of-sample
rank anywhere (confluence ρ = +0.056, rotation ρ = −0.69).

- **Periods**:
  - discovery 2021-01-01 → 2023-12-31;
  - validation 2024-01-01 → store end (2026-08-19);
  - the forward window after the store end is read **once**, after the choice.
- **Asset and interval: BTCUSDT at 15m first** (user, 2026-12-03), execution «Previous bar's band».
  - The strategy's own parameters are **frozen before the run**, not co-optimised with the exits:
    **KAMA 96, ATR 32, ×3** (user, 2026-12-03, §1). Chosen by calendar duration (24 hours, 8 hours),
    not fitted, which keeps the validation of the baseline clean. The 15m tuned defaults (KAMA 10,
    ATR 5, ×3) are stale (§8, item 5) and are not used.
  - A single asset loses the cross-asset check the project relies on. It is replaced by consistency
    across quarterly windows, a plateau on the grid, and **ETHUSDT at 15m as an untouched
    confirmation**: never looked at during discovery, read once after the choice.
  - The five assets of `ricerca-quant-ml.md` and the fifteen `klines.DEFAULT_SYMBOLS` come after, if
    BTC gives a candidate.
- **Windows**: quarterly, with the extension rule decided on 2026-12-03 (`backtest-strategie.md` §8,
  defect 6). A trade open at a window's end extends the window until it closes, and the next window
  starts there.
- **Few losers.** Of the order of 150 trades a year, so about 450 in discovery and 45 in the worst
  decile. A Wilson interval on a share at n = 45 is about ±15 points:
  - report Wilson intervals on the shares;
  - bootstrap Δ by month blocks;
  - when re-arm rules are compared, compare them **paired per episode**, never by totals (§4.2.3).
- **Multiplicity.** Count the cells: conditions × grid values in stage 1, plus shortlisted exits ×
  re-arm rules in stage 2. Pick **on a plateau**, never by maximum (CLAUDE.md, "The starting values
  depend on the interval"): on BTC alone, the median rank across the discovery quarters stands in for
  the median across symbols. `scripts/multiplicity.py` gives the deflated Sharpe at the honest trial
  count.
- **Reference criterion**, single-asset version. **Agreed with the user on 2026-12-03 as a
  reference, not as a binding rule**: the decision to adopt an exit is the user's, taken on what the
  real data show. What keeps the reference useful is that it is written before the run and that the
  report prints every point with its value and whether it is met, so any decision is visible against
  it. The reference, on BTC 15m validation:
  1. bar-level max drawdown falls by at least 20% relative to the baseline;
  2. in at least 60% of the validation quarters where the exit fires, the quarter's max drawdown is
     lower than the baseline's;
  3. net return falls by no more than 10% relative to the baseline;
  4. at most 5% of the baseline winners become losers;
  5. at most two free parameters plus the re-arm rule, and the chosen cell sits on a plateau: both
     neighbours on each axis keep the sign of Δ drawdown in discovery;
  6. on ETHUSDT 15m, read once, Δ drawdown has the same sign. Otherwise the result is flagged as
     BTC-specific.

  **The gate G is read differently**, because the user treats it as a risk rule (§3.1): what matters
  is whether it lowers the bar-level drawdown in validation and removes the long exposure to bear
  phases as intended. Its cost — the net return given up and the bear-market winners blocked — is
  reported in full, but it is not a pass/fail condition.
- **Matched-exposure random control.** The strategy with and without the exit, against random holds
  of the same length (`swing_structure.control` does this). It says whether the *when* of the entries
  is skill.
- **Random-walk null for every exit.** On a driftless walk no exit can raise the expected gross result
  (optional stopping), but almost any stop lowers the drawdown and the tail, at the price of the win
  rate and the fees. So part of a drawdown reduction is mechanical. Run each shortlisted condition
  on driftless walks with the frozen baseline (log returns with drift −σ²/2 so the price is a
  martingale, twelve sub-steps per bar for the intrabar path, the open position marked to market;
  note that `_candles` in `tests/test_atr_bands.py` has zero *log* drift and is not driftless) and report its Δ drawdown and Δ net there: on the store it must do
  better than on the walk, or the "saving" is only the shape of a stop.

## 7. Implementation plan

1. **`src/cryptofarm/trading/trade_book.py`**, a library with no Streamlit:
   - `costruisci(frame, buys, sells, params) -> TradeBook`, holding S, T, P, offsets and the key;
   - the signals layer and `next_exit` of §5.5, and the trade-relative columns of §5.2;
   - `salva` / `carica` (parquet + JSON).
2. **`src/cryptofarm/trading/exit_conditions.py`**:
   - the `Condizione` registry with C1-C9 and C11 (C10 excluded by the user), and G as a flag at
     entry (`hourly_rotation.regime` computes it);
   - **later, only if a condition passes screening**: the `Riarmo` registry with the options of
     §4.2.2, and `episodio(book, j, uscita, riarmo)`, the episode simulator of §5.5.
3. **`scripts/atr_exit_lab.py`**, the CLI over the store:
   - defaults `--symbols BTCUSDT --interval 15m --execution precedente`; `--since/--until`,
     `--windows Q` (quarterly, with extension);
   - `--stage screen | rearm | confirm`, the tiers of §5.4; `screen` is the first and the only one
     until something passes;
   - `--confirm-symbol ETHUSDT`, refused unless the choice has been written to a file first, so the
     untouched asset stays untouched;
   - output: the screening table of §5.4 (G included), the C11 map, the reference criterion of §6
     point by point (value, met or not) and, later, the episode table to
     `reports/atr_exits_*.csv`;
   - `--selfcheck` on synthetic candles, like the other labs.
4. **A hook in `strategies.atr_buy_sell_simulation`**:
   - `uscite: tuple[Condizione-with-params, ...] = ()` and `riarmo: str = "obiettivo"` (R1),
     evaluated inside the loop on the same functions the book uses, so screening and re-simulation
     cannot drift apart;
   - `regime: pd.Series | None = None`, the gate G: entries are skipped where it is off;
   - with the defaults the golden master must not move.
5. **Tests**:
   - causality by truncation, inside trades, for every condition and for G (the daily bar still
     forming must not be read);
   - the leg path and P's fast path give the same booleans (§5.3);
   - under R1, the book's counterfactual equals the full re-simulation, trade for trade;
   - G never opens a trade on a bar where it is off; with G always on, the trades equal the
     baseline's;
   - empty `uscite` and no `regime` → golden unchanged;
   - when the re-arm is built: the episode simulator equals the full re-simulation for every rule ∨
     R1; while an episode is open, no entry on a bar that touches the upper band (§4.2.3); the re-arm
     prevents the one-bar `stop / entry` sequence.
6. **Page, later**:
   - the exit reason on hover (the third element of the signal tuple);
   - a «Trade autopsy» table from T (MAE/MFE in ATR₀, bars held, class);
   - an MAE-vs-final-result scatter, winners and losers coloured apart (blue/orange, CLAUDE.md
     colour rules);
   - `uscite` exposed in the sidebar only after a condition passes §6.

## 8. Other items from the 2026-12-03 conversation, agreed and not implemented

1. **Windowed batch measurements extend a window until its open trade closes.** Recorded in
   `backtest-strategie.md` §8, defect 6. A window that ends flat closes on its nominal date. Batch tools
   only; the page's single-period view is unchanged and still drops a trade open at the end of the
   period.
2. **Re-measure «ATR Bands» in its three executions** on the store, by quarterly windows against buy &
   hold, with the matched-exposure random control (`HANDOFF.md`, open work). Every earlier ATR Bands
   number used the old fill, a price no order could get.
3. **Fee per execution.** Close execution is a market order (taker, ~0.05%), the two limit executions
   are maker (0.02%), defensive exits are taker. The page has one fee field. Proposal: one maker fee
   and one taker fee, applied per leg according to how that leg was filled. `pnl.maker_fills` already
   folds the fee difference into the price for its taker fallback, and the same trick works here
   without changing the engine's signature.
4. **Touch versus trade-through for the previous-bar limit.** The strategy fills when the low
   *touches* the level. `pnl.maker_fills` (`through=True`) requires the price to trade *through* it,
   because at the touch there is a queue ahead. Measure both: if the result depends on the touches,
   the 80% WR is partly queue position.
5. **`tuned_defaults.py` for «ATR Bands» is stale.** It was measured with the old fill. The inert
   `STOP_LOSS_PERCENT: 99` keys were removed by hand in PR #17 because the store was not reachable.
   Regenerate with `scripts.tune_defaults --all-intervals --save` once the sweep runs the new
   executions. The sweep calls the close execution today, and `"precedente"` must be added to its grid.
6. **The live band on real candles.** How far the recomputed band follows the price is about
   `ATR_MULTIPLIER / ATR_WINDOW` plus KAMA's share. On a random walk, one ATR of drop moves it 0.52
   ATR at KAMA 100 / ATR 6 / ×3, and 0.12 at KAMA 100 / ATR 30 / ×3. Check on the store, and compare
   the three executions' trade sets.
7. **Entry-side filters stay out, with one exception the user proposed: the bear-market gate G**
   (§3.1). Otherwise the position is always opened, and the entry context may still choose *which
   exit rule* a trade gets (C8): the agreed way to use "false entry" information without skipping
   entries. G is measured as a variant of its own, so the two readings stay separable.

## 9. Decisions and open questions

**Decided by the user on 2026-12-03**, already applied in the sections above:

- **Large loser = the worst 10% of trades** (§5.4), computed per period on the baseline trades, with
  the threshold printed.
- **No partial exits**: C10 is excluded (§3).
- **First study on BTCUSDT at 15m** (§6), «Previous bar's band».
- **Re-arm**: options only, recorded in §4.2. PSAR and price-based re-arm (buying back cheaper)
  are excluded: in a decline that goes on, the latter buys and sells on ever lower lows. The user's
  options: back above KAMA for N bars; a close above a medium-period EMA on a higher interval.
- **Bear-market gate G** (§3.1): proposed by the user — no new entries while BTC is under its daily
  100-day mean. Trading long in a bear market is judged too risky in principle, so the bear-market
  winners it blocks are an accepted cost and G is judged as a risk rule (§6).
- **Baseline configuration, frozen**: KAMA 96 (24 hours at 15m), ATR 32 (8 hours), multiplier 3,
  KAMA constants 2/30 (§1, §6).
- **Order of work**: first conditions that actually avoid the bad trades; the re-arm only after one
  passes.

- **Adoption criterion** (§6): the single-asset version as proposed, kept **as a reference, not a
  binding rule**. The decision is taken on the real data; the report prints each point against it.

**Still open**:

- **The re-arm set**, only once a condition passes screening: chosen and declared before it is
  measured.
