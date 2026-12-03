# «ATR Bands»: defensive exits and the trade book — design, not implemented

Date: **2026-12-03**. Status: **nothing in this document is implemented.** It records what was
discussed with the user on 2026-12-03, after PR #17 gave «ATR Bands» three executions, and it is
written so that whoever picks it up can build it without re-deriving the reasoning. Section 8 also
collects the other items of that conversation that were agreed and left for later. The user's
answers to the first round of questions, given the same day, are in §9 and already applied here;
the re-arm after a defensive exit is studied in §4.2.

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
  first study runs on **BTCUSDT at 15m**; the old PSAR re-arm is out, and the re-arm rule is still to
  be found (§4.2).
- Before reading a win rate as skill: on a driftless random walk the same rule has a 63-70% win rate
  (ATR 6, KAMA 100, ×3 → 63%; ×1.6 → 70%), because buying under the mean and selling over it without
  a stop gives many small wins and few large losses. A WR of 80% is above that baseline. One of 63%
  would not be.

## 1. How the strategy loses

Previous-bar execution, the user's usual configuration (KAMA 100, ATR 6, multiplier 3, mostly 15m):

- entry when `Low[i] <= Lower_Band[i-1]`, filled at `min(Open[i], Lower_Band[i-1])`;
- exit when `High[i] >= Upper_Band[i-1]`, filled at `max(Open[i], Upper_Band[i-1])`;
- `Lower/Upper_Band = KAMA ∓ k·ATR`, so the target sits about `2k` ATR above the entry when KAMA is
  flat (~6 ATR at k = 3).

There is no stop, so **every trade eventually exits at the upper band**. A loser is a trade whose
upper band came down below the entry price before the price reached it. Three shapes produce one:

1. **Sharp crash.** ATR 6 reacts within a few bars, the bands widen, and a price far below the entry
   can be back "inside" the bands only because the ATR exploded. Conditions measured against the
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

### C1 — time outside the band (the user's first proposal)

It catches shape 2 well: the price sits under a lower band that KAMA keeps high. Things to know:

- with **ATR 6** the band width is noisy. A crash widens the band and brings the price back
  "inside" (shape 1), which resets a *consecutive* counter. C1b (N of the last m) is the more robust
  version;
- **N tied to a window changes meaning with the window**: N = `KAMA_WINDOW` = 100 is 25 hours at 15m
  and 4 days at 1h. Measure N in bars, but also check it against the holding-time distribution of the
  winners (§5.4): it only works if winners rarely spend N bars under the band.

### C2 — the deep band (the user's second proposal), and why the moving version may never fire

With the moving version C2a there is the same effect as the live band of PR #17. On a new low the
true range grows by Δ, ATR 6 grows by Δ/6, and the deep band `KAMA − M·k·ATR` moves down by `M·k·Δ/6`.
At **M·k ≥ ATR_WINDOW** (M = 2, k = 3, ATR 6) the deep band falls as fast as the price, so a monotone
crash never reaches it — in exactly the case it is meant for. Only the bars where the ATR *stops*
growing let the price catch up.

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
8. **C2a** last: it probably never fires in the crashes it targets (see C2).

## 4. Rules every defensive exit must share

### 4.1 How the exit is executed

The same principle as the previous-bar entry: the chart must show what a bot would have done.

- **Conditions read on the close** (C1, C3-C7, C9, C11): exit at the **open of bar t+1**, a market
  order, so a **taker** fee. Exiting "at the close of t" is acceptable only as the same market order
  sent right after the close; the two differ by the gap.
- **Price levels known in advance** (C2b, the break-even of C9): a **stop order** resting at the level.
  Filled at the level, or at the open when the bar gaps through it. Taker fee, and a slippage
  allowance (start with 0.05%).

### 4.2 Re-arming after a defensive exit — mandatory, and half of the design

In previous-bar mode the strategy re-enters as soon as a low touches `Lower_Band[t-1]`. After a
defensive exit the price is usually still under the band, so **it would buy back on the next bar**,
and the stop would only add commissions. The confluence strategy hit exactly this
(`stop / entry / stop / entry` one bar apart, `strategia-confluenza.md`; CLAUDE.md, "entry is
edge-triggered after an exit").

- **This is the only exception to "the position is always opened on the signal"**, and it applies
  only between a defensive exit and the re-arm. Ordinary entries are untouched.
- **The PSAR re-arm of the old page is excluded** (user, 2026-12-03). On the merits too: PSAR flips
  on every bear-market bounce, so as a re-arm it buys back exactly the dead-cat bounces a defensive
  exit is meant to avoid, and its step and maximum (0.01 / 0.4 on the old page) were never measured.
- The re-arm rule is a parameter like the others and counts in the multiplicity (§6).

#### 4.2.1 The structural fact: every episode ends at the cut trade's original exit

The bands do not depend on the position. Take a baseline trade `j` (no defensive exits) entered at
bar `E_j` and exiting at `X_j`, the first bar after `E_j` with `High ≥ Upper_Band[t-1]`. Then:

- any trade re-entered inside `(defensive exit, X_j)` meets the same exit rule on the same bars, so
  it exits **at `X_j`, at the same price**, unless a second defensive exit cuts it first;
- if every re-arm rule also re-arms at the first touch of the target (**R1** below), then at `X_j`
  the defensive strategy either exits together with the baseline or is flat and armed. From
  `X_j + 1` the two strategies are identical again.

Consequences:

- **the defensive layer is a sum of independent episodes**, one per cut trade, each confined to the
  cut trade's original life `(E_j, X_j]`;
- **no baseline trade is ever missed or shifted**: during an episode the baseline was inside trade
  `j` and took no other entry;
- the trade book's path rows P cover exactly `(E_j, X_j]`, so they hold every bar an episode needs.
  Exit + re-arm can be evaluated **exactly** on the book, one episode at a time (§5.5), not
  approximately;
- final equity against the baseline is the product of the episode ratios. The drawdown still needs
  the equity path, rebuilt from the episodes.

One edge case breaks it and needs a rule. A flat, armed strategy could buy on `X_j` if that bar also
touches the lower band, while the baseline cannot (same-bar rule). **Rule: while an episode is open,
no entry on a bar that touches the upper band.** Rare, and a test holds it (§7).

#### 4.2.2 When buying back pays: the arithmetic

Cut trade entered at `e`; defensive exit at `x` (taker fee `f_t`); re-entry at `r` (maker limit,
`f_m`); final exit at `U`, the same price the baseline gets (§4.2.1).

| path | result | better than holding iff |
|---|---|---|
| baseline | `(U/e)·(1−f_m)²` | — |
| exit, no re-entry before `X_j` | `(x/e)·(1−f_m)·(1−f_t)` | `U < x·(1−f_t)/(1−f_m)`: the exit was **true**; otherwise **false** |
| exit, one re-entry that reaches `X_j` | `(x/e)·(1−f_m)·(1−f_t) · (U/r)·(1−f_m)²` | ratio to baseline `(x/r)·(1−f_t)·(1−f_m)` > 1, i.e. **`r < x·(1−f_t)·(1−f_m)` ≈ `x·(1 − 0.07%)`** |

Whether a re-entry pays depends **only on buying back below the exit price by more than the round
trip**, not on whether the exit was true or false. What follows:

- **immediate re-entry** (price still under the band, next open ≈ `x`) is a round trip at about −0.07%
  plus slippage, every time. That is the churn of `strategia-confluenza.md`;
- on a **false** exit (a V), any re-entry below `U` recovers part of the cost. A re-entry above `x`
  still loses against holding, but less than staying out (`x/U`);
- on a **true** exit, a re-entry above `x` gives back part of the saving. One below `x` adds to it if
  the episode then reaches the target; if the decline goes on, a second defensive exit realises the
  second leg's loss (`x₂ < r`): **churn**;
- hence the trade-off between the two families below. **Confirmation rules** buy back after the turn,
  usually above `x`: they help false exits and hurt true ones. **Price rules** buy back below `x` by
  construction: they help when the episode ends at the target, and hurt through churn when the
  decline continues.

Earliest re-entry: a close-read exit fills at the open of `t+1`, and the same-bar rule forbids a
re-entry on `t+1`, so `t+2`; a resting stop fills inside `t`, so `t+1`.

#### 4.2.3 The candidates

Principle: **re-arm on the negation of the exit's reason, with hysteresis**. The exit threshold and
the re-arm threshold sit on opposite sides of a band, as the confluence entry re-arms only below
`soglia − isteresi`. Without the band the state flaps on every bar near the threshold.

Every rule except R0 is **OR'd with R1**. That keeps §4.2.1 exact and rules out a permanent lockout.
Conditions are read on the close of bar `t`; entries are allowed from `t+1`.

| id | re-arm when | mirror of | params |
|---|---|---|---|
| R0 | at once (no rule) — **reference only**, it measures the churn | — | — |
| R1 | **target touched**: `High[t] ≥ Upper_Band[t-1]`, the bar the cut trade would have exited | — | — |
| R2 | **cheaper**: from the bar after the exit, the re-entry limit rests at `min(Lower_Band[t-1], x·(1−c) − D·ATR_x)` | C2b, C4, C11 | D |
| R3 | **back inside**: q consecutive closes above `Lower_Band` | C1 | q |
| R4 | **higher low**: a level-0 swing low confirmed (its `confirmed` bar) above the lowest low since the exit, or a close above the last lower high since the exit | C5 | swing level |
| R5 | **volatility normalised**: `ATR[t] / ATR_x ≤ ρ`, with `ATR_x` the ATR at the exit | C7 | ρ |
| R6 | **efficiency lost**: `ER_n[t] ≤ e'`, with `e' < e` of C6 | C6 | e' |
| R7 | **regime favourable** again | C8 | — |
| R8 | **momentum turn**: a close above the previous bar's high, or KAMA's slope ≥ 0 | — | — |
| R9 | **cooldown**: N bars since the exit | — | N |

Notes:

- **R1 is the default and the conservative choice.** With R1 alone the defensive strategy is exactly
  "the baseline with some exits moved earlier": no re-entry, no churn, no missed baseline trade.
  Every other rule is a bet that buying back before the target pays.
- **R2 is the only rule that controls `r`.** It changes the entry price, not only its timing: during
  the episode the limit rests below the band. It is still a resting limit whose level is known when
  the bar opens, so maker, like «Previous bar's band». `c` is the round trip (`f_t + f_m` +
  slippage); `D = 0` means "anything cheaper than the exit after costs".
- **R4 must date pivots by their `confirmed` bar** (C5). Levels above 1 confirm too late for an
  episode.
- **R7 only makes sense paired with C8.**
- **R9 is last a priori**: time says nothing about the price. It is in the table as the reference for
  "does the condition matter, or only the delay".

**Proposed pre-declared set**, to keep the multiplicity small: R1, R2, R4, and **R2 ∨ R4** ("cheaper or
confirmed"), each ∨ R1, plus the mirror of each shortlisted exit if it is not already in (R3 for C1,
R5 for C7). At most five rules per exit; R0 reported as a reference, not as a candidate.

#### 4.2.4 How the re-arm rules are measured

- **On the episodes, paired.** Every rule runs on the same cut trades. Per episode, take the log ratio
  against R1 and against the baseline. A paired test (sign test, Wilcoxon signed-rank, block bootstrap
  by month) is far more powerful than comparing totals, and with tens of episodes it is the only one
  that can see anything.
- **Reported per rule, split by true and false exit**:
  - re-entry rate, and `r/x − 1` in `ATR_x` units;
  - churn: the share of re-entries cut by a second defensive exit, and what those cost;
  - the episode log ratio against the baseline and against R1: median, mean, worst decile;
  - time out of the market inside episodes;
  - **blocked signals**: entry signals inside the episode while disarmed, each with the result of its
    shadow trade (§5.5). These are the rule's missed opportunities, measured against re-entering
    there.
- **Two stages**, so that the re-arm does not multiply the exit grid:
  1. every exit screened with R1 only, which is exact (§4.2.1);
  2. the shortlisted exits (at most three) against the pre-declared re-arm set.
- Then the finalists are re-simulated inside the strategy loop, which must reproduce the episode
  accounting trade for trade (a test, §7).

#### 4.2.5 How much data there is, on BTC at 15m

Of the order of 150 trades a year, so about 450 in discovery (2021-2023) and 45 in the worst decile.
An exit that cuts 10-20% of trades gives 45-90 episodes in discovery. That is enough for a paired
sign test to see a large effect, not a small one, and a Wilson interval on a share at n = 45 is about
±15 points. Hence few rules, paired tests, no fine grid on the re-arm.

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
- **The re-arm rules share the shape**: `Riarmo(nome, griglia, valuta)`, where `valuta` reads F and
  the exit's state (`x`, `ATR_x`, the exit bar) and returns the bars on which it re-arms. R1 is OR'd in
  by the episode simulator, not by each rule.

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
- **The counterfactual "every trade exits at its first fire" is exact only under re-arm R1**
  (§4.2.1): with R1 nothing else in the sequence of trades changes. Under any other re-arm (always ∨
  R1) the episode simulator (§5.5) is exact instead. The full re-simulation is the check that the
  strategy loop and the book agree, and the source of the bar-level equity.

**Three tiers**:
1. **Screening.** The counterfactual on the book under R1, over every condition × grid value. Seconds.
2. **Episodes.** The shortlisted exits against the pre-declared re-arm set (§4.2.3), paired per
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
2. disarmed: evaluate the re-arm rule bar by bar, always ∨ R1;
3. once armed, re-enter at the first entry fill (R2: at its own limit). The new leg gets its own
   state (entry price, ATR₀, k = 0) and the same exit condition;
4. stop at `X_j`, applying the no-entry-on-a-target-bar rule (§4.2.1).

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
  - The strategy's own parameters are **frozen before the run**, not co-optimised with the exits.
    Proposed: the user's page configuration (KAMA 100, ATR 6, ×3, §1). The 15m tuned defaults (KAMA
    10, ATR 5, ×3) are stale (§8, item 5). The user's configuration was chosen by eye, possibly on
    periods inside validation: that weakens the validation of the baseline, not of the exits, which
    are measured as a difference against that same baseline.
  - A single asset loses the cross-asset check the project relies on. It is replaced by consistency
    across quarterly windows, a plateau on the grid, and **ETHUSDT at 15m as an untouched
    confirmation**: never looked at during discovery, read once after the choice.
  - The five assets of `ricerca-quant-ml.md` and the fifteen `klines.DEFAULT_SYMBOLS` come after, if
    BTC gives a candidate.
- **Windows**: quarterly, with the extension rule decided on 2026-12-03 (`backtest-strategie.md` §8,
  defect 6). A trade open at a window's end extends the window until it closes, and the next window
  starts there.
- **Few losers.** About 450 trades in discovery, about 45 in the worst decile (§4.2.5):
  - report Wilson intervals on the shares;
  - bootstrap Δ by month blocks;
  - compare re-arm rules **paired per episode**, never by totals (§4.2.4).
- **Multiplicity.** Count the cells: conditions × grid values in stage 1, plus shortlisted exits ×
  re-arm rules in stage 2. Pick **on a plateau**, never by maximum (CLAUDE.md, "The starting values
  depend on the interval"): on BTC alone, the median rank across the discovery quarters stands in for
  the median across symbols. `scripts/multiplicity.py` gives the deflated Sharpe at the honest trial
  count.
- **Pre-registered adoption criterion**, single-asset version (proposal, to agree with the user
  *before* the validation run). A defensive exit with its re-arm rule is adopted only if, on BTC 15m
  validation:
  1. bar-level max drawdown falls by at least 20% relative to the baseline;
  2. in at least 60% of the validation quarters where the exit fires, the quarter's max drawdown is
     lower than the baseline's;
  3. net return falls by no more than 10% relative to the baseline;
  4. at most 5% of the baseline winners become losers;
  5. at most two free parameters plus the re-arm rule, and the chosen cell sits on a plateau: both
     neighbours on each axis keep the sign of Δ drawdown in discovery;
  6. on ETHUSDT 15m, read once, Δ drawdown has the same sign. Otherwise the result is BTC-specific and
     the exit is not adopted.
- **Matched-exposure random control.** The strategy with and without the exit, against random holds
  of the same length (`swing_structure.control` does this). It says whether the *when* of the entries
  is skill.

## 7. Implementation plan

1. **`src/cryptofarm/trading/trade_book.py`**, a library with no Streamlit:
   - `costruisci(frame, buys, sells, params) -> TradeBook`, holding S, T, P, offsets and the key;
   - the signals layer and `next_exit` of §5.5, and the trade-relative columns of §5.2;
   - `salva` / `carica` (parquet + JSON).
2. **`src/cryptofarm/trading/exit_conditions.py`**:
   - the `Condizione` registry with C1-C9 and C11 (C10 excluded by the user);
   - the `Riarmo` registry with R0-R9;
   - `episodio(book, j, uscita, riarmo)`, the episode simulator of §5.5.
3. **`scripts/atr_exit_lab.py`**, the CLI over the store:
   - defaults `--symbols BTCUSDT --interval 15m --execution precedente`; `--since/--until`,
     `--windows Q` (quarterly, with extension);
   - `--stage screen | episodes | confirm`, the three tiers of §5.4;
   - `--confirm-symbol ETHUSDT`, refused unless the choice has been written to a file first, so the
     untouched asset stays untouched;
   - output: the screening table of §5.4, the C11 map and the episode table of §4.2.4 to
     `reports/atr_exits_*.csv`;
   - `--selfcheck` on synthetic candles, like the other labs.
4. **A hook in `strategies.atr_buy_sell_simulation`**:
   - `uscite: tuple[Condizione-with-params, ...] = ()` and `riarmo: str = "obiettivo"` (R1),
     evaluated inside the loop on the same functions the book uses, so screening and re-simulation
     cannot drift apart;
   - with the default `()` the golden master must not move.
5. **Tests**:
   - causality by truncation, inside trades, for every condition and every re-arm rule;
   - the leg path and P's fast path give the same booleans (§5.3);
   - under R1, the book's counterfactual equals the full re-simulation, trade for trade;
   - under every other re-arm rule, the episode simulator equals the full re-simulation, trade for
     trade;
   - while an episode is open, no entry on a bar that touches the upper band (§4.2.1);
   - empty `uscite` → golden unchanged;
   - the re-arm rule prevents the one-bar `stop / entry` sequence; R0 reproduces it, on purpose.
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
7. **Entry-side filters stay out for now** (the user: the position is always opened). The entry
   context may still choose *which exit rule* a trade gets (C8). That is the agreed way to use "false
   entry" information without skipping entries.

## 9. Decisions and open questions

**Decided by the user on 2026-12-03**, already applied in the sections above:

- **Large loser = the worst 10% of trades** (§5.4), computed per period on the baseline trades, with
  the threshold printed.
- **No partial exits**: C10 is excluded (§3).
- **First study on BTCUSDT at 15m** (§6), «Previous bar's band».
- **Re-arm**: not defined yet and to be studied carefully; the old PSAR rule is excluded. Studied in
  §4.2.

**Still open**, to settle before the validation run, not after:

- **The adoption criterion of §6**, single-asset version: as proposed, or with different thresholds?
- **The baseline configuration to freeze**: KAMA 100, ATR 6, ×3 (§1), or another?
- **The pre-declared re-arm set** (§4.2.3): R1, R2, R4, R2 ∨ R4, plus the mirror of each shortlisted
  exit, or a different set?
