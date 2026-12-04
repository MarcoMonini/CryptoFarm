# «ATR Bands»: defensive exits, the trade book, and the bear-market gate

Date: **2026-12-04**, measured. This document replaces the design of 2026-12-03, which was written
before anything was built; the decisions the user took that day are preserved in §10 and every one
of them was honoured. The store was updated the same day and now ends **2026-12-03**, which gave a
genuinely clean forward window — the first one this project has ever read.

Built: `trading/trade_book.py`, `trading/exit_conditions.py`, `scripts/atr_exit_lab.py`, and 97 new
tests. Measured: the baseline in its three executions, forty-five exit cells over three periods and
two assets, the random-walk null, the matched-exposure control and the multiplicity correction.

Every table this run produced, the forty-five cells and the continuation map included, is gathered
in [`atr-bands-results.md`](atr-bands-results.md). This document keeps the method, the controls and
the decisions.

## 0. The answer, at a glance

| strand | verdict | the number that decides it |
|---|---|---|
| **G, the bear-market gate** (the user's proposal) | **passes** — the first entry-side rule in this project to clear the matched-exposure control on two assets and three periods | drawdown down and net up in **6 of 6** asset × period cells; the matched-exposure percentile rises in all six (BTC discovery 24.8 → 69.3, ETH discovery 14.8 → 91.8) |
| C2b, the depth stop at 12 ATR₀ | **candidate, flagged BTC-specific** — not adopted | the only cell that **spares the winners** and is positive on both axes in all three BTC periods (Δ net +7.8 / +7.3 / +3.6 pt, Δ drawdown −9.6 / −20.0 / −52.4%), and on ETH discovery Δ drawdown comes out **+7.7%**, the wrong sign |
| C3, "the target is under water" | closed — the saving is the shape of a stop | fires on 100% of losers and 0.7–1.9% of winners, the most discriminating rule in the table, but the driftless walk gives Δ drawdown −14.1% against the store's −15.4% in discovery |
| C6 at efficiency 0.5, the efficient-downtrend exit | **candidate, undeclared** — the next round's cell | the largest effect of the whole grid on both axes in all three periods (Δ net +37.4 / +20.4 / +5.3 pt, Δ drawdown −30.0 / −43.4 / −58.4%), 4–8× its own random-walk null, and it fails criterion point 4: **5.8–7.5% of the winners become losers** |
| C1, C1b, C2a, C4, C5, C7, C9, C9b | closed | each fails a declared control: see §5. C1 at n=32 is **worse than the random walk** (store −7.1 / +10.6 / −9.2% against the walk's −14.6%) |
| **the baseline itself**, all three executions | **does not work at the maker fee** | profit factor 0.96–1.05 over nine years, 46–54% of quarterly windows won against buy & hold, and the *when* sits at the 24.8th percentile against random block-shifts in discovery |

**The one-line reading.** No defensive *exit* survives its controls. What survives is the user's
entry block: not trading long while BTC is under its daily 100-day mean. And the baseline it
protects is, on its own, a breakeven strategy — so G is the result here, not an improvement to one.

## 1. What was built, and what was deliberately not

The design's §7 listed a trade book with a parquet cache, a per-bar table `P` with CSR offsets, a
condition registry, the lab, a hook inside `strategies.atr_buy_sell_simulation`, six families of
test and page work. Three of those were dropped before writing them, and the reasons are worth
keeping because they are the kind of thing that gets rebuilt by habit:

- **the parquet cache keyed by a hash of the parameters.** The indicator frame builds in 0.7 s over
  nine years of 15m candles and the trace is instant. A cache with a key, a sidecar and an
  invalidation rule would guard nothing;
- **`P`, the per-bar table.** §5.3 of the design already said a condition has to be written on a
  *leg*, because a re-entry inside an episode is a new leg with its own entry price, ATR₀ and bar
  count, and that `P` was "the fast path for the first leg" needing a test to keep the two paths
  equal. That is two implementations of one thing. Conditions read the leg; C11 accumulates its
  state in the same walk;
- **the hook inside the page's strategy.** Under re-arm R1 the book's counterfactual is exact
  (§4.2.3 of the design, and it is right), so screening never needed a re-simulation. The gate G
  does change which entries happen, so it lives in `trade_book.traccia`. The page's strategy and
  the golden master were never touched, and a parity test compares the book's trades against
  `atr_buy_sell_simulation`'s own signals, times and prices, for all three executions — that test
  is what the hook would have been for.

The **re-arm** (§4.2 of the design) was not built, by the user's order of work: it comes only after
an exit passes screening, and none did.

## 2. The baseline, re-measured — the first honest numbers

Every «ATR Bands» number written before 2026-12-03 used the old fill, a band computed with the
bar's own close, a price no order could get. None had been redone. `--stage baseline` is the
re-measurement, by quarterly windows with the extension rule of `backtest-strategie.md` §8 defect 6
(a window holding an open trade extends until it closes), at the 0.02% maker fee.

Baseline frozen by the user: **KAMA 96, ATR 32, ×3**, KAMA constants 2/30, on BTCUSDT 15m.

| period | execution | trades | net | buy & hold | max DD | B&H DD | WR | PF | windows won | percentile of the *when* |
|---|---|---|---|---|---|---|---|---|---|---|
| discovery 2021-2023 | close | 447 | −22.47% | +56.44% | 64.36% | 77.23% | 66.7% | 0.96 | 46.2% | 28.5 |
| | live band | 453 | +0.94% | | 60.58% | | 67.6% | 1.00 | 46.2% | 30.8 |
| | previous bar | 471 | −12.25% | | 61.64% | | 68.2% | 0.98 | 53.8% | 24.8 |
| validation 2024→2026-08 | close | 415 | +27.04% | +51.69% | 36.97% | 53.84% | 68.9% | 1.05 | 50.0% | 69.5 |
| | live band | 421 | +26.61% | | 38.70% | | 67.9% | 1.05 | 50.0% | 73.0 |
| | previous bar | 431 | +23.49% | | 40.38% | | 68.0% | 1.05 | 50.0% | 72.8 |
| forward 2026-08→12 | close | 34 | −5.11% | −15.03% | 14.91% | 41.19% | 64.7% | 0.80 | 50.0% | 53.0 |
| | live band | 36 | −4.53% | | 15.41% | | 63.9% | 0.83 | 50.0% | 55.8 |
| | previous bar | 37 | −4.71% | | 16.04% | | 64.9% | 0.83 | 50.0% | 53.3 |

Four readings, and they matter more than anything else in this document:

- **the three executions are indistinguishable, and their order flips between periods.** Discovery
  ranks live band > previous bar > close; validation ranks close > live band > previous bar. The
  user's preference for «Previous bar's band», formed on the page, is neither confirmed nor
  contradicted by the batch: the spread between executions is smaller than the spread between
  periods. §8 item 6 of the design — "compare the three executions' trade sets" — is answered: they
  are the same strategy;
- **the win rate is 64–69%, never 80%.** The ~80% the user saw on the page came from KAMA 100 /
  ATR 6 over selected stretches. Against the driftless-walk null for this exact configuration,
  reproduced here at 63.7% over 1,861 trades, 68% is about two standard errors. Real, small;
- **the profit factor is 0.96–1.05.** At the maker fee this strategy sits on breakeven, with about
  50% of the time in the market;
- **the *when* is not skill.** Against the same positions shifted in block — exposure, trade count
  and durations preserved — discovery sits at the **24.8th** percentile, i.e. worse than chance.
  Validation reaches 72.8. No consistent timing edge.

The one period where the strategy beats holding is the forward window, −4.7% against −15.0%, which
is a bear market. That is the same observation G makes, from the other side.

## 3. How the strategy loses, measured

There is no stop, so every trade eventually exits at the upper band, and a loser is a trade whose
band came down below the entry before the price reached it. The design named three shapes: a sharp
crash, a grinding decline at low efficiency, and a change of structure. The trade book prices them.

**MAE of the baseline trades, in ATR₀ units** (BTC 15m; a large loser is the worst 10% of net, the
user's definition, threshold −4.33% in discovery and −2.74% in validation):

| class | n | median | p5 | p1 | min |
|---|---|---|---|---|---|
| winners | 321 | −2.27 | −8.71 | −15.36 | −23.11 |
| small losers | 102 | −11.31 | −23.60 | −35.40 | −39.95 |
| large losers | 48 | −27.24 | −70.23 | −116.07 | −126.93 |

Validation reproduces it closely (winners p5 −8.34, p1 −12.69; large losers median −28.19).

**Holding time, in bars:** winners median 66 / p90 144; small losers 158 / 273; large losers 270 /
393. The separation the design hoped for exists — but it also exists on a driftless walk, which is
why §5 exists.

**This distribution is what chooses C2b's level**, and it exposed a defect in the pre-registered
grid: §3 of the design said "if 95% of winners never go below entry − 6·ATR₀, a stop at 6 costs at
most 5% of the winners", yet the declared grid was 2–8 ATR₀ while the measured p5 is −8.7 and the p1
is −15.4. The grid stopped **just before the only levels that can spare the winners**. It was
extended to 24 by percentile of the winners' MAE — the design's own procedure — and not by which
cell returned most. Forty-five cells instead of forty.

## 4. The screening

`--stage screen` runs the counterfactual of §5.4: every trade exits at its first fire, which is
exact under re-arm R1, so no re-arm decision is needed. Shares carry Wilson intervals; at n = 45 —
the size of the worst decile — that interval is about ±15 points, which is why they are printed.

**The shortlist is taken among the cells that spare the winners**, not by drawdown alone. Ranking by
Δ drawdown puts C2b at 2 ATR₀ on top: it halves the drawdown and turns 41% of the winners into
losers. Sparing the winners is the constraint (criterion point 4, ≤ 5% of winners become losers);
the drawdown is the objective. 24 of the 45 cells respect it, in both periods.

**The six candidates across the three BTC periods** (Δ in points of net, Δ drawdown relative):

| cell | fires on winners | fires on large losers | Δ net disc / val / fwd | Δ DD disc / val / fwd |
|---|---|---|---|---|
| C2b D=8 | 3.7 / 3.4 / 12.5% | 100 / 100 / 100% | +18.3 / +17.8 / −1.4 | −21.5 / −42.7 / −44.4% |
| C2b D=10 | 2.2 / 2.1 / 8.3% | 100 / 98 / 100% | −6.7 / +11.9 / −3.7 | −11.4 / −38.1 / −30.8% |
| **C2b D=12** | **0.9 / 0.0 / 0.0%** | **96 / 98 / 100%** | **+7.8 / +7.3 / +3.6** | **−9.6 / −20.0 / −52.4%** |
| C3 margin 0 | 1.9 / 0.7 / 4.2% | 100 / 100 / 100% | +2.9 / +10.7 / −1.3 | −15.4 / −21.9 / −45.0% |
| C7 R=2 | 1.6 / 0.3 / 4.2% | 35 / 43 / 50% | −3.9 / +2.5 / −3.8 | +5.9 / −8.3 / −1.3% |
| C1 n=32 | 1.3 / 2.4 / 4.2% | 35 / 43 / 75% | +21.8 / −23.5 / −2.4 | −7.1 / +10.6 / −9.2% |
| C6 ER=0.5 σ=0.25 | 7.8 / 7.2 / 12.5% | 90 / 82 / 75% | +37.4 / +20.4 / +5.3 | −30.0 / −43.4 / −58.4% |

**Three cells are positive on both axes in all three periods**: C2b at D = 12 and the two C6 cells
at efficiency 0.5. **C2b D=12 is the only one of the three that spares the winners** — it touches
0–0.9% of them, against 5.8–7.5% for the C6 pair, which is over the 5% bar of criterion point 4.
The C6 effect is the larger one on both axes and it clears the null by 4–8× (§5.1), so it is the
cell to declare next round; it cannot be confirmed in this one, because the single ETHUSDT reading
was spent on the declared cell and reading it again for the runner-up is the leak the declaration
exists to stop. **C3 is the most discriminating rule in the whole table** — 100% of both loser
classes against under 2% of winners, and it has no real parameter: it fires when the upper band has
fallen below the entry plus the round trip, so the plan the trade was opened on can no longer win.

Two things the screening settled against the design's a-priori ranking:

- **C4, the time stop, is dead at every useful horizon.** At `bar_limite` ≥ 144 it fires on 0% of
  trades, because its sparing clause ("has touched KAMA") is satisfied by nearly every trade within
  144 bars. The clause, not the horizon, is what kills it;
- **C9, the break-even stop, is the worst rule in the table.** At y = 1 ATR₀ it fires on 69.8% of
  the winners and turns every one of them into a small loss after fees: Δ win rate −47.6 points.

## 5. The controls, and what they killed

### 5.1 The random-walk null

On a driftless walk no exit can raise the expected gross result — optional stopping — but almost any
stop lowers the drawdown and the tail. So part of any saving is **the shape of a stop**, and a
condition has to beat on the store what it does on the walk. 24 walks × 20,000 bars, log drift
−σ²/2 so the price is a martingale, twelve intrabar substeps.

| cell | Δ DD on the walk | Δ DD on the store (disc / val / fwd) | verdict |
|---|---|---|---|
| C2b D=8 | −9.9% | −21.5 / −42.7 / −44.4% | beats the walk |
| C2b D=12 | **−2.6%** | **−9.6 / −20.0 / −52.4%** | **4–20× the mechanical effect** |
| C2b D=16 | +1.0% | +1.0 / −7.2 / −46.2% | no better in sample |
| C6 ER=0.5 σ=0.25 | −7.5% | −30.0 / −43.4 / −58.4% | 4–8× the mechanical effect |
| C6 ER=0.5 σ=0.5 | −7.9% | −27.3 / −41.8 / −58.4% | 3–7× the mechanical effect |
| C3 margin 0 | −14.1% | −15.4 / −21.9 / −45.0% | discovery is the walk |
| C1 n=32 | −14.6% | −7.1 / +10.6 / −9.2% | **worse than the walk** |

This is where C3 and C1 die. C3's discriminating power is real — it does separate the classes — but
the drawdown it saves is what any stop of that frequency would save.

The same null also reproduced the design's own figures for the baseline, which is what says the fill
model is honest: **gross −0.060% a trade over 1,861 closed trades (t = −0.67), win rate 63.7%**,
against the −0.07% and 62.7% recorded in §0 of the design.

### 5.2 ETHUSDT, read once

The choice was written to `reports/atr_exits_scelta.json` **before** the asset was read, and
`--conferma` refuses to run without that file: a confirmation taken after seeing the answer confirms
nothing. Declared: C2b, D = 12.

| period | baseline | with C2b D=12 | with G |
|---|---|---|---|
| discovery | 479 trades, −10.46%, DD 76.67% | −53.34% (**−42.9 pt**), DD **+7.7%** | +311.19%, DD **−58.9%** |
| validation | 421 trades, −23.67%, DD 57.26% | +33.39% (+57.1 pt), DD −21.1% | +1.67%, DD −27.9% |
| forward | 33 trades, −1.88%, DD 17.96% | −8.52% (−6.6 pt), DD −0.4% | +1.16%, DD −14.1% |

**C2b fails criterion point 6**: on ETH discovery the drawdown goes the wrong way. The rule is
therefore **flagged BTC-specific and not adopted**, which is exactly what that point was written
for. G confirms on the second asset in all three periods.

### 5.3 Multiplicity

Forty-five declared cells on discovery, daily returns over 1,097 observations: max Sharpe
**+0.616** against a chance threshold of **+0.372**, deflated Sharpe ratio **0.664** for the best
cell and 0.327 for the median, with only **8.9% of the cells above the threshold** and the baseline
at +0.144. The grid's best Sharpe is not significant once the trial count is paid for.

Two things worth separating here. The cell holding that maximum is **C2b at 2 ATR₀**, the one that
halves the drawdown by destroying 40.8% of the winners — so the grid's best Sharpe is not a
candidate at all. The cells the screening does promote sit lower: C6 at ER = 0.5 reaches +0.390,
which is the chance threshold to two decimals, and C2b at 12 ATR₀ is below both. Neither reading
supports adopting an exit.

G is not a grid cell. It has no free parameter that was searched: the 100-day mean and the absence
of hysteresis are `hourly_rotation`'s own defaults, carried over unchanged. At one trial its
discovery Sharpe is +0.635 against the baseline's +0.144, DSR 0.86. The evidence for G is not that
number, though — it is the 6-of-6 consistency of §6.

## 6. G, the bear-market gate — the one thing that passed

No new position while BTC's **last closed** daily bar is under its 100-day mean, read through
`mtf.align_to_lower`. An entry block, not an exit. The gate acts on entries only: a trade already
open runs to its target (option (i) of the design). Proposed by the user, who framed it as a risk
rule — trading long in a bear market is judged too risky in principle, and the bear-market winners
it blocks are an accepted cost.

| asset | period | net base → +G | DD base → +G | PF | WR | exposure | **percentile of the *when*** |
|---|---|---|---|---|---|---|---|
| BTC | discovery | −12.25 → **+57.00%** | 61.64 → **37.75%** | 0.98 → 1.15 | 68.2 → 69.8% | 52 → 27% | 24.8 → **69.3** |
| BTC | validation | +23.49 → **+33.14%** | 40.38 → **29.51%** | 1.05 → 1.12 | 68.0 → 69.6% | 49 → 28% | 72.8 → **78.8** |
| BTC | forward | −4.71 → **+4.85%** | 16.04 → **6.46%** | 0.83 → 1.29 | 64.9 → 65.7% | 51 → 49% | 53.3 → **68.0** |
| ETH | discovery | −10.46 → **+311.19%** | 76.67 → **31.49%** | 0.99 → 1.42 | 66.0 → 67.6% | 51 → 26% | 14.8 → **91.8** |
| ETH | validation | −23.67 → **+1.67%** | 57.26 → **41.26%** | 0.96 → 1.00 | 68.9 → 69.6% | 51 → 29% | 43.3 → **57.8** |
| ETH | forward | −1.88 → **+1.16%** | 17.96 → **15.44%** | 0.93 → 1.05 | 60.6 → 62.5% | 48 → 47% | 51.5 → **58.8** |

Six cells, six times: net up, drawdown down, profit factor up, win rate up.

**The control that matters for G is the last column**, because the gate cuts the time spent long from
about 50% to about 27% and being out of the market lowers a drawdown by itself. The
matched-exposure percentile holds exposure, trade count and durations fixed and randomises only the
*when*: it **rises in all six cells**, twice from below the 25th percentile to above the 69th. That
makes G the first entry-side rule in this project to clear that control on two assets and three
periods, the forward window included.

**What G does not do.** It does not make the strategy beat holding: the share of quarterly windows
won *falls* (BTC discovery 53.8 → 46.2%, validation 50.0 → 41.7%) and the median excess stays
negative. A rule that is out of the market three-quarters of the time loses most bull quarters by
construction. G makes the strategy lose less, with a drawdown cut by a quarter to three-fifths —
which is what a risk rule is, and how the user asked for it to be judged.

**Four honest caveats.**

1. **The regime count, not the cell count.** Six cells, but discovery is dominated by 2022 and the
   two assets move together: there are perhaps two or three distinct bear episodes in all of it. ETH
   discovery's +311% is one bull run whose crash was sat out. The design warned about this and the
   warning stands.
2. **The forward window is 33–37 trades**, and there the gate was mostly *on* (exposure 51 → 49%),
   so its improvement rests on about two blocked trades. Sign and order of magnitude, not proof.
3. **The 100-day mean crosses late**, after a good part of a crash. It avoids the long grinding
   declines, not the first leg of one — visible in the shares it blocks: 50% of the large losers,
   not 90%.
4. **The strategy under it is still breakeven.** G takes a profit factor of 0.98 to 1.15. That is a
   risk rule working on a strategy that has no edge, not an edge.

## 7. The reference criterion of §6, point by point

Agreed with the user as a **reference, not a binding rule**: the decision is the user's, taken on
the real data, and the report prints every point so the decision is visible against what was
declared beforehand. For C2b at D = 12 on BTC validation, which is what the criterion was written
for:

| point | discovery | validation |
|---|---|---|
| 1. bar-level max drawdown falls by ≥ 20% | 9.6% — **no** | 20.0% — yes, exactly at the edge |
| 2. ≥ 60% of the quarters have a lower drawdown | 62% (8/13) — yes | 75% (9/12) — yes |
| 3. net return falls by no more than 10% | +7.79 pt — yes | +7.29 pt — yes |
| 4. ≤ 5% of the baseline winners become losers | 0.9% — yes | 0.0% — yes |
| 5. the cell sits on a plateau **in discovery** | **no** — D = 16's Δ drawdown turns positive | (same answer: the point is defined on discovery) |
| 6. same sign of Δ drawdown on ETHUSDT | — | **no** — +7.7% on ETH discovery |

Points 5 and 6 are the ones that decide, and both fail; point 1 fails in discovery and only just
passes in validation. The cell that looked best on BTC sits at the edge of its plateau and does not
transfer. **C2b is not adopted.**

Point 5 has to be read on **discovery** whatever period is being reported, and that is not a
pedantic distinction here: C2b at 12 ATR₀ *does* sit on a plateau in validation and does not in
discovery. The first version of the report read the plateau of whichever period it was printing,
which asks the easier question.

## 8. What is open

1. **G needs more regimes, not more cells.** The honest way to add evidence is other assets and
   older history: the fifteen `klines.DEFAULT_SYMBOLS`, and 2017-2020, which for this strand is
   clean (nothing here was chosen on it). That is the first measurement to run.
2. **G is not wired into the page.** It lives in `trade_book.traccia`, which is the bench. Putting
   it in `strategies.atr_buy_sell_simulation` as `regime: pd.Series | None = None` is step 4 of the
   original plan, and it is now justified — but it should wait for item 1, because wiring a rule in
   is what makes it hard to remove.
3. **G on the other strategies.** It is an entry block, not an ATR Bands rule. Whether it does the
   same for the confluence strategy, the rotation or «Open/Close EMA» is a question the same code
   answers. **Set aside by the user on 2026-12-04**; the parameter study of «ATR Bands» comes first
   (`HANDOFF.md`, open work item 10).
4. **C6 at efficiency 0.5 is the cell to declare next round.** It is the largest effect in the
   grid on both axes, in all three periods, and it clears the null by 4–8×; what stops it is
   criterion point 4 (5.8–7.5% of the winners become losers against the 5% bar) and the fact that
   ETHUSDT is spent for this round. A sweep of its efficiency and σ around 0.5 is not the right next
   step — a declaration followed by a confirmation on untouched history is.
5. **The re-arm stays unbuilt**, correctly: it protects an exit, and no exit passed.
6. **C3 deserves one more look, as a diagnostic rather than an exit.** It fires on 100% of losers
   and under 2% of winners: as a *label* for "this trade's plan is dead" it is nearly perfect, even
   though acting on it only buys what any stop buys. A trade marked by C3 and still open is the
   natural candidate for the page's trade autopsy.
7. **`tuned_defaults.py` for «ATR Bands» is still stale** (§9 item 5 of the design, unchanged): it
   was measured with the old fill, and `"precedente"` is still missing from the sweep's grid.
8. **The page work** of the original §7 step 6 — the exit reason on hover, the trade autopsy table,
   the MAE-vs-result scatter — was gated on a condition passing, and none did. The autopsy table is
   worth building anyway, now that the book computes it.

## 9. Defects found by measuring

Five, all found by reading output rather than code. They are listed because each one would have
produced a confident wrong answer.

1. **C5 fired on 99.4% of the trades.** It used `inf` / `−inf` as the empty state for "lowest low so
   far" and "highest high since it", which makes both of its clauses vacuously true on the first bar
   of every leg. With the rule written correctly it fires on 52%.
2. **The gate's free reading said nothing was blocked**, printed directly above a re-simulation that
   dropped 223 of 471 trades. It read `regime0` off the *baseline* book, which is built with no
   regime, so the flag is `True` for every trade by construction.
3. **"Loss saved" and "profit given up" were both written as `baseline − counterfactual`**, so one
   of the two had to be read backwards: a rule that made its losers *worse* printed a positive
   saving.
4. **The shortlist ranked by Δ drawdown alone**, which promotes exactly the rules that cut
   everything.
5. **C2b's grid stopped at 8 ATR₀**, just short of the region the design's own prescription points
   at (§3).

And one in the design that could not be measured as written: **§8 item 4, touch versus
trade-through.** Over 2021-2026 on BTC 15m, `Low <= band` and `Low < band` select the identical
33,661 bars and the exact ties are zero — the band is a float computed from KAMA and ATR, never a
round tick, so the strict inequality asks for nothing. The queue-position concern behind it is a
**margin**: the price must go *past* the level. `trade_book.segnali` takes `penetrazione_bp`, with
zero the current behaviour.

## 10. Decisions of record

**The user's, 2026-12-03**, all honoured:

- **large loser = the worst 10% of trades**, computed per period on the baseline trades, threshold
  printed with every table;
- **no partial exits**: C10 excluded, and it stays excluded;
- **first study on BTCUSDT at 15m**, «Previous bar's band»;
- **the position is always opened on the signal**: only the exit changes — with the single exception
  of G, which the user proposed as an entry block and which is therefore measured as a variant of
  its own;
- **re-arm**: options only, and only after an exit passes. PSAR and buying back cheaper excluded;
- **baseline frozen**: KAMA 96, ATR 32, ×3, constants 2/30, chosen by calendar duration and not
  fitted, which is what keeps the baseline's own validation clean;
- **G is a risk rule**, judged on drawdown and on time spent long in bear phases; its blocked
  winners and the net it gives up are reported as its price, not as a pass/fail condition;
- **the adoption criterion is a reference**, not a binding rule;
- **order of work**: conditions that avoid the bad trades first, the re-arm only after one passes.

**Taken while measuring, 2026-12-04**, and open to being overruled:

- **C9b is a limit order, not a stop.** It lowers the target from the upper band to KAMA, so it
  sells *above* the price on a bounce and pays the maker fee. The design filed it with the stops at
  the taker fee, which on a rule firing hundreds of times is the difference between a saving and a
  cost. `uscita` therefore has three kinds — market at the next open, stop below, limit above — each
  with its own fee;
- **a defensive exit may not pre-empt the target inside the baseline's own exit bar.** Both levels
  are reachable in there and their order is unknown, so letting the stop win would record a coin
  flip as a saving. A market or stop exit fires up to the bar before; a lowered target may fire on
  it, because KAMA is strictly below the upper band and a limit there fills first on the way up;
- **C2b's grid was extended to 24 ATR₀** by percentile of the winners' MAE, which is the design's
  own procedure for choosing that level, and not by which cell returned most;
- **the shortlist respects criterion point 4** rather than ranking by drawdown alone.

## 11. How to re-run it

```bash
python -m scripts.atr_exit_lab --selfcheck                              # no store, fake candles
python -m scripts.atr_exit_lab --stage baseline --periodo tutti --save  # the three executions
python -m scripts.atr_exit_lab --stage screen --periodo scoperta --gate --save
python -m scripts.atr_exit_lab --stage screen --periodo convalida --gate --save
python -m scripts.atr_exit_lab --stage gate --save                      # G on both assets
python -m scripts.atr_exit_lab --scelta "C2b=profondita=12.0"           # declare, then
python -m scripts.atr_exit_lab --conferma                               # read ETHUSDT once
```

The whole set runs in under thirty seconds on the store. `reports/atr_*.csv` holds the tables and
`reports/atr_exits_scelta.json` the declaration — it is tracked, so what was declared stays on the
record, and a second `--scelta` does not overwrite it.
