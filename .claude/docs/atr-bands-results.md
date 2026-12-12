# «ATR Bands»: all the results, in one place

Date: **2026-12-04**. This is the results report of the measurement run on 2026-12-04: every number
produced, in the order it was produced, with the control that each one has to pass printed next to
it. The method, the reasoning and the decisions of record are in
[`atr-bands-exits.md`](atr-bands-exits.md) — this document is the tables, including the ones that
until now lived only in `reports/*.csv`.

**The one-line answer.** No defensive **exit** survives its controls. What survives is the **entry
block the user proposed**: no new long while BTC is under its daily 100-day mean. And the baseline
it protects is, at the maker fee, a breakeven strategy — so the gate is the result here, not an
improvement to a working strategy.

## 1. What was measured, and under what

| | |
|---|---|
| strategy | «ATR Bands»: buy at `KAMA − k·ATR`, sell at `KAMA + k·ATR`, no stop |
| baseline, frozen by the user | KAMA 96, ATR 32, multiplier 3.0, KAMA constants 2/30 — chosen by calendar duration (24 h / 8 h at 15m), **not fitted** |
| asset, interval | BTCUSDT 15m for everything; ETHUSDT 15m read **once**, as the confirmation |
| execution | «Previous bar's band» (`precedente`) for the screening; all three compared in §2 |
| commission | 0.02% maker per side (`pnl.FEE_PERCENT`); 0.05% taker where an order crosses |
| discovery | 2021-01-01 → 2024-01-01 |
| validation | 2024-01-01 → 2026-08-19 |
| forward | 2026-08-19 → end of store (**2026-12-03**) — never read before this run |
| large loser | the worst **10%** of net, the user's definition, threshold recomputed per period (−4.33% discovery, −2.74% validation) |
| built | `trading/trade_book.py`, `trading/exit_conditions.py`, `scripts/atr_exit_lab.py`, 97 tests |

The store was updated on 2026-12-04 and now ends 2026-12-03, which is what made the forward window
exist. Nothing in this report was tuned on it.

## 2. The baseline, re-measured — the first honest numbers since the fill was fixed

Every «ATR Bands» number written before 2026-12-03 used a band computed with the bar's own close, a
price no order could get. This is the re-measurement, by quarterly windows with the extension rule
of `backtest-strategie.md` §8 defect 6 (a window holding an open trade extends until it closes).

| period | execution | trades | net | buy & hold | max DD | B&H DD | WR | PF | exposure | windows | windows won | median excess | percentile of the *when* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| discovery | close | 447 | −22.47% | +56.44% | 64.36% | 77.23% | 66.7% | 0.96 | 52.3% | 13 | 46.2% | −6.38 pt | 28.5 |
| discovery | live band | 453 | +0.94% | +56.44% | 60.58% | 77.23% | 67.5% | 1.00 | 52.2% | 13 | 46.2% | −2.85 pt | 30.8 |
| discovery | previous bar | 471 | −12.25% | +56.44% | 61.64% | 77.23% | 68.2% | 0.98 | 52.3% | 13 | 53.8% | +0.54 pt | **24.8** |
| validation | close | 415 | +27.04% | +51.69% | 36.97% | 53.84% | 68.9% | 1.05 | 49.0% | 12 | 50.0% | −0.32 pt | 69.5 |
| validation | live band | 421 | +26.61% | +51.69% | 38.70% | 53.84% | 67.9% | 1.05 | 49.0% | 12 | 50.0% | −1.96 pt | 73.0 |
| validation | previous bar | 431 | +23.49% | +51.69% | 40.38% | 53.84% | 68.0% | 1.05 | 49.2% | 12 | 50.0% | −0.58 pt | 72.8 |
| forward | close | 34 | −5.11% | −15.03% | 14.91% | 41.19% | 64.7% | 0.80 | 51.0% | 2 | 50.0% | −0.56 pt | 53.0 |
| forward | live band | 36 | −4.53% | −15.03% | 15.41% | 41.19% | 63.9% | 0.83 | 51.2% | 2 | 50.0% | −0.30 pt | 55.8 |
| forward | previous bar | 37 | −4.71% | −15.03% | 16.04% | 41.19% | 64.9% | 0.83 | 51.3% | 2 | 50.0% | −0.33 pt | 53.3 |

Four readings:

- **the three executions are indistinguishable, and their order flips between periods.** Discovery
  ranks live band > previous bar > close; validation ranks close > live band > previous bar. The
  spread between executions is smaller than the spread between periods: they are the same strategy;
- **the win rate is 64–69%, never the ~80% the page suggested** (that came from KAMA 100 / ATR 6
  over selected stretches). The driftless-walk null for this exact configuration gives **63.7%**, so
  68% is about two standard errors away. Real, small;
- **the profit factor is 0.96–1.05** over nine years, with about half the time in the market;
- **the *when* is not skill.** Against the same positions shifted in block — exposure, trade count
  and durations preserved — discovery sits at the **24.8th** percentile, worse than chance.

The one period where the strategy beats holding is the forward window, −4.7% against −15.0%, which
is a bear market. That is the same observation the gate makes, from the other side.

## 3. How the strategy loses

There is no stop, so every trade eventually exits at the upper band, and a loser is a trade whose
band came down below the entry before the price reached it.

**MAE in ATR₀ units** (ATR frozen at entry), BTC 15m:

| period | class | n | median | p5 | p1 | min | bars median | bars p90 |
|---|---|---|---|---|---|---|---|---|
| discovery | winners | 321 | −2.27 | −8.71 | −15.36 | −23.11 | 66 | 144 |
| | small losers | 102 | −11.31 | −23.60 | −35.40 | −39.95 | 158 | 273 |
| | large losers | 48 | −27.24 | −70.23 | −116.07 | −126.93 | 270 | 393 |
| validation | winners | 293 | −2.31 | −8.34 | −12.69 | −17.53 | 51 | 126 |
| | small losers | 94 | −11.73 | −22.88 | −34.78 | −60.53 | 146 | 269 |
| | large losers | 44 | −28.19 | −84.71 | −112.29 | −122.25 | 252 | 340 |
| forward | winners | 24 | −2.94 | −10.45 | −13.35 | −14.20 | 68 | 138 |
| | small losers | 9 | −11.37 | −14.01 | −14.38 | −14.47 | 151 | 183 |
| | large losers | 4 | −28.48 | −39.07 | −39.80 | −39.98 | 191 | 270 |

The large-loser threshold is −4.33% in discovery, −2.74% in validation and −2.07% forward. The three
periods agree on the shape to within a bar or two: a winner's median MAE is about 2.3 ATR₀ and it is
held for two or three days, a large loser goes twelve times deeper and is held for three months.

The classes separate. They also separate on a driftless walk, which is why §6 exists. And this
distribution is what chooses a depth stop's level: the winners' p5 is −8.7 and the p1 is −15.4, so
the pre-registered grid of 2–8 ATR₀ **stopped just before the only levels that can spare the
winners**. It was extended to 24 by percentile of the winners' MAE — the design's own procedure —
giving 45 cells instead of 40.

## 4. The screening: all 45 cells

`--stage screen`. The counterfactual is "every trade exits at its first fire", which is exact under
re-arm R1, so no re-simulation is needed. `d` = discovery, `v` = validation, `f` = forward. Shares
carry Wilson intervals in the CSVs; at n = 45 — the size of the worst decile — that interval is
about ±15 points, which is why they are printed there.

| cell | fires % d/v | winners % d/v | large losers % d/v | winners→losers % d/v | Δ net pt d/v/f | Δ DD rel % d/v/f |
|---|---|---|---|---|---|---|
| C1 n=16 | 35.0 / 41.8 | 12.1 / 17.4 | 89.6 / 100.0 | 12.1 / 17.1 | +11.6 / -19.6 / -2.2 | -23.8 / -27.4 / -49.1 |
| C1 n=32 | 10.6 / 14.4 | 1.2 / 2.4 | 35.4 / 43.2 | 1.2 / 2.4 | +21.8 / -23.5 / -2.4 | -7.1 / +10.6 / -9.2 |
| C1 n=64 | 0.4 / 0.5 | 0.0 / 0.0 | 0.0 / 2.3 | 0.0 / 0.0 | -3.7 / +2.2 / -0.0 | +2.0 / +2.0 / -2.5 |
| C1 n=96 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | +0.0 / +0.0 / +0.0 | +0.0 / +0.0 / +0.0 |
| C1b nm=(8, 16) | 57.1 / 59.6 | 37.1 / 40.6 | 100.0 / 100.0 | 36.4 / 39.9 | +16.7 / -7.0 / -6.0 | -27.2 / -56.1 / -17.4 |
| C1b nm=(16, 32) | 46.1 / 49.2 | 22.4 / 25.9 | 100.0 / 100.0 | 22.4 / 25.6 | -5.5 / -34.3 / -7.4 | -21.5 / -21.7 / -17.2 |
| C1b nm=(24, 48) | 34.6 / 41.1 | 10.6 / 15.0 | 95.8 / 97.7 | 10.6 / 14.7 | +24.2 / +2.0 / -2.2 | -15.2 / -33.6 / -39.8 |
| C1b nm=(48, 96) | 11.0 / 19.5 | 0.6 / 2.7 | 50.0 / 75.0 | 0.6 / 2.7 | -8.8 / -7.4 / -4.2 | +5.3 / -5.7 / -0.6 |
| C2a moltiplicatore=2.0 | 31.6 / 37.1 | 10.3 / 13.7 | 91.7 / 97.7 | 10.3 / 13.7 | -10.1 / -1.3 / -4.9 | -11.5 / -39.6 / -32.3 |
| C2a moltiplicatore=3.0 | 3.4 / 4.9 | 0.6 / 0.0 | 12.5 / 27.3 | 0.6 / 0.0 | -14.5 / -4.4 / +6.8 | +5.5 / -4.1 / -53.6 |
| C2a moltiplicatore=5.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | +0.0 / +0.0 / +0.0 | +0.0 / +0.0 / +0.0 |
| C2b profondita=2.0 | 59.7 / 63.1 | 40.8 / 45.7 | 100.0 / 100.0 | 40.8 / 45.7 | +55.7 / -23.0 / -2.9 | -56.7 / -35.1 / -38.8 |
| C2b profondita=3.0 | 53.9 / 54.1 | 33.0 / 32.4 | 100.0 / 100.0 | 33.0 / 32.4 | +10.7 / -7.5 / -1.6 | -42.5 / -45.3 / -38.1 |
| C2b profondita=4.0 | 47.8 / 48.0 | 24.3 / 23.9 | 100.0 / 100.0 | 24.3 / 23.9 | +6.6 / -16.3 / -0.2 | -41.8 / -29.1 / -51.2 |
| C2b profondita=6.0 | 35.7 / 36.9 | 10.0 / 9.2 | 100.0 / 100.0 | 10.0 / 9.2 | -4.7 / +1.0 / -1.0 | -15.9 / -33.9 / -46.8 |
| C2b profondita=8.0 | 27.6 / 28.8 | 3.7 / 3.4 | 100.0 / 100.0 | 3.7 / 3.4 | +18.3 / +17.8 / -1.4 | -21.5 / -42.7 / -44.4 |
| C2b profondita=10.0 | 23.1 / 23.4 | 2.2 / 2.0 | 100.0 / 97.7 | 2.2 / 2.0 | -6.7 / +11.9 / -3.7 | -11.4 / -38.1 / -30.8 |
| **C2b profondita=12.0** | 17.4 / 18.8 | 0.9 / 0.0 | 95.8 / 97.7 | 0.9 / 0.0 | +7.8 / +7.3 / +3.6 | -9.6 / -20.0 / -52.4 |
| C2b profondita=16.0 | 12.3 / 12.8 | 0.3 / 0.0 | 85.4 / 84.1 | 0.3 / 0.0 | -8.4 / -1.0 / +4.1 | +1.0 / -7.2 / -46.2 |
| C2b profondita=20.0 | 8.3 / 8.8 | 0.0 / 0.0 | 68.8 / 68.2 | 0.0 / 0.0 | -13.1 / +0.1 / -1.1 | -0.3 / +5.4 / -16.7 |
| C2b profondita=24.0 | 6.4 / 6.3 | 0.0 / 0.0 | 52.1 / 54.5 | 0.0 / 0.0 | -22.3 / -1.8 / -0.9 | +6.4 / +0.2 / -17.7 |
| C3 margine_bp=0.0 | 33.1 / 32.5 | 1.9 / 0.7 | 100.0 / 100.0 | 1.9 / 0.7 | +3.0 / +10.7 / -1.3 | -15.4 / -21.9 / -45.0 |
| C3 margine_bp=25.0 | 37.4 / 36.4 | 8.1 / 6.5 | 100.0 / 100.0 | 8.1 / 6.5 | +14.2 / +9.3 / -4.5 | -15.4 / -33.5 / -25.9 |
| C4 bar_limite=48, guadagno_atr=0.5 | 5.9 / 8.6 | 2.2 / 1.4 | 12.5 / 25.0 | 2.2 / 1.4 | -12.7 / -11.2 / -3.1 | +6.1 / -2.1 / +14.5 |
| C4 bar_limite=48, guadagno_atr=1.0 | 10.8 / 12.8 | 4.0 / 3.8 | 22.9 / 34.1 | 3.7 / 3.8 | -13.5 / -16.3 / -4.3 | +2.5 / -1.0 / +14.5 |
| C4 bar_limite=96, guadagno_atr=0.5 | 0.8 / 1.2 | 0.3 / 0.0 | 4.2 / 2.3 | 0.3 / 0.0 | -4.4 / -3.9 / -0.4 | +1.6 / -0.0 / +0.0 |
| C4 bar_limite=96, guadagno_atr=1.0 | 1.3 / 1.6 | 0.3 / 0.0 | 6.2 / 4.5 | 0.3 / 0.0 | -6.0 / -3.5 / -0.4 | +2.8 / -1.9 / +0.0 |
| C4 bar_limite=144, guadagno_atr=0.5 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | +0.0 / +0.0 / +0.0 | +0.0 / +0.0 / +0.0 |
| C4 bar_limite=144, guadagno_atr=1.0 | 0.0 / 0.5 | 0.0 / 0.0 | 0.0 / 2.3 | 0.0 / 0.0 | +0.0 / -0.9 / +0.0 | +0.0 / -0.4 / +0.0 |
| C4 bar_limite=192, guadagno_atr=0.5 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | +0.0 / +0.0 / +0.0 | +0.0 / +0.0 / +0.0 |
| C4 bar_limite=192, guadagno_atr=1.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | +0.0 / +0.0 / +0.0 | +0.0 / +0.0 / +0.0 |
| C5 — | 52.2 / 52.9 | 35.2 / 36.9 | 100.0 / 97.7 | 32.1 / 34.1 | -14.1 / -14.4 / -8.9 | -9.9 / -36.0 / +9.7 |
| C6 finestra=32, efficienza=0.3, passo=32, sigma=0.25 | 67.1 / 65.4 | 52.0 / 49.1 | 100.0 / 100.0 | 39.6 / 40.3 | +21.1 / -15.8 / -3.6 | -42.0 / -47.4 / -40.6 |
| C6 finestra=32, efficienza=0.3, passo=32, sigma=0.5 | 61.1 / 58.0 | 43.3 / 38.2 | 100.0 / 100.0 | 35.2 / 33.4 | +9.1 / -6.4 / -5.5 | -28.7 / -46.8 / -28.4 |
| C6 finestra=32, efficienza=0.5, passo=32, sigma=0.25 | 26.1 / 20.9 | 7.8 / 7.2 | 89.6 / 81.8 | 7.5 / 5.8 | +37.4 / +20.4 / +5.3 | -30.0 / -43.4 / -58.4 |
| C6 finestra=32, efficienza=0.5, passo=32, sigma=0.5 | 24.6 / 19.7 | 6.9 / 6.5 | 89.6 / 81.8 | 6.5 / 5.8 | +29.6 / +11.4 / +3.7 | -27.3 / -41.8 / -58.4 |
| C7 rapporto=1.5 | 18.5 / 20.9 | 5.3 / 8.5 | 66.7 / 75.0 | 5.3 / 8.5 | +37.7 / -11.8 / -2.6 | -19.8 / -24.3 / -27.1 |
| C7 rapporto=2.0 | 7.4 / 6.7 | 1.6 / 0.3 | 35.4 / 43.2 | 1.6 / 0.3 | -3.8 / +2.5 / -3.7 | +5.9 / -8.3 / -1.3 |
| C7 rapporto=3.0 | 1.9 / 2.8 | 0.3 / 0.0 | 14.6 / 22.7 | 0.3 / 0.0 | -28.6 / -10.7 / -1.4 | +17.4 / +14.6 / +0.0 |
| C9 guadagno_atr=1.0 | 70.9 / 68.0 | 69.8 / 69.6 | 72.9 / 61.4 | 69.8 / 69.6 | -12.4 / -48.6 / +0.5 | -15.1 / +11.2 / -50.8 |
| C9 guadagno_atr=2.0 | 46.7 / 46.2 | 46.1 / 46.8 | 45.8 / 40.9 | 46.1 / 46.8 | -7.8 / -35.3 / +0.1 | +0.5 / -6.8 / -41.8 |
| C9 guadagno_atr=3.0 | 29.7 / 25.8 | 27.4 / 25.6 | 29.2 / 22.7 | 27.4 / 25.6 | +9.9 / -5.3 / +3.6 | -10.5 / -14.8 / -47.8 |
| C9b bar_limite=48 | 69.6 / 65.2 | 55.8 / 48.8 | 100.0 / 100.0 | 16.8 / 15.7 | +36.0 / -16.5 / -7.7 | -22.8 / -10.3 / +6.6 |
| C9b bar_limite=96 | 47.8 / 43.4 | 27.1 / 21.2 | 100.0 / 95.5 | 11.5 / 8.2 | +22.0 / -31.2 / -8.8 | -13.4 / +3.0 / +15.9 |
| C9b bar_limite=192 | 18.3 / 15.1 | 3.4 / 1.4 | 83.3 / 70.5 | 2.5 / 1.0 | -28.2 / -14.2 / -1.2 | +16.3 / -5.7 / +6.6 |

**What the cells are**, so the table can be read on its own:

| condition | the sentence it tests | order kind |
|---|---|---|
| C1 | N consecutive closes under the lower band | market, next open |
| C1b | N of the last m closes under the lower band | market, next open |
| C2a | close under `KAMA − M·k·ATR` (a band that keeps moving) | market, next open |
| C2b | close under `entry − D·ATR₀` (depth stop, ATR frozen at entry) | stop |
| C3 | the upper band has fallen below the entry plus the round trip | market, next open |
| C4 | after T bars, neither KAMA touched nor x·ATR₀ gained | market, next open |
| C5 | the bounce died under KAMA and a close went under the prior low | market, next open |
| C6 | efficient downtrend: efficiency ratio high and KAMA falling | market, next open |
| C7 | `ATR/ATR₀` above R while under water | market, next open |
| C9 | break-even stop, armed once MFE reached y·ATR₀ | stop |
| C9b | after T bars under water the target drops from the upper band to KAMA | limit, above |

C10 (partial exits) was excluded by the user and stays excluded. C8 is the re-arm, which was not
built: it protects an exit, and no exit passed.

### 4.1 The shortlist

Taken **among the cells that spare the winners** (criterion point 4: ≤ 5% of baseline winners become
losers), not by drawdown alone. Ranking by Δ drawdown puts C2b at 2 ATR₀ on top — it halves the
drawdown and turns 40.8% of the winners into losers. **24 of the 45 cells respect the
constraint**, in both periods.

| cell | winners | large losers | Δ net d/v/f | Δ DD rel d/v/f | read |
|---|---|---|---|---|---|
| C2b D=8 | 3.7 / 3.4% | 100 / 100% | +18.3 / +17.8 / −1.4 | −21.5 / −42.7 / −44.4% | strong, but 3.5% of winners lost |
| C2b D=10 | 2.2 / 2.0% | 100 / 98% | −6.7 / +11.9 / −3.7 | −11.4 / −38.1 / −30.8% | Δ net negative in discovery |
| **C2b D=12** | **0.9 / 0.0%** | **96 / 98%** | **+7.8 / +7.3 / +3.6** | **−9.6 / −20.0 / −52.4%** | **the only point-4 cell positive on both axes in all three periods** |
| C3 margin 0 | 1.9 / 0.7% | 100 / 100% | +3.0 / +10.7 / −1.3 | −15.4 / −21.9 / −45.0% | the most discriminating rule in the table |
| **C6 ER=0.5 σ=0.25** | 7.8 / 7.2% | 90 / 82% | **+37.4 / +20.4 / +5.3** | **−30.0 / −43.4 / −58.4%** | **larger than C2b D=12 on both axes in all three periods** — and it fails point 4 |
| C6 ER=0.5 σ=0.5 | 6.9 / 6.5% | 90 / 82% | +29.6 / +11.4 / +3.7 | −27.3 / −41.8 / −58.4% | the same rule, less selective; same verdict |
| C7 R=2 | 1.6 / 0.3% | 35 / 43% | −3.8 / +2.5 / −3.7 | +5.9 / −8.3 / −1.3% | drawdown goes the wrong way in discovery |
| C1 n=32 | 1.2 / 2.4% | 35 / 43% | +21.8 / −23.5 / −2.4 | −7.1 / +10.6 / −9.2% | signs flip between periods |

**Exactly three cells are positive on both axes in all three periods**: C2b at 12 ATR₀ and the two
C6 cells at efficiency 0.5. The C6 pair is the *larger* effect on both axes — up to +37.4 points of
net and −58.4% of drawdown — and it clears the random-walk null by 4–8× (§6.1). It is not adopted
for one reason, declared in advance: it turns **7.5% / 5.8%** of the baseline winners into losers,
against the 5% bar of criterion point 4. And it cannot be confirmed in this round, because the
single ETHUSDT reading was spent on the declared cell (§6.3): reading the second asset again for the
runner-up is the multiple-testing leak the declaration exists to stop. C6 is therefore the cell to
declare **next** round, on history or assets not yet read.

Two readings the screening settled against the design's a-priori ranking:

- **C4, the time stop, is dead at every useful horizon.** At `bar_limite` ≥ 144 it fires on 0% of
  trades, because its sparing clause ("has touched KAMA") is satisfied by nearly every trade within
  144 bars. The clause, not the horizon, is what kills it;
- **C9, the break-even stop, is the worst rule in the table.** At y = 1 ATR₀ it fires on 69.8% of
  the winners and turns every one of them into a small loss after fees: Δ win rate −47.6 points.

## 5. C11, the continuation map

Not an exit: the table behind the user's "10% of winners against 80% of losers", read in money
instead of counts. For every state `(bars since entry k, unrealised in ATR₀ d)`, the mean of
`final result − current result` over the trades that passed through it, in points of the entry
price. **The exit region is where that number is negative.** Cells under 200 bars are blank.

Discovery (mean, points):

| k \ d | ≤ −11.2 | −11.2…−4.7 | −4.7…−2.0 | −2.0…−0.1 | −0.1…+1.5 | > +1.5 |
|---|---|---|---|---|---|---|
| 1–21 | — | −0.32 | +0.01 | +0.12 | +0.09 | −0.15 |
| 21–44 | **−1.31** | −0.19 | −0.14 | +0.20 | +0.05 | +0.19 |
| 44–71 | **−0.62** | +0.10 | +0.11 | +0.23 | +0.06 | +0.30 |
| 71–108 | +0.05 | +0.19 | +0.28 | −0.15 | −0.08 | +0.26 |
| 108–170 | +0.14 | +0.15 | +0.22 | +0.15 | −0.37 | +0.05 |
| 170–466 | +0.41 | **+0.82** | +0.21 | +0.09 | — | — |

Validation (mean, points):

| k \ d | ≤ −11.2 | −11.2…−5.5 | −5.5…−2.4 | −2.4…−0.4 | −0.4…+1.3 | > +1.3 |
|---|---|---|---|---|---|---|
| 1–19 | — | +0.05 | +0.25 | +0.17 | +0.07 | +0.09 |
| 19–40 | −0.11 | +0.09 | −0.31 | +0.22 | +0.23 | +0.14 |
| 40–68 | −0.41 | +0.21 | +0.07 | −0.15 | +0.30 | +0.10 |
| 68–102 | −0.21 | +0.22 | −0.20 | +0.04 | +0.44 | +0.11 |
| 102–165 | −0.02 | −0.12 | −0.08 | −0.50 | +0.06 | +0.33 |
| 165–588 | +0.18 | +0.24 | −0.33 | −0.36 | — | — |

**There is no exit region the map agrees on.** The only cells negative in both periods are the
*young and already deep* ones (k between about 20 and 70, d under −11 ATR₀): −1.31 / −0.62 in
discovery, −0.11 / −0.41 in validation. The *old and deep* corner is **positive in both** (+0.41 /
+0.82 and +0.18 / +0.24) — holding from there has paid. Everything else is inside ±0.5 points, which
on a few hundred trades is noise. The map therefore supports a depth stop that fires **early or not
at all**, and contradicts any rule that cuts a trade for having been under water a long time. C9b,
which is exactly that rule, is in the bottom half of §4 on every axis.

## 6. The controls, and what they killed

### 6.1 The random-walk null

On a driftless walk no exit can raise the expected gross result — optional stopping — but almost any
stop lowers the drawdown and the tail. So part of any saving is **the shape of a stop**, and a
condition has to beat on the store what it does on the walk. 24 walks × 20,000 bars, log drift
−σ²/2 so the **price** is a martingale (zero *log* drift drifts the price up by σ²/2 a bar and
flatters any long rule), twelve intrabar substeps.

| cell | Δ DD on the walk | Δ DD on the store d/v/f | verdict |
|---|---|---|---|
| C2b D=8 | −9.9% | −21.5 / −42.7 / −44.4% | beats the walk |
| C2b D=12 | **−2.6%** | **−9.6 / −20.0 / −52.4%** | **4–20× the mechanical effect** |
| C2b D=16 | +1.0% | +1.0 / −7.2 / −46.2% | no better than nothing |
| C6 ER=0.5 σ=0.25 | −7.5% | −30.0 / −43.4 / −58.4% | 4–8× the mechanical effect |
| C6 ER=0.5 σ=0.5 | −7.9% | −27.3 / −41.8 / −58.4% | 3–7× the mechanical effect |
| C3 margin 0 | −14.1% | −15.4 / −21.9 / −45.0% | **discovery is the walk** |
| C1 n=32 | −14.6% | −7.1 / +10.6 / −9.2% | **worse than the walk** |

This is where C3 and C1 die. C3's discriminating power is real — it does separate the classes, 100%
of both loser classes against under 2% of winners — but the drawdown it saves is what any stop of
that frequency would save.

The same null reproduced the design's own figures for the baseline, which is what says the fill
model is honest: **gross −0.060% a trade over 1,861 closed trades (t = −0.67), win rate 63.7%**,
against the −0.07% and 62.7% recorded in the design.

### 6.2 Multiplicity

Forty-five declared cells on discovery, daily returns, 1,097 observations: max Sharpe **+0.616**
against a chance threshold of **+0.372**, **deflated Sharpe ratio 0.664** for the best cell and
0.327 for the median. Only **8.9% of the cells** clear the chance threshold at all, and the
baseline's own Sharpe is +0.144.

The cell holding that maximum is **C2b at 2 ATR₀** — the one that halves the drawdown by destroying
40.8% of the winners. The two cells the screening actually promotes sit lower: C6 at ER = 0.5
reaches **+0.390**, which is the chance threshold to two decimals, and C2b at 12 ATR₀ is below both.
So the grid's best Sharpe is not significant once the trial count is paid for, and the candidates
are not the grid's best Sharpe. Neither reading supports adopting an exit.

The gate is not a grid cell: the 100-day mean and the absence of hysteresis are `hourly_rotation`'s
own defaults, carried over unchanged, so it is one trial. Its discovery Sharpe is **+0.635** against
the baseline's +0.144, DSR **0.86**. The evidence for it is not that number, though — it is the
6-of-6 consistency of §7.

### 6.3 ETHUSDT, read once

The choice was written to `reports/atr_exits_scelta.json` **before** the asset was read, and
`--conferma` refuses to run without that file: a confirmation taken after seeing the answer confirms
nothing. Declared on 2026-12-04: `C2b = profondita = 12.0`.

| period | baseline | with C2b D=12 | with the gate |
|---|---|---|---|
| discovery | 479 trades, −10.46%, DD 76.67% | −53.34% (**−42.9 pt**), DD **+7.7%** | +311.19%, DD −58.9% |
| validation | 421 trades, −23.67%, DD 57.26% | +33.39% (+57.1 pt), DD −21.1% | +1.67%, DD −27.9% |
| forward | 33 trades, −1.88%, DD 17.96% | −8.52% (−6.6 pt), DD −0.4% | +1.16%, DD −14.1% |

**C2b fails criterion point 6**: on ETH discovery the drawdown goes the wrong way. The rule is
**flagged BTC-specific and not adopted**, which is exactly what that point was written for.

### 6.4 The criterion of the design's §6, point by point

Agreed with the user as a **reference, not a binding rule**. For C2b at D = 12:

| point | discovery | validation |
|---|---|---|
| 1. bar-level max drawdown falls by ≥ 20% | 9.6% — **no** | 20.0% — yes, exactly at the edge |
| 2. ≥ 60% of the quarters have a lower drawdown | 62% (8/13) — yes | 75% (9/12) — yes |
| 3. net return falls by no more than 10% | +7.79 pt — yes | +7.29 pt — yes |
| 4. ≤ 5% of the baseline winners become losers | 0.9% — yes | 0.0% — yes |
| 5. the cell sits on a plateau **in discovery** | **no** — D = 16's Δ drawdown turns positive | (same answer: the point is defined on discovery) |
| 6. same sign of Δ drawdown on ETHUSDT | — | **no** — +7.7% on ETH discovery |

Points 5 and 6 decide, and both fail; point 1 fails in discovery and only just passes in validation.
Point 5 has to be read on discovery whatever period is being reported, and that is not pedantic
here: C2b at 12 ATR₀ *does* sit on a plateau in validation and does not in discovery.

## 7. The bear-market gate — the one thing that passed

No new position while BTC's **last closed** daily bar is under its 100-day mean, read through
`mtf.align_to_lower`. An **entry block, not an exit**: a trade already open runs to its target.
Proposed by the user as a risk rule — trading long in a bear market is judged too risky in
principle, and the bear-market winners it blocks are an accepted cost.

| asset | period | trades | net base → +G | DD base → +G | PF | WR | exposure | windows won | **percentile of the *when*** |
|---|---|---|---|---|---|---|---|---|---|
| BTC | discovery | 471 → 248 | −12.25 → **+57.00%** | 61.64 → **37.75%** | 0.98 → 1.15 | 68.2 → 69.8% | 52 → 27% | 53.8 → 46.2% | 24.8 → **69.3** |
| BTC | validation | 431 → 247 | +23.49 → **+33.14%** | 40.38 → **29.51%** | 1.05 → 1.12 | 68.0 → 69.6% | 49 → 28% | 50.0 → 41.7% | 72.8 → **78.8** |
| BTC | forward | 37 → 35 | −4.71 → **+4.85%** | 16.04 → **6.46%** | 0.83 → 1.29 | 64.9 → 65.7% | 51 → 49% | 50.0 → 50.0% | 53.3 → **68.0** |
| ETH | discovery | 479 → 256 | −10.46 → **+311.19%** | 76.67 → **31.49%** | 0.99 → 1.42 | 66.0 → 67.6% | 51 → 26% | 30.8 → 46.2% | 14.8 → **91.8** |
| ETH | validation | 421 → 240 | −23.67 → **+1.67%** | 57.26 → **41.26%** | 0.96 → 1.00 | 68.9 → 69.6% | 51 → 29% | 50.0 → 41.7% | 43.3 → **57.8** |
| ETH | forward | 33 → 32 | −1.88 → **+1.16%** | 17.96 → **15.44%** | 0.93 → 1.05 | 60.6 → 62.5% | 48 → 47% | 50.0 → 50.0% | 51.5 → **58.8** |

Six cells, six times: **net up, drawdown down, profit factor up, win rate up.**

**The column that decides is the last one.** The gate cuts the time spent long from about 50% to
about 27%, and being out of the market lowers a drawdown by itself. The matched-exposure control
holds exposure, trade count and durations fixed and randomises only the *when*: the percentile
**rises in all six cells**, twice from below the 25th to above the 69th. That makes it the first
entry-side rule in this project to clear that control on two assets and three periods, the forward
window included.

**What it does not do.** It does not make the strategy beat holding: the share of quarterly windows
won *falls* on three of the six cells (BTC discovery 53.8 → 46.2%, both validations 50.0 → 41.7%),
is unchanged on the two forward windows and rises only on ETH discovery (30.8 → 46.2%); the median
excess stays negative everywhere but BTC forward. A rule out of the market three-quarters of the
time loses most bull quarters by construction. It makes the strategy lose less, with a drawdown
cut by a quarter to three-fifths — which is what a risk rule is, and how the user asked for it to be
judged.

**Four honest caveats.**

1. **The regime count, not the cell count.** Discovery is dominated by 2022 and the two assets move
   together: there are perhaps two or three distinct bear episodes in all of it. ETH discovery's
   +311% is one bull run whose crash was sat out.
2. **The forward window is 33–37 trades**, and there the gate was mostly *on* (exposure 51 → 49%),
   so the improvement rests on about two blocked trades. Sign and order of magnitude, not proof.
3. **The 100-day mean crosses late**, after a good part of a crash. It avoids the long grinding
   declines, not the first leg of one — visible in what it blocks: 50% of the large losers, not 90%.
4. **The strategy under it is still breakeven.** The gate takes a profit factor of 0.98 to 1.15.
   That is a risk rule working on a strategy with no edge, not an edge.

## 8. Defects found by measuring

Five in the lab, all found by reading output rather than code. Each one would have produced a
confident wrong answer.

1. **C5 fired on 99.4% of the trades.** It used `inf` / `−inf` as the empty state for "lowest low so
   far" and "highest high since it", which makes both clauses vacuously true on the first bar of
   every leg. Written correctly it fires on 52%.
2. **The gate's free reading said nothing was blocked**, printed directly above a re-simulation that
   dropped 223 of 471 trades. It read the regime flag off the *baseline* book, which is built with
   no regime, so the flag is `True` for every trade by construction.
3. **"Loss saved" and "profit given up" were both written as `baseline − counterfactual`**, so one
   had to be read backwards: a rule that made its losers *worse* printed a positive saving.
4. **The shortlist ranked by Δ drawdown alone**, which promotes exactly the rules that cut
   everything.
5. **C2b's grid stopped at 8 ATR₀**, short of the region the design's own prescription points at.

One in the design that could not be measured as written: **touch versus trade-through**. Over
2021-2026 on BTC 15m, `Low <= band` and `Low < band` select the identical **33,661** bars and the
exact ties are zero — the band is a float computed from KAMA and ATR, never a round tick, so the
strict inequality asks for nothing. The queue-position concern behind it is a **margin**: the price
must go *past* the level. `trade_book.segnali` takes `penetrazione_bp`, with zero the current
behaviour.

Two in the reporting itself. `criterio()` read the plateau of whichever period it was printing,
while the plateau is defined on discovery — the easier question, and a different answer. And the
first version of this report called C2b at 12 ATR₀ "the only cell positive on both axes in all three
periods", which is true only among the cells that spare the winners: the two C6 cells at efficiency
0.5 are positive on both axes too, by a wider margin, and the sentence hid the grid's largest effect
behind a qualifier it did not state. The claim is now the qualified one, and C6 is §9 item 4.

## 9. What is open, in priority order

1. **The gate needs more regimes, not more cells**: the fifteen `klines.DEFAULT_SYMBOLS`, and
   2017-2020, which for this strand is clean (nothing here was chosen on it).
2. **The gate on the other strategies.** It is an entry block, not an «ATR Bands» rule. Whether it
   does the same for the confluence strategy, the rotation or «Open/Close EMA» is a question the
   same code answers, and it is more interesting than any exit in §4.
3. **The gate is not wired into the page.** It lives in `trade_book.traccia`, which is the bench.
   Putting it in `strategies.atr_buy_sell_simulation` as `regime: pd.Series | None = None` is
   justified now, but it should wait for item 1: wiring a rule in is what makes it hard to remove.
4. **C6 at efficiency 0.5 is the declared cell for the next round.** It beats C2b D=12 on both axes
   in all three periods and clears the null; it fails criterion point 4 by 0.8–2.5 points and has
   never been read on a second asset. Declare it, then confirm on history or assets this round did
   not touch — not on ETHUSDT, which is spent.
5. **C3 as a diagnostic rather than an exit.** It fires on 100% of losers and under 2% of winners:
   as a *label* for "this trade's plan is dead" it is nearly perfect, even though acting on it only
   buys what any stop buys. A trade marked by C3 and still open is the natural candidate for the
   page's trade autopsy.
6. **The re-arm stays unbuilt**, correctly: it protects an exit, and none passed.
7. **`tuned_defaults.py` for «ATR Bands» is stale**: measured with the old fill, and `"precedente"`
   is still missing from the sweep's grid.
8. **The page work** — exit reason on hover, the trade autopsy table, the MAE-vs-result scatter —
   was gated on a condition passing. The autopsy table is worth building anyway, now that the book
   computes it.

## 10. Where the numbers live, and how to re-run them

| file | what it holds |
|---|---|
| `reports/atr_baseline_BTCUSDT_15m.csv` | §2, the three executions over the three periods |
| `reports/atr_exits_BTCUSDT_15m_{scoperta,convalida,avanti}.csv` | §4, the 45 cells with their Wilson intervals |
| `reports/atr_c11_BTCUSDT_15m_*.csv` | §5, the continuation map |
| `reports/atr_gate_15m.csv` | §7, the gate on both assets |
| `reports/atr_exits_scelta.json` | the declaration of §6.3, tracked so it stays on the record |

```bash
python -m scripts.atr_exit_lab --selfcheck                              # no store, fake candles
python -m scripts.atr_exit_lab --stage baseline --periodo tutti --save  # §2
python -m scripts.atr_exit_lab --stage screen --periodo scoperta --gate --save   # §4, §5
python -m scripts.atr_exit_lab --stage screen --periodo convalida --gate --save
python -m scripts.atr_exit_lab --stage screen --periodo scoperta --null          # §6.1
python -m scripts.atr_exit_lab --stage gate --save                      # §7
python -m scripts.atr_exit_lab --conferma                               # §6.3, reads ETHUSDT once
```

The whole set runs in under thirty seconds on the store. Tests: `.venv312/bin/python -m pytest`,
1,423 passed and 3 skipped; the 97 new ones are in `tests/test_trade_book.py`,
`tests/test_exit_conditions.py` and `tests/test_atr_exit_lab.py`.
