# «ATR Bands»: the ride exit — design and declaration

Date: **2026-12-04**. **Status: the ride is set aside by the user, not built.** It changes the exit of
every trade that reaches the band while G is open, including the ones the band exit already sells
well, and the user wants a rule that acts only when it has to. The alternative the user proposed, a
re-entry after the band sale, is measured on discovery in §2 C and dropped by the user (little
signal). The user's next proposal, outer bands at KAMA ± M·ATR, is measured in §2 D. The breakout half
loses. The crash-exit-and-disarm half was **adopted by the user as the default of «ATR Bands»** on
2026-12-04, on the page and in the batch backtest (§2 E), with a fixed % under the entry as an option. §3-§6 stay as the record
of the declaration, written before any implementation.

## 1. Why

The parameter grid (`atr-param-grid.md` §2) found that «ATR Bands» does not lose the rises by failing
to re-enter. It trades 36-44 times in a strongly rising BTC quarter and re-enters after about a day.
It loses them because **every trade exits at the upper band**, the place where a trend's strongest
leg starts. Half to four fifths of a strong quarter's rise happens while the strategy is flat
between a target exit and the next entry. Exposure inside rising batches is 43-52% in all 405 symbol
× cell runs, so no value of KAMA, ATR or G changes it. The lever is the exit.

## 2. What discovery says — BTCUSDT 2021-2023 only

`python -m scripts.atr_ride_lab --explore`. Baseline «ATR Bands + G» (KAMA 96, ATR 32 × 3, G 100,
«Previous bar's band»), 247 target exits. **Nothing outside discovery was read for this section**:
not validation, not the forward window, not 2018-2020, not any other symbol. The ride is
approximated on the baseline's own trade list, so path effects are not in these numbers. A longer
hold can delay or remove the next entry.

**The median target exit is a good sale.** The next entry is *below* the exit price in 64% of cases
(median −0.66%, mean +0.03%). The missed rise is a **thin right tail**: a minority of exits after
which the price never comes back to the lower band.

**A. Re-entering on the breakout is worth nothing.** The literal reading of "it cannot get back in"
is: when the exit bar closes above the band it sold at (47% of exits), buy back at that close and
ride. Done without look-ahead, buying at the close and paying the taker fee on both legs, it sums to
−11.3% … +4.7% over three years across trailing distances, with medians all negative. **Closed.**
(A first version that started the ride from the band price instead of the close showed +41-57%.
That number was pure look-ahead, because the sample was selected on the close being above that
price.)

**B. Riding instead of selling is a candidate.** Keep the position when the price reaches the upper
band, and exit on a trailing stop instead:

| trailing level | mean per exit | median | > 0 | sum, 3 years | rising quarters | falling quarters | 2021 / 2022 / 2023 |
|---|---|---|---|---|---|---|---|
| high − 1 ATR | +0.080% | −0.108% | 40% | +19.7% | +27.1% | −7.4% | +18.4 / −1.3 / +2.6 |
| high − 2 ATR | +0.162% | −0.186% | 38% | +39.9% | +44.5% | −4.6% | +34.4 / −0.3 / +5.8 |
| high − 3 ATR | +0.186% | −0.136% | 43% | +46.0% | +46.9% | −0.9% | +37.0 / −1.8 / +10.9 |
| KAMA | +0.214% | −0.467% | 34% | +52.9% | +66.1% | −13.2% | +56.9 / −7.0 / +3.0 |

It does what the study asked for. The gain sits in the rising quarters, and the falling ones cost
little at 2-3 ATR. It is also everything a tail rule usually is. The median exit loses a little.
**Three quarters of the sum is 2021**, a single bull year. The ride usually ends within the next one
to three bars. So the effect is real in discovery and fragile, and the controls of §5 are written
for exactly that.

**C. The user's re-entry: sell at the band, buy back on a later close above it.** The baseline exit
stays as it is. After a target exit at bar x, bars x+1 … x+N are watched. A baseline entry inside the
window wins. Otherwise the first close above that bar's upper band, with G open, buys at that close,
at the taker fee because it is decided at the close. The band is that bar's own band, known at its
close. A re-entry needs its own exit, because the target exit would fire at once with the price above
the band. Four were tried:

- `banda`: the first close back under the upper band;
- trailing 2 ATR and trailing 3 ATR, from the highest point since the entry;
- a touch of KAMA.

Unlike B, this is a **full path simulation**: a re-entry moves or removes the next baseline trade.
`python -m scripts.atr_ride_lab --reentry`, BTCUSDT 2021-2023 only.

**The trigger is not rare.** 38% of the 247 target exits are followed *on the very next bar* by a
close above the band. The share is 48% within 3 bars, 57% within 6, 65% within 12, 72% within 24.
When the price touches the upper band in a move, the next close is often above it, so the rule does
not fire "only when needed": it fires after half of all exits. N matters little, because the
decision falls in the first one to three bars.

Baseline over the same span: +57.0%, max drawdown 37.8%, exposure 27.1%. It wins 5% of rising months
and 88% of falling ones (buy & hold +47.1%).

The monthly columns of §2 C, D and E were **rerun on 2026-12-04** after a review found that
`_riassunto` measured the strategy's month from the *previous* month's first bar, two months against
buy & hold's one. Every rising/falling-months-won figure below is the corrected one; the old ones
were 16% for the baseline, 21-37% for the re-entries. The breakout rows and the control percentiles
also moved by a trade or a point, from the gate now read at the bar's open (`exit_conditions.gate_orso`).

| N | exit of the re-entry | re-entries | false alarms (net < 0) | mean | median | > +2% | sum | 2021 / 2022 / 2023 | total | max DD | rising months won | control pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | banda | 118 | 71% | +0.07% | −0.25% | 8% | +8.8% | +11.2 / +0.7 / −3.1 | +68.5% | 39.8% | 16% | 91.1 |
| 3 | 2 ATR | 118 | 65% | +0.06% | −0.27% | 7% | +6.7% | +7.0 / +0.6 / −0.9 | +65.2% | 40.3% | 16% | 95.7 |
| 3 | KAMA | 118 | 66% | +0.13% | −0.55% | 14% | +15.2% | +29.5 / −0.1 / −14.3 | +77.2% | 51.6% | 21% | 64.8 |
| 6 | banda | 141 | 74% | +0.02% | −0.26% | 6% | +2.2% | +6.6 / +0.7 / −5.1 | +57.7% | 40.5% | 16% | 81.3 |
| 6 | 2 ATR | 141 | 65% | +0.05% | −0.25% | 7% | +6.5% | +6.3 / +0.6 / −0.4 | +64.7% | 39.7% | 11% | 94.6 |
| 6 | 3 ATR | 141 | 64% | −0.03% | −0.37% | 10% | −3.9% | +0.3 / −0.1 / −4.1 | +48.3% | 43.6% | 16% | 54.4 |
| 6 | KAMA | 141 | 66% | +0.10% | −0.54% | 14% | +14.6% | +29.4 / −0.1 / −14.7 | +75.7% | 51.3% | 21% | 61.5 |
| 12 | banda | 160 | 75% | −0.00% | −0.26% | 6% | −0.1% | +4.4 / +0.8 / −5.3 | +54.0% | 40.7% | 11% | 76.9 |
| 12 | 2 ATR | 160 | 64% | +0.06% | −0.23% | 8% | +9.3% | +7.9 / +0.9 / +0.4 | +69.2% | 39.3% | 11% | 97.4 |
| 12 | 3 ATR | 159 | 63% | −0.01% | −0.36% | 9% | −1.1% | +1.6 / +0.6 / −3.3 | +50.1% | 43.2% | 16% | 67.2 |
| 12 | KAMA | 159 | 65% | +0.11% | −0.54% | 14% | +17.9% | +31.2 / −0.9 / −12.5 | +78.0% | 50.9% | 21% | 65.3 |
| 24 | 2 ATR | 177 | 63% | +0.05% | −0.23% | 7% | +8.1% | +6.4 / +0.9 / +0.8 | +67.1% | 38.9% | 11% | 96.6 |
| 24 | KAMA | 176 | 66% | +0.07% | −0.55% | 14% | +12.1% | +19.3 / −0.9 / −6.3 | +67.4% | 49.5% | 21% | 60.6 |

The full grid, 16 cells, is printed by the script. "Control pct" is the percentile of the re-entries'
sum among 1,000 sets of holds with the same number and durations, placed at random flat bars with G
open and paying the same fees.

What it says:

- **Two re-entries in three are false alarms** in every cell (63-76%). The median re-entry loses
  0.23-0.55%, and 6-14% of them gain more than 2%. That is the usual shape of a breakout rule. The
  sum, though, is near zero: −4% … +18% over three years and 118-177 trades.
- **The 2 ATR exit is the only stable one.** It gives +6.5% … +9.3% at every N and is positive in all
  three years at N = 12 and 24. Its control percentile is 95-97, so the trigger is better than random
  timing. But what it adds is about +8-12 points of total over three years, with the drawdown
  roughly unchanged, and it does not fix the problem: **rising months won go from 5% to 11-16%**.
- **The KAMA exit is beta, not timing.** It has the largest sums and totals, +12% … +18%, and lifts
  rising months won to 21%. All of it is 2021, and 2023 costs −6% … −15%. The drawdown goes from
  38% to 50-52%, and its control percentile is 60-65, which is chance.
- **The `banda` exit adds nothing.** Re-entering above the band and leaving on the first close back
  under it is a coin flip that pays the taker fee twice.
- Riding (B) and re-entering (C) are not on the same basis: B is summed on the baseline's trade list,
  C is a full path. They should not be compared number for number.

**Reading for the user's question.** The re-entry as proposed fires too often to be the "only when
needed" rule: it triggers after half of all exits, inside the first three bars. The trigger has some
information (2 ATR, percentile 95-97), but what it adds is small next to the rise the baseline leaves
on the table: +12 points over three years, where buy & hold beats the baseline in 95% of rising months.
**Nothing outside discovery was read**, so validation, 2018-2020, the other symbols and the forward
window are all still untouched for this rule.

**D. The outer bands: KAMA ± M·ATR, on top of the baseline.** The user's proposal, dated 2026-12-04.
Same KAMA and ATR as the bands, with a wider multiplier (6 in the proposal; 4, 5, 6 and 8 measured):

- **breakout entry**: flat, G open, and the bar closes above KAMA + M·ATR → buy at that close (taker).
  The trade ends on a trailing stop at highest-since-entry − 2·ATR of the last closed bar (taker). The
  band target does not apply to it, and no base entry while it runs;
- **crash exit and disarm**: a close below KAMA − M·ATR sells any open trade at that close (taker).
  It also **disarms**: no entry of either kind until a bar's high reaches the last closed bar's KAMA;
- the base trades are otherwise unchanged.

It is a full path, bar by bar, in `percorso_esterno`. With both rules off it reproduces the baseline
trade for trade, an assertion run before every report. `python -m scripts.atr_ride_lab --outer`,
BTCUSDT 2021-2023 only. Baseline: +57.0%, drawdown 37.8%, exposure 27.1%.

How rare the outer band is, as the share of bars closing beyond it:

| M | above | below |
|---|---|---|
| 4 | 5.9% | 5.0% |
| 5 | 2.8% | 2.1% |
| 6 | 1.1% | 0.8% |
| 8 | 0.18% | 0.09% |

| M | rule | breakouts | false alarms | mean | median | > +5% | sum | total | max DD | exposure | rising / falling months won | control pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | breakout | 680 | 67% | −0.05% | −0.26% | 0% | −34.1% | +10.2% | 42.3% | 31.8% | 5% / 76% | 88.4 |
| 5 | breakout | 392 | 68% | −0.04% | −0.29% | 1% | −16.9% | +28.4% | 43.7% | 29.5% | 5% / 82% | 87.2 |
| 6 | breakout | 206 | 69% | −0.08% | −0.29% | 0% | −16.0% | +32.4% | 36.1% | 28.2% | 5% / 88% | 59.5 |
| 8 | breakout | 43 | 63% | −0.12% | −0.27% | 0% | −5.0% | +49.0% | 37.3% | 27.3% | 5% / 88% | 37.5 |
| 4 | crash | – | – | – | – | – | – | +47.9% | 15.8% | 11.3% | 5% / 88% | – |
| 5 | crash | – | – | – | – | – | – | +57.4% | 22.2% | 16.2% | 5% / 94% | – |
| **6** | **crash** | – | – | – | – | – | – | **+68.0%** | **25.3%** | **20.8%** | **0% / 82%** | – |
| 8 | crash | – | – | – | – | – | – | +55.8% | 40.4% | 25.6% | 5% / 82% | – |
| 6 | both | 206 | 69% | −0.08% | −0.29% | 0% | −16.0% | +41.7% | 30.8% | 21.8% | 0% / 82% | 59.0 |

What it says:

- **The breakout entry loses at every M.** Seven in ten breakouts lose and almost none gain 5%. A close
  six ATR above KAMA is an *extended* bar, and the move it ends gives back more than 2 ATR before it
  continues. Every sum is negative, and it does not raise the rising months won (5% in every cell). **Closed**
  as proposed, the 2 ATR trailing included.
- **The crash exit with the disarm is a candidate.** At M = 6 the total goes from +57.0% to +68.0%,
  the drawdown from 37.8% to 25.3%, and exposure from 27.1% to 20.8%. By year:

  | year | baseline | crash, M = 6 |
  |---|---|---|
  | 2021 | +71.2% | +67.6% |
  | 2022 | −20.7% | −10.9% |
  | 2023 | +15.6% | +12.6% |

  It halves the falling year and costs three to four points in each rising one.
- **The value is in the disarm, not the exit.** The same exit without the wait for KAMA buys back at
  the next lower-band touch and is stopped again, and it is **worse than the baseline**:

  | M | crash exits | total | max DD |
  |---|---|---|---|
  | 6 | 348 | +41.8% | 41.8% |
  | 5 | 985 | +18.8% | 46.9% |

  The rule is "after a close this far under KAMA, stop catching the knife until the price is back at
  the mean". It acts on entries, like G, at the scale of hours instead of days.
- **It beats the driftless random walk** (20 walks × 20,000 bars, G always open). On the walk, M = 6
  changes the drawdown by −6.5% and the total by −3.6 points; on BTC discovery the drawdown falls 33%
  and the total gains 11 points. At M = 5: −15.6% on the walk, −41% on the store. Part of the saving
  is the shape of a stop, and the rest is several times larger.
- **It is not what the study set out to fix.** Rising months won go from 5% to 0%. It is a better defence,
  not a better capture of rises.
- **Not yet done**: the matched-exposure control (it is in the market less), the batch backtest, and
  any reading outside discovery. Its neighbours: M = 5 and M = 4 give the same sign on the drawdown,
  but a flat or lower total. M = 8 fires too rarely to matter. So it is not a plateau on the total.

**E. The defensive stop as built, and the fixed-% alternative.** Adopted by the user on 2026-12-04:
the crash exit with the disarm is now part of «ATR Bands», **on by default** at KAMA − 6·ATR. The
user also asked for a second mode: a close p% under the entry price, with the same disarm, tried at
3, 4, 5 and 6%.

The rule as built (`strategies._StopDifensivo`):

- **ATR mode**: a close under `KAMA − k·ATR` of the same bar. It sells an open trade, and it disarms
  whether or not a trade is open;
- **% mode**: a close p% under the entry. It exists only inside a trade;
- **the fill**: in both modes the stop is decided at the close and **filled at the next bar's open**,
  a market order at the taker fee. §2 D sold at the deciding close, which no order can do. The next
  open keeps entry and exit on different bars, as every other exit of this strategy does;
- **the disarm**: after a stop no entry is taken until a bar's high reaches the last closed bar's
  KAMA. Entries come back from the bar after that touch.

The rule is implemented in two places:

- **The page's strategy**: `strategies.atr_buy_sell_simulation(..., stop=...)`. Off by default in
  the library, so the golden master and the sweeps keep the plain rule. On by default on the page
  through `config.ATR_BANDS_STOP`.
- **The trade book**: `trade_book.traccia_difesa`, which the batch backtest reads through
  `costruisci(..., stop=...)` with `batch_backtest.Configurazione.stop = "atr"`.

`tests/test_atr_stop.py` holds the two equal on all three executions and both modes.

Measured with the library code, on discovery with G (`python -m scripts.atr_ride_lab --stop`):

| stop | stops | total | max DD | exposure | rising / falling months won | 2021 / 2022 / 2023 |
|---|---|---|---|---|---|---|
| none | 0 | +57.0% | 37.8% | 27.1% | 5% / 88% | +71.2 / −20.7 / +15.6 |
| **KAMA − 6 ATR** | 81 | **+68.3%** | **25.3%** | 20.8% | 0% / 82% | +67.9 / −10.9 / +12.6 |
| entry − 3% | 89 | +28.0% | 22.7% | 20.1% | 0% / 82% | +35.0 / −12.1 / +7.8 |
| entry − 4% | 62 | +32.0% | 26.1% | 22.1% | 0% / 88% | +34.9 / −17.2 / +18.2 |
| entry − 5% | 44 | +61.9% | 31.5% | 23.3% | 0% / 88% | +71.5 / −21.5 / +20.3 |
| entry − 6% | 34 | +30.7% | 38.0% | 24.2% | 0% / 82% | +56.3 / −22.7 / +8.2 |

The next-open fill gives the same numbers as §2 D's close fill (+68.3% against +68.0%, the same
drawdown).

**No fixed percentage beats the ATR stop.** The % rows are not a plateau either: +28%, +32%, +62%, +31%
for neighbouring values. A fixed percentage ignores volatility. 4% is deep in a quiet month and
shallow in a volatile one, while k·ATR scales with both. The % mode stays as an option with 5% as its
starting value, the best of the four. That pick is the grid maximum, which this project knows
transfers badly, so it is a starting value and not a recommendation.

**The whole store, the project's standard comparison** (BTCUSDT 15m, 2017-11-24 → 2026-12-03,
`python -m scripts.atr_batch_backtest --no-save --stop atr` against `--stop nessuno`). This reads
outside discovery for the first time, after the user's adoption, not before it:

| variant | stop | strategy % | max DD % | exposure % | 3-month batches won | won in rising ones | matched-exposure pctl |
|---|---|---|---|---|---|---|---|
| ATR Bands | off | −40.3 | 88.5 | 51.4 | 48.6% | 15.8% | 18.5 |
| ATR Bands | **6 ATR** | **+59.5** | **75.7** | 38.3 | **59.5%** | **26.3%** | **70.5** |
| ATR Bands + G | off | +285.8 | 57.1 | 28.4 | 43.2% | 5.3% | 88.5 |
| ATR Bands + G | **6 ATR** | **+354.1** | 57.1 | 20.8 | **48.6%** | **10.5%** | **96.5** |

Buy & hold over the same span: +556.2%.

- **The stop improves both variants over nine years.** Without G it turns −40% into +60% and lifts
  the matched-exposure percentile from 18.5 to 70.5. With G the total gains 68 points, exposure falls
  from 28% to 21%, and the percentile rises from 88.5 to 96.5. Since exposure drops while the total
  rises, the gain is not beta.
- **The worst drawdown with G does not move** (57.1%). The worst fall of the run is not one the stop
  catches: the stop cuts the deep crashes inside a trade, not a slow bleed of band trades.
- **The rises are still lost.** With G the share of rising 3-month batches won goes from 5% to 11%.
  The stop is a defence, as §2 D said, and the following waves are the next study.

## 3. The rule

**Ride**: a trade that reaches the upper band while G is open is not sold there. It is held under a
trailing stop.

1. **Entry is unchanged**: «Previous bar's band», maker fee, G gating entries in the `atr_g` variant.
2. **The trigger** is the bar on which the baseline would sell: `High[k] ≥ Upper_Band[k−1]`. If G is
   open on that bar, read on the last closed daily bar exactly as for entries, the trade starts
   riding. If G is closed, it sells at the band as today. G is known before the bar, so the bot
   knows in advance which order to rest: a limit sell at the band, or nothing, with the stop armed
   on touch.
3. **The stop**: `cima` is the highest of the band price and the highs since the trigger. The stop
   level on bar `k` is `cima[k−1] − m · ATR[k−1]`, or `KAMA[k−1]` for the KAMA cell. Everything
   is read from closed bars. It fills at `min(Open[k], level)`: a gap through the stop fills at the
   open.
4. **The trigger bar is read conservatively.** The order of high and low inside a bar is unknown. If
   on the trigger bar `Low[k] ≤ band − m · ATR[k−1]`, the stop is taken as filled there, on that bar.
   This is the worst case: a real stop armed on touch would fire if the fall came after the touch.
5. **Fees**: a stop is a taker order, **0.05%** on a ride's exit. The entry stays maker (0.02%).
   A trade still open at the end of the data is marked to the last close at the taker fee, as today.
6. **G closing during a ride does not end it.** G gates entries only, as everywhere else in this
   strand, and a second exit trigger would be a second free parameter.
7. **No new entry while riding.** After the stop the next entry is searched from the next bar,
   exactly as after a target exit (`trade_book.traccia`).
8. **Variants reported**: `atr`, `atr_g`, and **`atr_g_ride`**. The ride is not applied to `atr`
   alone: in this design the ride is the use of G's "regime is good" on the exit side, and without
   G's entry filter that question is a different one.

**The cells, declared now: `m ∈ {2, 3}` ATR and `KAMA`.** Three cells, no other choice. m = 1 is
left out: it is the weakest in discovery and ends most rides on the next bar. KAMA 96, ATR 32 × 3
and G 100 stay at the baseline (`atr-param-grid.md` §4).

## 4. Periods and what each is for

| period | data | use |
|---|---|---|
| discovery | BTCUSDT 2021-01-01 → 2023-12-31 | **choose the cell**, by §5 points 1-5 |
| validation | BTCUSDT 2024-01-01 → 2026-08-19 | confirm the chosen cell, read once |
| untouched regime | BTCUSDT 2018-04-01 → 2020-12-31 | the 2018 bear market and the 2019/2020 rallies, read once |
| other symbols | the 14 other symbols of the store, from 2018-04-01 or their first candle | read once, after validation |
| forward | BTCUSDT 2026-08-20 → 2026-12-03 | sign only, read once, last |

All of them go through the batch backtest (`batch-backtest.md`) with 1- and 3-month batches, the
extension rule shared by the three variants, and the run's start fixed as in the grid.

## 5. The criterion, declared before measuring

As for the defensive exits (`atr-bands-exits.md` §7), this is a **reference, not a binding rule**:
the decision is the user's, and the report prints every point. Δ is `atr_g_ride` minus `atr_g` on
the same batches.

1. **The rises**: the share of rising batches won goes up at both batch lengths, and so does the
   capture of rises.
2. **The total**: Δ log growth over the period > 0, and the bar-level maximum drawdown worsens by no
   more than 20% relative.
3. **The falls**: the share of falling batches won drops by no more than 10 points at either length.
4. **The *when***: the matched-exposure percentile of `atr_g_ride` (`batch_backtest.percentile_quando`)
   is not lower than `atr_g`'s. Riding raises exposure in rising markets, and more exposure in a
   rising market earns more by itself. This point tells timing from beta.
5. **Not one year**: Δ log growth stays ≥ 0 with the best calendar year of the period removed. In
   discovery that is 2021, the year §2 depends on.
6. **Plateau, in discovery**: the chosen cell's two neighbours have the same sign of Δ log growth.
7. **Transfer**: on validation, on 2018-2020, and on at least **9 of the 14** other symbols (60%),
   points 1 and 2 hold with Δ log growth > 0.
8. **Forward**: the sign of Δ log growth, recorded, not a pass/fail on a few months.

**Choosing the cell in discovery**: among the cells that pass points 1-5, the one with the largest
Δ log growth. If none passes, the ride is closed and §2 is the record of why.

## 6. What is built when this is approved

Nothing outside these, and no page change until the rule passes:

- `trade_book.traccia(seg, regime, ride=None)` and `costruisci(..., ride=None)`, with
  `ride ∈ {None, 2.0, 3.0, "kama"}`. A ride's exit gets `motivo_uscita = "trailing"`. The loop
  stays the single source of the trade sequence;
- `batch_backtest.Configurazione.ride`. When it is set, the third variant `atr_g_ride` is reported,
  with the taker fee on `trailing` exits in `_netti` and `_equity`. `batch_estesi` already takes any
  number of variants;
- `scripts/atr_ride_lab.py --stage scoperta | conferma`. The second runs only after the first has
  written the chosen cell to `reports/`, as `atr_exit_lab --scelta` / `--conferma` does;
- tests, on hand-built candles:
  - a ride exits at the trailing level with the taker fee;
  - G closed at the trigger sells at the band;
  - the stop reads only closed bars, so a cut test like the confluence one applies;
  - the conservative trigger bar;
  - `ride=None` is byte-identical to today, so the golden master is untouched.

## 7. Closed or set aside here

- **Breakout re-entry** (§2 A): no edge once the look-ahead is removed.
- **"KAMA rising" as a trigger**: in discovery it does not separate exits followed by a higher next
  entry (mean +0.04% against +0.03%).
- **The ride on `atr` without G**: a different question (§3 point 8).
- **The multiplier of the bands**: still open from the grid (`atr-param-grid.md` §7).
