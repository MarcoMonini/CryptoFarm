# Handoff — CryptoFarm

Date: **2026-12-04**. Working branch **`claude/eager-goldberg-8tzl0h`**. This session built and
measured the «ATR Bands» defensive exits (`atr-bands-exits.md`, no longer a design) and **updated
the candle store, which now ends 2026-12-03** — so for the first time there is a clean forward
window after the 2026-08-19 end that every earlier measurement in this project was taken on.
It then built **the batch backtest** (`batch-backtest.md`), the standard comparison against buy &
hold the user asked for: the whole store from 2017 in 3- and 6-month batches extended until their
open trade closes, «ATR Bands» with and without G, from the command line and from the page. **It has
not been run on the real store**: the cloud container it was written in cannot reach Binance.

`main` holds everything up to **PR #17** («ATR Bands» fixed and given three executions, merged
2026-12-03). Merge history, newest first: PR #17 `claude/eager-goldberg-8tzl0h` (2026-12-03), PR #16
`claude/relaxed-planck-lna6pp` (2026-12-02), PR #15 and PR #14 `claude/relaxed-planck-lna6pp`
(2026-12-02), PR #13 `claude/decomposer-pivot-study` (2026-11-21), PR #12 `claude/decomposer`
(2026-10-10), PR #11 `claude/nice-volta-bc2ol3` and PR #10 `claude/focused-gates-7lbsef`
(2026-09-15), PR #9 `claude/audit-confluenza` (2026-08-30), PR #8
`claude/ricerca-quant-ml-cinque-asset` (2026-08-27), PR #7
`claude/trading-strategies-performance-fb39oc` (2026-08-25). The older branch `ai-labeling-rewrite`
(3-state ML pipeline) is **closed with a negative result** and was never merged: see
`.claude/docs/strategy.md` §10-13 and "The ML strand" below.

## State at a glance (2026-12-06)

Fifteen-odd families measured. **Three results pass the matched-exposure control, three are
candidates, the rest are closed** — each with the measurement that says why.

| strand | verdict | the number that decides it | document |
|---|---|---|---|
| **entry model** (fast trades, slow gates) | **passes** — wired in at the head of `MODEL_PRECEDENCE` | +2.071% net per trade out of sample, 148 trades, 14/15 symbols, 100th percentile vs random entries | `modello-ingresso.md` |
| swing structure, Wyckoff LPS | **candidate** — in the menu | 98th / 94th percentile vs matched random placement; picked out of 192 cells on both periods, so not out of sample | `pivot-study.md` |
| RL policy | partial — wired in | beats passive 11/15 out of sample and halves the max drawdown; the *when* is only weakly above chance (Wilcoxon p = 0.169) | `politica-rl.md` |
| cross-sectional rotation | partial — a page view | 89% of configurations profitable out of sample, DD 45.7% vs 91.0%; the median does not survive DSR at the honest trial count | `ricerca-quant-ml.md`, `piano-strategie.md` |
| swing model | closed | IC +0.043 out of sample, but wins 1/15 symbols at matched exposure | `modello-swing.md` |
| confluence, gated and always-in | closed | every parameter is a proxy for trade count; in-sample → out-of-sample Spearman +0.056 | `strategia-confluenza.md` |
| indicator strategies, short side | closed | below 1h nothing beats passive; out of sample no family does; the short worsens 5/5 | `backtest-strategie.md`, `strategie-nuove.md` |
| hourly rotation | **not measured yet** — module and page view built | 8 liquid assets ranked every hour on five technical components, BTC's 100-day mean as bear switch; the random-selection control is the first measurement to run | `hourly-rotation.md` |
| **bear-market gate** (no long while BTC is under its daily 100-day mean) | **passes** — the user's own proposal, in the bench, not in the page | net up and drawdown down in **6 of 6** asset × period cells, and the matched-exposure percentile rises in all six (BTC discovery 24.8 → 69.3, ETH 14.8 → 91.8); 2–3 distinct bear episodes behind it | `atr-bands-results.md` §7, `atr-bands-exits.md` §6 |
| «ATR Bands» baseline, three executions | **measured (2026-12-04)** — in the menu | breakeven at the maker fee: profit factor 0.96-1.05 over nine years, 46-54% of quarterly windows won, the *when* at the 24.8th percentile in discovery; the three executions are indistinguishable and their order flips between periods | `atr-bands-results.md` §2 |
| **batch backtest** (3/6-month batches vs buy & hold, from 2017) | **built and run** — CLI and page view | first real use: the parameter grid below, 1- and 3-month batches on 15 symbols | `batch-backtest.md` |
| «ATR Bands» after the upper-band sale: ride (trailing stop instead of the sale) and re-entry (buy back on a later close above the band) | **ride set aside by the user; re-entry measured on discovery only** | the ride changes every band exit while G is open. The re-entry fires after 38% of exits on the very next bar (57% within 6), two in three re-entries lose, and the 2 ATR exit adds about +8-12 points over 2021-2023 (control pct 95-97) while rising months won go only from 5% to 11-16%. The KAMA exit is beta: 2021 only, DD 38%→51%, chance-level control. **Outer bands KAMA ± 6·ATR** (§2 D): the breakout entry loses at every M; the **crash exit with the disarm until KAMA** is now **the default of «ATR Bands»** (§2 E, user, 2026-12-04): on the whole BTC 15m store with G, +285.8% → +354.1%, exposure 28% → 21%, matched-exposure pctl 88.5 → 96.5, worst drawdown unchanged at 57%. A fixed % stop (3-6%) is an option and never beats it | `atr-ride-exit.md` |
| «ATR Bands» ride while a daily trend flag is on (Turtle 20/10, EMA stack + ADX, 28-day momentum); the stop at the level; the pullback and G-override re-entries | **ride: candidate (2026-12-06)**, **the page's and the batch backtest's default** (user, 2026-12-06: «ATR Bands» = ATR + G + Turtle with the stop; switches turn either off); the rest rejected | the rising months are lost behind G (37%) and after the band sale (33%), not waiting for the band (2%). The ride with turtle: BTC +354% → +2,892%, DD 57.1% → 53.0%, pctl 96.5 → 98.5; ETH +1,228% → +8,124%, rising batches won 9.5% → 28.6%. All three flags agree, and the result holds without the five best trades. Flat on BTC 2024-2026, worse on ETH 2021-2023. Chosen on the same store: **the other 13 symbols are the test**. The level stop fires twice as often and loses 2021-2023 | `atr-trend-capture.md` |
| «ATR Bands» short: every rule mirrored, entries only while G is closed, measured alone | **not passed (2026-12-07)** — criterion declared before the run | BTC +33.1% over nine years (2017-2020 +30.6%, 2021-2026 +1.9%), ETH +121%, when pctl 97.5 / 98.0; but the median batch with a trade loses (−1.7%), 6 of 15 symbols positive, the 6-ATR stop closes half the shorts. 23,588 trades audited against the candles, zero violations; an independent simulator matches every trade. No funding yet. Next is the user's: the combined book, or funding | `atr-short.md` |
| Why the short fails; G as an SMA/EMA crossover (50/100, 50/200, 100/200); the short only in the down-trend Turtle | **closed (2026-12-07)** — declared before the run | BTC's bear regime has no arithmetic drift (−2.8 bp a day, t −0.3): the short has nothing to earn whatever regime it uses. No crossover replaces G on the long (0-1 of 15 symbols beat its total, every drawdown deeper). No short variant passes: the median batch with a trade loses with all eight, at most 7 of 15 symbols positive; the Turtle-only short is the best on BTC (+73.9%) and still negative since 2021. Selling an open long when G closes: worse total on 11 of 15 symbols, not adopted | `atr-regimes.md` |
| Live bot: «ATR Bands» long on OKX, Render background worker | **built and tested against a fake exchange, not deployed (2026-12-12)** — `bot/`, `python -m okxbot`, dry run by default; every order kind run on the real account with `python -m okxbot.prova`, 15 of 15 steps (2026-12-13); open: the batch backtest on OKX's candles (T5), the dry week on Render (§3.11) | At OKX spot fees (0.08/0.10%) the backtest halves (BTC +1,446%, ETH +4,154%). The USDT perpetual at leverage 1 beats spot on all 15 symbols over 2021-2026 even after funding (BTC +174% vs +160%); funding takes a third of BTC's gross. Post-only makers at the bands, the stop the only taker; the queue (fill on a trade-through) is the risk to measure in demo. OKX's API docs read (§6): leverage 1 allowed, Futures mode set once by hand, post-only crossing is cancelled after acceptance, the perpetual stop must re-send until flat, Cancel All After as a dead-man switch. Decided 2026-12-12: the instrument is the X-Perp `BTC-USD_UM_XPERP-310404` (the EEA account has no USDT perpetual; margin in USDC; funding every 8 h), the sub-account and its trade-only key exist, up to three assets (`ASSET1`-`ASSET3`) and N users, each a sub-account linked to one asset, with `USER<n>_WALLET` (default 100%) and `USER<n>_LEVERAGE` (default 1, above 1 unmeasured) (§3.8), the state is rebuilt every cycle with four rules for absences (§3.1), Cancel All After at 120 s, Telegram an optional module with `/status` `/pause` `/resume` `/flat` (§3.9); decided: the bot as `bot/`, its own package and small image in this repository, with `ta` and `python-okx`, never importing `cryptofarm` (§3.10). Open: capital, whether the key needs USD/USDC, the backtest with the X-Perp's funding. Plan: a pure step with a parity test against the trade book; the cycle (§3.2, 2026-12-08) runs every 10 seconds as if it were a start — candles, account, checks, orders reconciled every cycle (bands and stop only at a close); safety (§3.4): start-up checks, per-order caps, the bot aligns to the wallet (manual orders change its state, it touches only its own), OKX's status stops trading, Cancel All After on the buys only, a 2-minute wait for a new instance (Render overlaps deploys), no emergency stop and no watchdog (user) — with memory as a cache and no disk; phases parity → OKX candles → dry run → live with small capital (no demo, user 2026-12-12) → normal capital; the task breakdown is `tasks/plan.md` and `tasks/todo.md` | `live-bot-okx.md` |
| «ATR Bands» parameter grid (KAMA 32/96/288 × ATR 8/32/96 × G 50/100/200) | **measured (2026-12-04)** — baseline kept | no cell's rank carries between 2018-2020 and 2021-2026 (Spearman +0.06 / −0.07); KAMA 288, ATR 8 and G 200 are worse in both halves; G beats ATR alone in **98.5%** of symbol × cell runs at G 100. Exposure in rising batches is 43-52% in every run: **the rises are lost by the upper-band exit, not by the parameters** | `atr-param-grid.md` |
| «ATR Bands» defensive exits, 45 cells | closed | no exit survives its controls: C2b D=12 reverses sign on ETH, C3's saving is the random walk's, C1 is worse than it; the grid's best Sharpe (+0.616) has DSR 0.66 | `atr-bands-results.md` §4-6 |
| C6 at efficiency 0.5, the efficient-downtrend exit | **candidate, undeclared** | the grid's largest effect on both axes in all three periods (+37.4 / +20.4 / +5.3 pt of net, −30 / −43 / −58% of drawdown), 4-8× its null — and 5.8-7.5% of the winners become losers, over the 5% bar. Declare it next round; ETHUSDT is spent | `atr-bands-results.md` §4.1 |
| «Open/Close EMA» | **not measured yet** — in the menu | the old defective «Trend Zones» signal: ~0.07% gross a trade at 15m, +10,672% at zero fee on BTC 2017-2026; the bench and its pass criterion are written, the store is needed | `open-close-ema.md` |
| zones study («Zone Signals») | closed as a signal — marks candles, trades nothing | no indicator zone wins 60% of the time in every year | `reports/zones_study.html` |
| 3-state ML pipeline, leg model | closed, code deleted | entering and exiting on confirmations captures zero before costs | `strategy.md` §10-13, `modello-swing.md` §1 |

**Every verdict above was priced at 0.1% or 0.05% per side and against buy & hold over one period**,
except the «ATR Bands» and gate rows, which are at the 0.02% maker fee and by quarterly windows.
Re-reading an old verdict under the new rules is a measurement, not an edit of the table.

**What every strand agrees on**: trading frequency explains most of the result (0.2% round trip was
the binding constraint); choosing parameters on the past transfers worse than not choosing (ρ = −0.69
on the rotation); the lever that works is selectivity, not accuracy; the cross section is the only
family that transfers. **Added 2026-12-04**: a drawdown reduction is not evidence until it beats the
random walk, because almost any stop lowers a drawdown on a martingale; and a rule that is in the
market less needs the matched-exposure control before "less risk" can be told from "less exposure".
Both are in `CLAUDE.md` § *Costs and the benchmark*.

## Open work, consolidated, in order of what each would decide

Collected from the documents' own "what is open" sections; the detail stays there.

1. **Run the batch backtest on the real store** (`batch-backtest.md`). *Partly done 2026-12-04:
   the parameter grid (`atr-param-grid.md`) ran it on 15 symbols with 1- and 3-month batches from
   2018-04; the 3/6-month baseline reading from 2017-Q4 is still to be written down.* Next on that
   strand: **what to do after the upper-band sale** (`atr-ride-exit.md`). The ride (hold under a
   trailing stop) was designed and declared, then set aside by the user because it changes every
   band exit. The user's re-entry (buy back if a close within N bars is above the band) was measured
   on discovery only (§2 C): it fires after half of all exits, and its best exit (2 ATR) adds little.
   Dropped. Then the outer bands KAMA ± M·ATR (§2 D): the breakout entry loses. The crash exit with a
   disarm until the price is back at KAMA was adopted by the user as the default stop of «ATR Bands»
   (§2 E): page, batch backtest and trade book, KAMA − 6·ATR, filled at the next open. Still not read:
   the other 14 symbols with the stop. **Next: other ways to follow the strong rising waves**, the
   problem none of this fixes (rising 3-month batches won with G: 5% → 11%). On the user's machine:
   `python -m cryptofarm.data.klines --update`, then `python -m scripts.atr_batch_backtest`, and
   `--symbol ETHUSDT`. It answers, over 2017-Q4 → 2026-Q4 instead of three periods from 2021, how
   often «ATR Bands» beats holding batch by batch, in rising and in falling batches, and whether G
   blocks useful periods. 2017-2020 is untouched history for G — the 2018 bear is the regime its
   6-of-6 lacked — so read it once and write the numbers into `batch-backtest.md` and
   `atr-bands-results.md`. Then move the other benches (`open_close_lab`, the rotation view) from
   `pnl.finestre_contro_buy_hold` to `pnl.batch_estesi`.
2. **The forward window now exists — `klines --update` was run on 2026-12-04 and the store ends
   2026-12-03.** The entry model and the RL policy were trained on a store ending **2026-08-19** and
   no measurement of either on later candles is recorded anywhere, so **2026-08-19 → 2026-12-03 is
   clean data for them** (for the swing structure rule only what accrues after **2026-11-21**: its
   runs of 2026-10-12 and 2026-11-21 read the store as it stood then, and its end date is not
   recorded). Freeze the artifacts and the success criteria first, then price them on the new candles
   only. Expect few trades (the entry model makes ~55 a year across 15 symbols): a check on sign and
   order of magnitude, not a proof. **With item 1, the highest-value measurement available**, and it
   no longer needs the network. «ATR Bands» has already been read on this window
   (`atr-bands-exits.md` §2, §6).
3. **Run `scripts/open_close_lab.py --all-intervals`** and read it against the criterion declared in
   `open-close-ema.md` §4: selection on 2018-2022 by median rank, confirmation on 2023 → 2026-08-19
   under the maker execution, the forward window read once after the choice. The store now reaches
   2026-12-03, so that forward window is available. Nothing blocks this.
4. **The hourly rotation** (`hourly-rotation.md`): specified and agreed 2026-12-02, **module and page
   view done** (`trading/hourly_rotation.py`, `trading/rotation_view.py`). Next: its lab with the
   component IC diagnostic and the random-selection control (spec §4), on the user's machine.
5. **Re-price the strongest earlier candidates at the maker fee and by windows**: Close ATR, Trend
   Zones and Close EMA Crossover at 4h/1d, `ichimoku_trend` at 4h, the rotation. The old verdicts were
   at 0.1% / 0.05% against a single buy & hold period.
6. **The block control on the entry model** (`modello-ingresso.md` §7). Its random control samples
   overlapping rows across symbols; on `swing_model` the block version moved a verdict once. Until it
   is redone the entry model is strong, not "significant".
7. **The confluence grid with and without the `modello` voter** — for the entry model, the RL policy
   and the swing model alike. Never run for any of them.
8. **The multiplicity correction over the 192 Wyckoff cells** (`pivot-study.md` §6). The sweep has to
   be rebuilt first: it was run ad hoc and is not in the repository.
9. **Steps 2-4 of `piano-strategie.md`**, never executed: grid ensemble, volatility targeting,
   residual momentum against BTC. Step 5 (the 2017-2020 cycle) is no longer clean for the swing
   structure strand, whose discovery period covers it.
10. **«ATR Bands»: done and measured (2026-12-04), `atr-bands-exits.md` for the method and
   `atr-bands-results.md` for every table.** The trade book, the
   eleven conditions over 45 cells, the bench, the three executions by quarterly windows, the
   random-walk null, the matched-exposure control, the multiplicity correction and the one reading of
   ETHUSDT. **No defensive exit survives its controls**; the user's bear-market gate G does, 6 of 6.
   What is left from that strand, in order:
   - **more regimes for G, not more cells**: the fifteen `klines.DEFAULT_SYMBOLS`, and 2017-2020,
     which for this strand is clean because nothing here was chosen on it. Discovery is dominated by
     2022 and the two assets measured move together, so there are perhaps two or three distinct bear
     episodes behind the 6-of-6;
   - **the order of magnitude of the ATR Bands parameters** (user, 2026-12-04). *KAMA, ATR window
     and G measured on 2026-12-04 (`atr-param-grid.md`): baseline kept, G at 100 kept; the
     multiplier is still open.* KAMA 96 (2/30), ATR
     32 × 3.0 is a baseline frozen at 15m, never searched: it is not known whether the right KAMA
     window is half a day or a week, or the right multiplier 1 or 6. The study is a coarse,
     geometric grid in **calendar time** (KAMA and ATR windows from about 6 hours to 8 days, the
     multiplier from 1 to 6, doubling), run through the batch backtest with and without G, on
     several symbols. It is read the way `tune_defaults` reads: percentile rank within each symbol,
     one coordinate at a time, the 2017-2020 / 2021-2026 split as a check, and the multiplicity
     haircut over the cells tried. The goal is the region where the strategy is stable, not the
     best cell — on this data the grid maximum transfers worse than the median. The page's batch
     view has the five parameters as fields («ATR Bands parameters», with the calendar span of each
     window) to explore by hand; the grid needs its own script, not written yet. This also settles
     the stale `tuned_defaults.py` below;
   - **G on the other strategies: set aside** (user, 2026-12-04);
   - **wiring G into `strategies.atr_buy_sell_simulation`** as `regime: pd.Series | None = None`.
     Justified now, but it should wait for the two items above: wiring a rule in is what makes it
     hard to remove. It currently lives in `trade_book.traccia`, which is the bench;
   - **C6 at efficiency 0.5 declared for the next round**: the grid's largest effect on both axes,
     in all three periods, clearing its null by 4-8×, stopped only by criterion point 4 (5.8-7.5% of
     the winners become losers) and by ETHUSDT being spent on the declared cell. A declaration plus
     a confirmation on untouched history, not a sweep around 0.5;
   - **the trade autopsy table** (the original §7 step 6) is worth building even though no exit
     passed, because the book computes it already;
   - **the re-arm stays unbuilt**, correctly: it protects an exit, and no exit passed.
   Two of the agreed §8 items are done — the window extension and the fee per execution — one is
   void as written (touch versus trade-through selects the identical bars; it is a penetration margin
   now) and **`tuned_defaults.py` for «ATR Bands» is still stale**, measured with the old fill, with
   `"precedente"` still missing from the sweep's grid.
11. **`live_bot.py` needs a `main()` and signal handling** before it can run anything unsupervised —
   and before it could paper-trade the entry model, which would also produce forward data.

## Do not duplicate: read these first

| document | what it holds |
|---|---|
| `CLAUDE.md` | repo architecture, commands, environment variables, Docker/Render constraints. **Every folder then has its own `README.md`** with the files and functions it contains |
| `.claude/docs/README.md` | the reading order for everything else |
| `.claude/docs/labeling-strategy.md` | **the labeling: labels from −1 to +1 oscillating between local extremes, several windows, and a temporal smoothing.** Read it before touching labels or training |
| `.claude/docs/batch-backtest.md` | **(2026-12-04) the standard comparison against buy & hold**: 3- and 6-month batches over the whole store, extended until the open trade closes, with and without G; how to run it from the command line and the page, and what each saved file holds |
| `.claude/docs/hourly-rotation.md` | **(2026-12-02)** The hourly rotation: specification agreed with the user, the module `trading/hourly_rotation.py` and the page view `trading/rotation_view.py`. The lab is next |
| `.claude/docs/open-close-ema.md` | **(2026-12-01)** The 0.02% maker fee as the commission base with a limit-order fill model, buy & hold compared by calendar windows, and «Open/Close EMA» with its bench, grid and pass criterion declared before running. **Not measured on real candles yet** |
| `.claude/docs/pivot-study.md` | **(2026-11-21)** The legs between the market's turns, the windowless swing hierarchy dated live, Wyckoff's rules on it (192 cells), and the last point of support in the simulator's menu: 98th / 94th percentile against matched random placement, **a candidate, not a result** |
| `.claude/docs/modello-ingresso.md` | **the first document to read on the model strand** (2026-08-29). The model at the head today, and the project's first numbers that pass the paired-exposure control |
| `.claude/docs/modello-swing.md` | (2026-08-28, updated 2026-08-30) the audit that closed `leg_model`, the extreme-proximity label, and the measurements by which that model does **not** beat chance at equal exposure |
| `.claude/docs/politica-rl.md` | (2026-08-28) the RL policy, wired in: it beats passive holding 11/15 out of sample and halves the maximum drawdown, but the *when* is above chance only weakly |
| `.claude/docs/strategia-confluenza.md` | (2026-08-27, **measured 2026-08-28**) the multi-timeframe multi-signal strategy. No look-ahead, uncorrelated voters, and **it does not beat passive holding**: every parameter's gradient points at not trading. The conclusions are at the end |
| `.claude/docs/ricerca-quant-ml.md` | (2026-08-26) state of the art from the nine repositories, the two strands measured on BTC/ETH/SOL/XRP/BNB, cross-sectional rotation, the meta filter. It corrects two conclusions of `strategie-nuove.md` that do not generalise |
| `.claude/docs/strategie-nuove.md` | the four corrections and what they changed, the 2021-2026 cycle as the dataset and why, five new strategies, the two-sided engine with the short, leverage and costs |
| `.claude/docs/backtest-strategie.md` | **the simulator's strategies measured over nine years.** 3,129 configurations, parameter sensitivity, out-of-sample behaviour, four code defects found by measuring (§8, now fixed) |
| `.claude/docs/strategy.md` | source of truth for the decisions on the **ML strand** (labeling, features, model, validation). Closed negative, but the traps still hold |
| `git log main..HEAD` | the commit messages explain the *why* of every choice and the bugs found |

Do not summarise that content: it is already written and up to date.

---

## Last session (2026-12-04): the batch backtest

Asked by the user after the «ATR Bands» measurement, which had compared with buy & hold over three
periods starting in 2021. Agreed and built (`batch-backtest.md` §2 has every rule):

- **3- and 6-month calendar batches over the whole store** (from 2017-08 on Binance). Each batch is
  **extended until its open trade closes**, and buy & hold is measured on the same dates. The two
  variants share their batches. Won = strategy − buy & hold > 0, so a flat batch in a falling
  market is won;
- **indicators continuous across batches**. The run starts when every indicator exists, G's 100-day
  daily mean included (2017-11-24 on BTC), so both variants start on the same bar;
- **G is reported as a comparison**: the `atr_g` variant, plus, on the `atr` rows, the strategy's own
  trades G kept out of and their compounded net — whether G blocks useful periods;
- **«Previous bar's band» is now the default execution** of «ATR Bands» everywhere: the page
  (`config.ATR_BANDS_EXECUTION`), `strategies.atr_buy_sell_simulation` and the batch backtest. The
  golden master and `strategy_sweep` name `"chiusura"` explicitly, so neither changed behaviour.
  The user had remembered it as the best-performing execution. The measurement says the three are
  indistinguishable (`atr-bands-results.md` §2). The reason to default to it is that it is the order
  a bot can place;
- **built**: `pnl.batch_estesi` + `etichetta_batch` (the windows), `trading/batch_backtest.py` (the
  run, save/load, Markdown report), `scripts/atr_batch_backtest.py` (CLI, `--selfcheck`),
  `trading/batch_view.py` (heatmaps, excess bars, whole run on a log scale, each batch rebased to 100
  with trades and G shading, small multiples, what G blocks, tables and CSV downloads), reached from
  the simulator through a toggle that appears with «ATR Bands». `tests/test_batch_backtest.py`, 23
  cases, page included;
- **left out on purpose**: the defensive exits and the re-arm (user, 2026-12-04).

Trap for whoever runs it: the run folders under `reports/batch_backtest/` are gitignored (curves are
a few MB). Copy a deciding run's `report.md` into the document, or `git add -f` it.

## Earlier session (2026-12-02): the hourly rotation — specification, module, page view

Full specification in [`hourly-rotation.md`](hourly-rotation.md). The user rejected the slow rotation
(weekly, raw 20-day return) as too slow and as a weak reason to expect a rise. Agreed instead:

- **universe of 8** liquid, watched assets — BTC, ETH, SOL, XRP, BNB, ADA, LINK, **UNI** (AVAX a
  candidate), meme coins excluded by rule, at most 10;
- **hourly** decisions on five technical components ranked across assets (risk-adjusted trend,
  strength against BTC, trend structure, signed volume, over-extension penalty), equal weights;
- **eligibility** before rank (close above EMA50, positive trend); **regime**: BTC above its 100-day
  mean on the last closed daily bar; **k = 3, m = 5**; the **minimum hold is a checkbox, off by
  default** — the user was not convinced by a forced hold;
- the page view will **replace** the current rotation view; `rotation.py` stays for the documented
  measurements.

**The page view** (`rotation_view.py`) replaced the weekly rotation view: exchange data by default
(the candle still forming dropped), one candlestick chart per asset with every trade, a ranking
timeline of the positions held, the ranking at the last hour, capital against the references, the
trades table (the ranking heatmap was dropped as unreadable, at the user's request). On the way, `market_data.interval_to_minutes`
was found returning 0 for `"1d"`, which broke the single-asset view's daily interval: fixed.

**After the merge of PR #14 (same day)**: a *Date range* period in the view, From/To dates next to
the hours. In a bear market of more than a year the regime keeps everything in cash and the last
hours show no trade, correctly but uselessly; a past period shows the strategy at work
(`hourly-rotation.md` §9). Then a defect the user hit live: the view downloaded on every rerun and
Binance banned the IP; now it downloads only on «FETCH CANDLES» (§10, and *Traps already met*).

**Two things to know before touching the module.** Decisions and execution are coupled in `simula`
(a missed maker entry leaves its slot empty and the next hour must know it), so there is no separate
signal list to precompute. And the regime is evaluated at the decision time, the close of the hourly
bar: the five-variant look-ahead test cuts inside a day and holds it.

## Session (2026-12-01): maker costs, a benchmark by windows, «Open/Close EMA»

Full write-up in [`open-close-ema.md`](open-close-ema.md). Three decisions taken **with the user**,
not to be reopened without asking:

1. **The commission base is the 0.02% maker fee** (Binance USD-M futures, VIP 0), on the page and in
   the strategy benches. `pnl.FEE_PERCENT` is the single source; `config.FEE_PERCENT` a pinned copy.
   The model strand keeps the cost its artifacts were trained with.
2. **Buy & hold over one period is no longer a verdict.** It is decided by the start date. The
   comparison is by calendar windows (month, semester) with up/down capture
   (`pnl.finestre_contro_buy_hold`, `sintesi_contro_buy_hold`), next to the matched-exposure control.
3. **«Open/Close EMA» is in the menu**: the EMA of the close above the EMA of the open, i.e. the mean
   candle body is green — the signal the defective «Trend Zones» measured — with up to three lengths
   voting and hysteresis on the votes.

**Three things to know before touching it.**

1. **The maker fee is only honest with `pnl.maker_fills`.** Without it the engines assume the
   taker's certain fill at the maker's price.
2. **A fill on the bar of the opposite signal stands.** The first version dropped it: that read the
   future, removed the trades that reverse at once, and made the maker execution beat the gross one
   (+67.8% against −49.4% on a random walk). Fixed the same day; a test and the bench's self-check
   hold it.
3. **Nothing here is measured on real candles.** The remote session has no store and Binance answers
   403. The grid (21 configurations), periods, executions and pass criterion are fixed in
   `scripts/open_close_lab.py` and pinned by a test, so the run on the user's machine cannot be
   steered by its own results.

## Session (2026-10-12 to 2026-11-21): the pivot study and the swing structure strategy

Full write-up in [`pivot-study.md`](pivot-study.md); the numbers also live in the docstrings of
`trading/decomposer.py` and `trading/swing_structure.py`. In short:

- **the decomposer grew a pivot study**: TradingVision's pivots at four windows and the legs between
  them, the legs of one size and where the indicators stand on their starting pivot (only their
  smallness sets them apart from every other pivot), the turns of the close found with no window
  (persistence, swing hierarchy) drawn on the candles, each side's moves over the last N candles, and
  a table of every hierarchy level's legs. The indicator menu went to the 27 columns that held in a
  study; the RSI section and the time-of-day heatmaps went;
- **`trading/swing_structure.py` is new**: the swing hierarchy, every pivot dated from the bar it became
  final on (rerun on every prefix it revises nothing), and Wyckoff's last point of support on it as
  **«Swing Structure (Wyckoff LPS)»** in the simulator's menu. The decomposer reads its hierarchy from
  there;
- **measured**: the default cell (15m, level 4, change of character and level above aligned) makes
  +107 / +43 bp net a trade on 2018-2022 / 2023-2026, 4.5 trades a year per pair. Against the same
  holds placed at random with one common offset (`--control`, same exposure, side mix and timing across
  pairs) it sits at the **98th / 94th-95th percentile**. The entry model sits at the 100th. Picked out
  of 192 cells on both periods, so 2023-2026 is not out of sample: **a candidate, not a result**.

**Three things to know before touching it.**

1. **The 192-cell Wyckoff sweep is not in the repository.** It was run ad hoc. `swing_structure.main`
   (16 cells of the LPS rule) and `--control` can be rerun; the multiplicity correction over the 192
   needs the sweep rebuilt first.
2. **A confirmation bar is read whole** (`_walk`). 43% of a level's pivots share their confirmation bar;
   deciding on them one at a time made 116 of 546 events out of a stale state. Two tests fail on the old
   code: keep them.
3. **The entry is not at the low.** At 15m level 4 the trade opens a median 245 bars after the pivot it
   is named for, the stop 5-6% away. A faster confirmation was measured and does worse.

**What is open**, in order: freeze the default cell and price it only on data after 2026-11-21 (every
older period is spent, 2017-2020 included); rebuild the 192-cell sweep and run `scripts/multiplicity.py`
on it; then decide whether the strategy stays in the menu. `pivot-study.md` §6.

**The two merges this handoff skipped.** PR #11 (2026-09-15): the confluence's always-in `inversione`
mode, three defects fixed and a full coordinate scan of 1,980 cells that changed no default — written
up at the bottom of [`strategia-confluenza.md`](strategia-confluenza.md) and in `CLAUDE.md`. PR #12
(2026-10-10): the decomposer page imported from TradingVision, the zones study over this project's
indicators and «Zone Signals» in the simulator, which marks candles and trades nothing — written up in
`reports/zones_study.html`, the `decomposer.py` docstring and `src/cryptofarm/trading/README.md`. No
indicator zone wins 60% of the time in every year.

---

## Session (2026-08-30): the temporal smoothing, put back

The user pointed out that a **temporal smoothing between maxima and minima** had once been defined
in the labeling and was no longer there. It was deliberate and it worked at **0.7**. It is back, in
the labeling, in training and on the page.

**What the label is now**, in one line: `labeling.swing_leg_target` slides continuously from −1 at a
local minimum to +1 at the next local maximum, and the position along the leg is **70% elapsed time
and 30% price covered** (`TIME_WEIGHT = 0.7`). Full description in
[`labeling-strategy.md`](labeling-strategy.md).

**Measured**, 15 symbols at 5m from 2018, `W = 144`, out of sample from 2024-01 with a 432-bar
embargo:

| | with smoothing (0.7) | previous label (centered rank) |
|---|---|---|
| IC against the forward half | **+0.0433** | +0.0405 |
| causal reference (`pos_canale`) | +0.0296 | +0.0297 |
| **excess over the reference** | **+0.0137** | +0.0108 |
| per-symbol median | +0.0500, 14/15 agreeing in sign | — |

The honest number improves; **the verdict does not change** — the swing model still does not clear
the commission, and the reason is in `modello-swing.md` §5.3.

**Three things not to break.**

1. **`labeling.TIME_WEIGHT = 0.7` has three consumers** and they must not drift apart:
   `swing_trainer.PESO_TEMPO`, `config.SWING_TARGET_TEMPO` (a copied literal, because
   `trading/config.py` imports nothing by design) and `tests/test_swing_target.py`. A drift here is
   silent: the page would draw one label and the model would be trained on another. It has already
   happened once, in this very session, which is why the constant now has a test.
2. **The embargo is three windows** (`EMBARGO_FINESTRE = 3`, 432 bars), not one. The leg label looks
   ahead as far as the *next extreme*, a variable distance longer than `W`; a single window was
   enough only for the centered rank.
3. **The yardstick is the forward-only half.** The label's past half is reproducible by a Stochastic
   (IC 0.70 against the full target), so an IC measured against the full label is 93% memory of the
   past. Every figure above is scored with `verso="avanti"`.

**The artifact now records its label** in the metadata
(`labeling: {method, window, peso_tempo, embargo_finestre, base_interval}`), so a drift is
detectable from disk instead of by reading the code.

## Documentation language

**Everything in this repository is written in English** — `CLAUDE.md`, `.claude/docs/`, every
folder `README.md`. The rule is at the top of `CLAUDE.md` and it is not a style preference: it had
been given before and the documents drifted back to Italian anyway. Answer in Italian in the chat if
the user writes in Italian; write the files in English. Code identifiers, comments and docstrings are
still Italian and are out of scope — changing them touches tests that assert on Italian names.

---

## Session (2026-08-30): simplification and documentation

No new measurement and no behaviour change: **−9,570 lines** of code and a `README.md` in every
folder.

**Deleted** (git is the archive, `git log --diff-filter=D --name-only` finds it): all of `backup/`
(`unused/` and `v2/`, ~7,100 lines no test ever ran), the two families closed with a negative result
along with their tests (`policy.py`, `dagger.py`, `policy_trainer.py`, `leg_trainer.py`, and the two
dispatch branches in `ml/signals.py` and `trading/strategies.py`), `trading/live_frames.py`,
`uv.lock` and `requirements.txt` (neither was read by anything), the two dated handoffs.
Every comment that pointed at that code was **repointed to the document holding the measurement**,
not deleted: the measurement still holds, the code does not.

**Documented**: fourteen new or rewritten `README.md`, one per folder, listing the files and their
public functions — derived by reading the syntax tree, not from memory. `models/README.md` still
described the keras era; `reports/README.md` did not mention the `cs_*` and `meta_*` tables; the
root `README.md` declared `policy_model` as the active model. `.claude/docs/INDEX.md` became
`README.md`.

**Local data, deleted with approval**: 4.7 GB, from 9.3 down to 4.6. Out went
`market_data/rl_stati.pkl` (3.5 GB of cache keyed on the artifact signature, `scripts/rl_lab.py`
rebuilds it), `swing_previsioni.pkl`, `tuner_logs/` (keras-tuner is no longer a dependency), `.venv`
and `.venv3.13`, the `models/` artifacts of the two closed families and the three `.keras` files of
the previous era, `.claude/RESUME.md` and the pytest/ruff caches.

**Four things that looked deletable and were not**, each found by verifying instead of trusting the
size:

| | why it stays |
|---|---|
| `.venv3.12` (1.9 GB) | it is the project interpreter in PyCharm (`Python 3.12 (CryptoFarm)`), not `.venv312`. Deleting it breaks the IDE silently |
| `analysis_cache/` (31 MB) | it is not only output: `scripts/multiplicity.py --cache` **reads** `analysis_cache/*/*_annuale.parquet` as input |
| `.claude/.headroom_*` | state of a live process (PID 69612), not leftovers |
| `.serena/` | project configuration of a tool in use |

`models/.gitignore` still named `policy_trainer` among the ways to regenerate the artifacts.

---

## Session (2026-08-29): the entry model, wired in with a positive result

All of it in [`modello-ingresso.md`](modello-ingresso.md). Four things before restarting:

1. **The head of the chain changed**: `entry_model_veloce`, then `entry_model`, then the earlier
   families. The fast one generates the trades, the slow one acts as a **gate** on the entry bar
   only.
2. **The question changed, not the model.** Not "how close are we to a local extreme" but "how much
   does buying here return". At equal selection the first identifies lows better (37.2% against
   23.0%) and returns **2.4 times less**. Precision and money are not the same thing, and that is the
   measurement that moved the target.
3. **These are the first numbers that pass the paired-exposure control**: +2.071% net per trade out
   of sample, 148 trades, 14/15 symbols profitable, 100th percentile over 200 draws. The comparison
   with passive holding does not count — out of sample the median passive does −34%, so staying out
   pays by itself.
4. **The lever is selectivity, not accuracy.** At 10% of bars flagged the net is below the
   commission, at 0.5% it is ten times above it. Hence threshold, gate and holding live in the
   artifact metadata and not in the widgets: moving them calls for a different strategy.
5. **It serves up to 30 minutes and above that it stays quiet** (`signals.entry_fuori_misura`, §8.2).
   The threshold is a return, not a quantile: on the same threshold the flagged bars go from 0.063%
   at 5m to 2.98% at 1h and 28.1% at 1d. Above the half hour it was serving a different strategy
   under the name of the measured one.
6. **Trading more is possible and the cost is known** (§8.1). At 1% of bars flagged it is 330 trades
   instead of 148 and the compounding does not get worse, but the net per trade halves and the
   profitable symbols drop to 13/15. `entry_lab --frequenza` redoes the table.

**Two things remain open and are written in §7 of that document**: the block control (rows overlap
each other and across symbols, and this has already flipped a verdict once) and the confluence grid
with and without the `modello` voter.

**Not to be mistaken for a fault:** at 5m the model flags one bar in fifteen hundred. Over the page's
initial window, 240 hours, zero trades is what to expect, and on BTCUSDT — a single trade in the
whole out-of-sample period — the maximum prediction over 2,880 bars stays below the threshold.

**New trap:** reusing a variable name inside a printing loop overwrote the overall average return
with the last symbol's, and the wrong number ended up in the metadata, i.e. in the service. There is
a test that runs `addestra` on two fake symbols and requires the saved average to lie **between** the
two per-symbol averages.

---

## Session (2026-08-28): the AI model, redone and closed negative

All of it in [`modello-swing.md`](modello-swing.md). The three things to know before restarting:

1. **`leg_model` is out of `MODEL_PRECEDENCE`, on purpose.** A reviewer in fresh context found that
   its two thresholds were tuned on the verification sample, that the random control sampled i.i.d.
   rows from a population overlapping for 7/8 of the horizon, and that the average net per entry is
   **negative at all six thresholds**. The artifact stays on disk; the reason is written next to the
   constant. Whoever puts it back must redo the yardstick first.
2. **`swing_model` exists, is trained, and is not wired in.** The statistical signal is there — IC
   +0.0433 out of sample against a causal reference of +0.0296, 14/15 symbols agreeing — but against
   a random control **at paired exposure** it wins on 1 symbol out of 15, i.e. chance. The apparent
   advantage over passive holding was entirely "staying out of the market".
3. **The signal is U-shaped, and that changes how it is used.** The +1 pole is not "sell": it is
   "strong trend in progress", and in crypto continuation pays. Selling the predicted highs — the
   natural reading of a target in [−1, 1] — sells the best bars. Whoever picks this up must start
   here, not from the directional rule.

**New trap to know:** `swing_target` looks `W` bars into the future, so it does not go among the
features unless delayed by **at least `W`+1**. At a one-bar delay the IC goes from 0.050 to
**0.673**, which is not a model but the leak. It is written in the docstring and there is a test.

**Three untried paths**, in order of cost: sizing the position with `|prediction|` instead of using
it as a switch; taking the decision to a daily scale; using the model as a **voter** inside
Confluence, where it does not have to beat passive holding on its own.

---

## Sessions (2026-08-24 to 08-27): the trading strand

Three consecutive sessions. **The third (2026-08-26/27) is the most recent and partly corrects the
first two**; its measurements are in [`ricerca-quant-ml.md`](ricerca-quant-ml.md). The two sections
below remain because they describe how we got there, not because they are the last word.

Two choices from that session were taken **with the user** via `AskUserQuestion`, with an explicit
answer, and are not to be reopened without asking: pruning the menu with a "medium cut" (seven
entries out, the three borderline cases in — see `CLAUDE.md`, "Functions of `strategies.py` the menu
does not reach"), and adding cross-sectional rotation **as a view of the page**, not as a script
only. Only one thing remains offered and undecided: whether to drop the wide 15-asset universe
entirely from the rotation view, where today it serves as a control on what makes things worse.

### Session 1 — measuring the existing strategies (`d82b3db`, `8f4ccd8`)

3,129 configurations of the simulator's 12 strategies, on BTC 2017-2026 at 15m, plus controls on ETH
and on other intervals. Result: **at 15 minutes almost everything loses**, and trading frequency
explains almost all of it (strategies making thousands of trades a year pay more in commissions than
their margin per trade). Out of sample, even what looked solid in sample collapses.
Scripts kept: `scripts/strategy_sweep.py`, `scripts/sweep_report.py`, `scripts/strategy_focus.py`.
Tables: `reports/*_15m*.csv`.

### Session 2 — corrections, new dataset, new strategies, short (`61603cc`)

**The four corrections** the user asked for, all applied and measured:

| defect | correction | effect |
|---|---|---|
| menu entry `"Supetrend"` ≠ dispatch `"Supertrend"` | string fixed in `config.STRATEGIES` | the entry runs: +450% at 4h in the best configuration |
| `"ATR Bands"` had the dispatch branch but no menu entry | entry added | selectable: +678% at 4h |
| stop loss of `buy_sell_limits_close_simulation` commented out | restored | inert at the 99% default, active at operational values |
| `EMA200` was the EMA **of the open** over the short window, and Trend Zones compared it with `EMA20` (an average against itself) | column removed, the three functions read `EMA100` | Trend Zones 4h from **−21.9% to +309.3%**, from 202 to 10.6 trades/year |

The golden master was regenerated **once only** and the diff verified entry by entry: 17 entries, all
of `add_technical_indicator` and of the three functions that read `EMA200`, across the four
scenarios.

**The dataset changed**: no longer 2017-2026 but **2021-01-01 → today**, because the two cycles are
different markets (BTC 2017-2020: +2,803%, CAGR 132%, Sharpe 1.44 — 2021-2026: +166%, CAGR 19%,
Sharpe 0.59) and **the parameters do not carry from one to the other**: choosing on the old cycle and
measuring on the new one, four strategies out of five go into loss.

**Five new strategies** in `trading/strategies_ls.py`, on seven indicators never used before (ADX,
Donchian, Bollinger, Keltner, StochRSI, OBV/MFI, Ichimoku): `donchian_breakout`, `squeeze_breakout`,
`trend_pullback`, `ichimoku_trend`, `band_reversion_gated`.

**The short side is simulable**: `pnl.simulate_positions` takes position changes
`(time, price, +1|0|−1)` — the two-signal-list format cannot express a direct reversal — with
commission on both legs, daily carry cost (funding, 0.03%), leverage and liquidation at zero capital.

### The results, unsweetened

- **The corrected historical ones beat the new ones in sample** (Close ATR +575% at 1d against +120%
  for the best new one), but on grids 100 times larger: the honest column is the median.
- **Out of sample (chosen 2021-2023, returned 2024-2026) no strategy, of any family, beats passive
  holding.** The only new one with a positive sign is `band_reversion_gated` (+11.1%).
- **The real advantage is on risk, not on return**: `band_reversion_gated` does +84% with 22%
  drawdown against +166% with 76.5%; **at 2× leverage it becomes +196% with 41% DD**, i.e. it beats
  passive holding on both axes (in sample).
- **The short takes away instead of adding**: the median gets worse in all five strategies (donchian
  −22% → −57%; ichimoku +15% → −25%), it improves only in 2.6-23.6% of the pairs, and it only pays in
  2022. The only exception is mean reversion, where the short side has a 52.3% win rate.
- **The ablations** say every new filter improves the median and reduces the trades; the only
  irrelevant one is ADX as a minimum threshold in the channel breakout.

### What remains open

> **Update 2026-08-26 — the two points below are closed.** On the user's machine the store has all 15
> symbols up to 2026-08-19: SOL and BNB were measured and `donchian_breakout`/`squeeze_breakout`
> remeasured after the trailing-stop fix. The results are in `.claude/docs/ricerca-quant-ml.md` §2,
> and **two conclusions of `strategie-nuove.md` do not hold on five assets**:
> `band_reversion_gated` is negative on 4 assets out of 5, and out of sample 4h beats 1d. The
> commands below remain valid, with a correction needed in `strategy_lab`/`strategy_sweep` for
> macOS's `spawn` (see §8 of that document).

**SOL and BNB were not measured.** The user had asked for them explicitly. It is not a choice: in the
remote environment egress towards *every* exchange and aggregator answers 403 on CONNECT (Binance,
Bybit, Kraken, Coinbase, Kucoin, MEXC, Gate, CoinGecko, CryptoCompare, Messari, Yahoo, Kaggle,
HuggingFace), and no reachable public repository has recent intraday candles for those two assets.
The code already supports them. **Locally this is enough:**

```bash
python -m cryptofarm.data.klines --update --symbols BTCUSDT ETHUSDT SOLUSDT BNBUSDT
for s in BTCUSDT ETHUSDT SOLUSDT BNBUSDT; do
  python -m scripts.strategy_lab --all --symbol $s --interval 1d --since 2021-01-01
  python -m scripts.lab_report --symbol $s --interval 1d
done
```

The conclusions on regimes and on the short side hold for **one asset and one cycle** until that
runs.

**Remeasure `donchian_breakout` and `squeeze_breakout`.** The trailing stop was fixed (see the traps
below and `.claude/docs/strategie-nuove.md` §8): their rows in §6 and the `reports/lab_*.csv` predate
the fix. They need the same candles as the point above, so the two jobs are done together. The other
three strategies are untouched.

### The page, rebuilt around the registry

The simulator used to show everything: fifteen parameters in the sidebar and a dozen traces, the same
for every strategy. Now `trading/panels.py` holds the map strategy → indicators → parameters →
traces, and the page reads it: you see only what the chosen strategy actually uses, and everything
only when none is selected. `trading_analysis` went from thirty keyword arguments to a dictionary,
the chain of `if strategia == ...` is gone, and `simulator.py` went from 672 to 402 lines.

The five new strategies are in the menu, **always and only long**: the short side is measured at a
loss. They go through the classic engine via an adapter from position changes to two lists, exact
without the short side and verified against `simulate_positions`. **Their numbers on the page are
more optimistic than `reports/lab_*.csv`**, because that engine does not charge funding and does not
know about leverage: the page says so next to the result.

Traps found by looking at the rendered figure, not at the code: aquamarine over the candles is
confused with a bullish body (the palette validator approves the pair, because it does not know one
of the two is a filled body), and the overview put two "short EMA" and two "upper band" entries in
the legend. Both pinned by a test.

### New code in the trading strand

| file | what |
|---|---|
| `trading/indicators_extra.py` | `ExtraParams` + `ExtraCache`: ADX, EMA, ATR, KAMA, Donchian, Bollinger, Keltner, StochRSI, MFI, OBV slope, Ichimoku, memoised per parameter. **Donchian is shifted by one bar** (`.shift(1)`): without it, the channel contains the bar that breaks it |
| `trading/strategies_ls.py` | the five new strategies, all with `allow_short`; they return position changes, not two lists |
| `trading/pnl.py` | `simulate_positions` alongside `simulate_trading_with_commisions`. `CARRY_DAILY_PERCENT = 0.03` |
| `scripts/strategy_lab.py` | grids for the new ones (592 configurations), `ProcessPoolExecutor` with candles inherited by fork, short-aware metrics (`n_long`/`n_short`, contribution per side) |
| `scripts/lab_report.py` | overview, paired short effect, ablations, transfer between datasets, out of sample with configurable windows, historical vs new ranking, leverage and costs |
| `tests/test_long_short.py` | 14 tests: long/short symmetry, costs on both legs and over time, leverage and wipe-out, events ignored after liquidation, **no look-ahead** (truncated series → identical events) and "long-only never goes short", parametrised over the five strategies |

`tests/test_simulator_golden.py` now also covers `simulate_positions` (a sequence with a direct
long→short reversal).

Tables produced: `reports/lab_*.csv` (overview, short effect, ablations, ranking, out of sample,
leverage and costs; suffixes `_1d`, `_4h`, `_4h_ciclo2017`, `_ETHUSD_4h`).

### A fault that had been there for a day: rotation with an empty store

`rotation.load_universe` built `pd.DataFrame({})` from an empty dictionary — which is born with an
**integer** RangeIndex — and then filtered it with `frame.index >= since`. Comparing int64 with a
string raises `TypeError`, so with an empty `market_data/` the rotation view **crashed** instead of
showing the warning that has sat next to it all along. That is the normal condition in production:
Render's free plan has no persistent disks.

The same fault hid the collection of `tests/test_simulator_page.py`, which exercises it at module
level. In that session I had attributed the failed collection to the Python version: **that was
wrong**. With the fix the suite runs whole, without `--ignore`.

### The confluence (2026-08-27, measured 2026-08-28)

The full design and **the verdict** are in [`strategia-confluenza.md`](strategia-confluenza.md):
measured on 15 assets over seven years, **it does not beat passive holding**. No look-ahead and
uncorrelated voters, but every parameter's gradient points at not trading. Only the map of what
exists remains here.

| file | what |
|---|---|
| `trading/mtf.py` | `align_to_lower`: reads the **closed** long bar, shifting it by one period. It is the only defence against look-ahead between intervals |
| `trading/voters.py` | `held_state` (events → held state) and `decayed_vote` (state → fading vote). It is the signal's memory, i.e. what makes the confluence able to trigger |
| `trading/confluence.py` | the strategy: seven voters by default on four planes (an eighth, `modello`, is registered and kept out of the default since 2026-09-15), weighted score, breadth by family, threshold that moves with the higher planes, three-condition exit. `stati_dei_votanti` isolates the expensive part |
| `trading/portfolio.py` | one capital across several assets, with missed opportunities and concentration |
| `scripts/confluence_lab.py` | the bench: three grids, basket, three references, `--selfcheck` that runs without the store |
| the "Confluence" entry in the simulator | two panels (decision and voters) and the explanation attached to every marker |

**Four things already known that must be kept in mind when reading the results:**

1. the expectation declared *beforehand* is the same order of return as passive holding with a much
   smaller drawdown, **not** a higher return. If the result were much better, the first hypothesis to
   check is look-ahead, not success;
2. the most likely risk is not that it loses: it is that it **trades too little** for anything to be
   said. The number of trades per year goes next to every result;
3. the **necessity per voter** is in the results table (`nec_*`, `necessarieta_max`). Above 0.60 the
   ensemble is that voter in disguise, and the metrics are talking about it;
4. the trial count for `multiplicity.py` is at the top of every CSV produced. `ampia` is 4,800 cells:
   looking at the best one and reporting its Sharpe without discounting it is not a measurement.

---

## The ML strand, briefly

Closed negative and **not to be reopened without reading `strategy.md` §10-13**. In one line:
entering on the confirmation of a low and exiting on the confirmation of a high captures **zero on
average**, on all 15 symbols, at every threshold, *before* costs. The confirmation is paid twice and
the median leg is worth 1.76-2.05 of them. No choice of model, features or hyperparameters changes
it.

What **not** to redo: retuning the decision threshold (§12.6), adding DAgger iterations (it works but
cures a different problem), trying a different architecture (in-sample is already below cost, it is
not overfitting), trusting an attribution with a "perfect" exit (use `confirmed_reversal_rows` and the
control with random entries).

Still open, in this order: `capture` beyond 0.40 (never measured up to 0.85); the formulation of
§13.4 (at the confirmation bar, predict whether *this* leg will exceed `2 × threshold + cost`); then
microstructure data (`aggTrades`) and the maker fill model (Phase 0.3).

---

## Things that are not in the documents and are needed right away

- **Use `.venv312/bin/python`.** The pre-existing `.venv` is Python 3.9 without `scikit-learn`; the
  project requires ≥3.12. Normal install: `pip install -e ".[app,data,dev]"`.
- **Network: it depends on where the session runs.** On the user's machine `raw.githubusercontent.com`
  and `api.github.com` answer, and the repositories' READMEs download (done 2026-08-26). The
  paragraph below applies to the **remote environment**, not to the local one, and should be read
  that way.
- **Network blocked in a remote session.** No exchange and no aggregator is reachable (403 on the
  proxy's CONNECT); even GitHub's *search API* is denied because the session is bound to its own
  repositories. PyPI, the contents of the configured repositories and release assets remain
  reachable. Do not waste time retrying new hosts: it has already been done exhaustively.
- **`market_data/` on the user's machine has all 15 symbols** at 5 minutes (gitignored). At
  2026-08-19 it held 284 MB, from 614,732 to 945,675 candles per symbol: that is the store of the
  `ricerca-quant-ml.md` measurements and of the entry model and RL artifacts. It has been extended
  since — the decomposer's docstring measures BTC 15m to **2026-10-06** — so **check
  `klines --manifest` for the end date before claiming a window is out of sample**.
- **A remote session starts empty.** As of 2026-12-01 the cloud container has no `market_data/`
  candles, no `models/` artifacts and no `.venv312` (it is created with
  `python3.12 -m venv .venv312 && .venv312/bin/pip install -e ".[app,data,dev]"`). Code and tests run
  there; measurements on the store do not. An earlier remote environment (2026-08) held two
  non-Binance files, `BTCUSD-5m.parquet` (Bitstamp, 2012 → 2026-08) and `ETHUSD-5m.parquet`
  (Bitfinex, 2016-03 → 2019-12); that is why some early controls on a second asset use the 2017-2019
  cycle.
- **`models/*.joblib` and `*.json` are not tracked** (`models/.gitignore`, extended in 2026-08).
  `meta_model.*` is the previous strategy's model: do not delete it, `load_signal_model()` still
  loads it. `MODEL_PRECEDENCE` and `active_model_name()` are the only source of truth.
- **Tests: 1,308 cases in 44 files — 1,304 passed, 4 skipped in a clean clone** (2026-12-02; the
  skips need a trained model or the candle store). `ruff check src tests scripts` and `black --check`
  clean. CI runs both jobs on every PR.
- The two long measurements (`strategy_sweep`, `strategy_lab`) take tens of minutes: start them in
  the background and wait with a polling loop, never with a chained `sleep`.
- **`analysis_cache/` is gitignored and is the input of `scripts/tune_defaults.py`.** Without it,
  `trading/tuned_defaults.py` cannot be regenerated: it would take the grids on four intervals for
  five symbols again, roughly two hours of computation. The `reports/*.csv` files are tracked.

## Rules of engagement set by the user

- Before structural changes: a written plan, then confirmation. (Suspended when the user explicitly
  says "go ahead with the implementation".)
- **Every number must be measured on the project's data, never estimated nor taken from the prompts.**
  The user has repeated: *"if a measurement contradicts a thesis in the prompt, report it — I prefer a
  correct strategy to one that confirms what I asked for."* It happened again in that session (the
  short side, which the user expected would double the opportunities, is measured at a loss) and it
  must be said unsweetened.
- Cascading controls on every result, and suspicion towards results that are too good.
- Incremental commits with a summary after every block.
- The final deliverables must also be published as a readable artifact, besides being written in the
  repo.
- **The documentation is written in English**, always. See the top of `CLAUDE.md`.

## Traps already met

**On the simulator and the backtests**

- **A download inside the rerun gets the IP banned** (2026-12-02): the hourly view downloaded nine
  symbols on every Streamlit rerun, with the indicator windows inside the cache key, and Binance
  banned the user's IP (−1003). A page that talks to the exchange downloads on a button, keeps the
  candles in `st.session_state`, builds its request from data choices only (assets, quote, source,
  period) and stops at the first refusal (`market_data.LimiteRichieste`).
- **Look-ahead inside a fill model** (2026-12-01): a limit order fills *inside* the bar, before the
  close that produces the next signal. `pnl.maker_fills` first cancelled an entry when the opposite
  signal came on its fill bar, which dropped exactly the trades that reverse at once and made maker
  beat gross (+67.8% against −49.4% on a random walk). Rule of thumb: **an execution model that does
  better than the gross execution is reading the future** until proven otherwise.
- **Look-ahead in the channels**: a rolling maximum that includes the current bar makes the breakout
  impossible to miss. `indicators_extra` shifts Donchian; the test `test_no_look_ahead` verifies that
  truncating the series does not change the events already emitted.
- **Look-ahead *inside* the bar**: a trailing stop built from the high and the ATR of the very bar it
  is tested on assumes that within that bar the favourable extreme comes first. **`test_no_look_ahead`
  does not see it**, because it truncates the series *between* bars and the bar triggering the event
  stays identical: it takes the control that perturbs the high of the exit bar alone
  (`test_trailing_stop_ignores_the_high_of_its_own_bar`). The stop must be computed on data closed at
  `i-1`.
- **`ta` fills, it does not leave NaN.** `IchimokuIndicator(visual=True)` builds span B with
  `min_periods=0` and fills the shift's first `slow` rows with the mean of the **whole** series: span
  B is never NaN, no guard catches it, and that fill is look-ahead. In `ichimoku_trend` the protection
  is `start = slow + span + 2`, and it must not be lowered.
- **The golden master accepts any difference** if regenerated. Regenerate only after checking the
  difference by hand, and verify the diff contains only the expected lines.
- **The golden scenarios are not interchangeable**: `close_ema_crossover_simulation` demands three
  crossovers in sequence, `close_bullish_ema_simulation` only the sideways one. Removing a scenario
  uncovers strategies.
- **`indicators._atr_ema` replicates `ta` 0.11 line by line.** If touched, it must be reverified
  against `ta`: a silent divergence moves every signal.
- **Functions decorated with `@st.cache_data` are called with `.__wrapped__`** outside Streamlit.
- **The maximum over a grid is not a result**: it must always be read with the median and the share of
  profitable configurations next to it.

**On the ML pipeline**

- **Retrospective pivots**: using `extreme_bar` instead of `confirm_bar` in a feature is look-ahead
  (`strategy.md` §7.1: median delay 1-8 bars, p99 up to 101, at its worst precisely on the wide
  moves).
- **Overlapping labels**: `t_exit` is the next confirmed pivot, a variable and potentially long
  horizon. The embargo must be sized on the high percentile. For the leg label it is **three
  windows**, not one (see the top of this document).
- **Non-causal rolling**: `labeling.py` uses `[::-1].rolling(...)[::-1]` on purpose. Correct there,
  disastrous anywhere else.
- **A label constant with several consumers drifts silently.** `TIME_WEIGHT` is copied into
  `trading/config.py` because that module imports nothing by design; there is a test that pins the
  two together. Without it, the page draws one label and the model trains on another.
- Two target defects have already **flipped the sign** of the results once (commit `7ebb2e0`).

## Suggested skills

- **`tdd`** — for any extension of the position engine or of the strategies: the costliest bugs of
  both sessions were found by tests.
- **`diagnosing-bugs`** — when a measurement does not add up.
- **`dataviz`** — before adding charts to the simulator.
- **`artifact-design`** — the user expects a visual report at the close of every block of
  measurements.
- **`ponytail:ponytail`** — the user launches it themselves at the start of a session; in the third
  one it was active at `full` level throughout.

`codebase-design` is not needed (the module structure is decided and documented). `research` is not
needed for the state of the art, which is already collected in `ricerca-quant-ml.md` §1 — but **on
the user's machine the network works**, so the old note "no external source reachable" applies only
remotely.
