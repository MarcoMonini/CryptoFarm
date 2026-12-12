# Working documentation — CryptoFarm

Everything needed to pick the work back up is here. `CLAUDE.md` stays in the root because Claude
Code loads it automatically from there, and it points at this folder.

> **Language rule.** Every document in this repository is written in English. See `CLAUDE.md`
> § *Documentation language*. It is a standing instruction, not a style preference.

## Reading order

Whoever starts from scratch reads **`HANDOFF.md`** and nothing else: its top section, *State at a
glance*, is where the project stands — what passed, what is a candidate, what is closed, and the open
work in priority order — and it references the other documents. Whoever has to touch one specific piece jumps to that piece's
document.

Whoever wants to understand *how far the project has got*, in chronological order of result:
`backtest-strategie.md` → `strategie-nuove.md` → `ricerca-quant-ml.md` → `strategia-confluenza.md`
→ `politica-rl.md` → `modello-swing.md` → **`modello-ingresso.md`**, the first one with numbers that
pass the matched-exposure control. `pivot-study.md` comes after it in time: a rule read on the swing
hierarchy that gets close to that control and does not pass it. `open-close-ema.md` changes how
everything after it is priced: maker costs with a fill model, and buy & hold by windows. Last,
**`atr-bands-exits.md`**, which carries the second result to pass that control — and it is an entry
block, not a model. **`batch-backtest.md`** then fixes how every strategy is compared with buy & hold from
here on: batches over the whole store, not periods.

Whoever is about to touch labels or training reads **`labeling-strategy.md`** first: it is the
document a whole family of models depends on.

## The documents

| document | when it is needed |
|---|---|
| [`HANDOFF.md`](HANDOFF.md) | **read this first.** The state of every strand in one table, the open work consolidated in priority order, the session log, environment and measurement traps, rules of engagement. It does not duplicate the others, it references them. **To be updated at the end of a session.** |
| [`labeling-strategy.md`](labeling-strategy.md) | **how the data is labeled.** Labels in [-1, +1] oscillating between local lows and highs, the pivot windows, and the **temporal smoothing** (`TIME_WEIGHT = 0.7`) that makes the label lead the price instead of following it. Also the embargo the variable look-ahead demands, and why the training target is not the measuring stick. |
| [`strategy.md`](strategy.md) | **source of truth for the decisions** on labeling, features, model and validation, with the measurements that justify them. It has a revision table at the top. To be updated in place when something is decided. |
| [`backtest-strategie.md`](backtest-strategie.md) | **the indicator strategies, measured.** 3,129 configurations over nine years of BTC: what returns, how much it depends on the parameters, what survives out of sample, and the code defects found by measuring. The tables are in `reports/`, the scripts that produce them in `scripts/{strategy_sweep,sweep_report,strategy_focus}.py`. |
| [`strategie-nuove.md`](strategie-nuove.md) | **the operational sequel to the backtest.** The four code corrections and what they changed, the 2021-2026 cycle as a dataset, five new strategies and the engine that can also go short (`trading/strategies_ls.py`, `pnl.simulate_positions`). |
| [`ricerca-quant-ml.md`](ricerca-quant-ml.md) | the measurements on five assets: cross-sectional rotation (`scripts/cross_section.py`) and the meta filter (`scripts/meta_gate.py`), plus §2, which is the reason seven entries left the menu. |
| [`piano-strategie.md`](piano-strategie.md) | the plan agreed with the user on 2026-08-27. **Step 1 done, 2bis became the confluence, 2-5 not executed**: the work moved to the model strand. The multiplicity control (DSR/PBO) is here, and so is step 5, the 2017-2020 cycle: still unspent for the rotation and the meta filter, already spent for the swing structure strand, whose discovery period covers it (`pivot-study.md` §6). |
| [`strategia-confluenza.md`](strategia-confluenza.md) | **the multi-timeframe multi-signal strategy, measured.** Four planes with disjoint questions, seven voters chosen by family (an eighth, `modello`, registered and out of the default), threshold decided by the higher planes. On 15 assets and seven years it **does not beat passive holding**: no look-ahead, uncorrelated voters, but the gradient of every parameter points at not trading. The always-in `inversione` mode (2026-09-15) got the same answer. The conclusions are at the bottom. |
| [`politica-rl.md`](politica-rl.md) | **the reinforcement policy, wired in** (2026-08-28). It starts from a premise of the user's — "buy shortly before the crashes" — and the measurement proves it false: entries have the same drawdown as any other bar, and every stop level makes the net worse. The cause is the commission. From there, the shape of the agent, with the cost inside the reward. It beats passive holding 11/15 out of sample and **halves the maximum drawdown**; the *when* is only weakly above chance. |
| [`modello-swing.md`](modello-swing.md) | **the AI model redone and measured** (2026-08-28). The audit that closed the leg model (§1), the label and why 93% of that target is free, and the measurements for which the signal exists but **does not beat chance at matched exposure** (1 symbol out of 15). §5.4: what was wired in and what deliberately was not. |
| [`modello-ingresso.md`](modello-ingresso.md) | **the model leading today, wired in** (2026-08-29). It changes the question: not "how close are we to an extreme" but "what does buying here return". The lever is **selectivity**, not accuracy. These are the project's first numbers that pass the matched-exposure control: +2.071% net per trade out of sample, 14/15 symbols profitable, 100th percentile. The fast one trades, the slow one gates it. |
| [`pivot-study.md`](pivot-study.md) | **the pivot study and the swing structure strategy** (2026-11-21). The legs between the market's turns, with a window and without one; the swing hierarchy dated live; Wyckoff's rules on it, 192 cells; the last point of support in the simulator's menu. 98th / 94th percentile against matched random placement: **a candidate, not a result**. The 192-cell sweep itself is not in the repository. |
| [`open-close-ema.md`](open-close-ema.md) | **(2026-12-01) costs and the benchmark, changed with the user, and «Open/Close EMA».** The 0.02% maker fee as the base with a limit-order fill model; buy & hold compared window by window; the signal the defective «Trend Zones» measured, back as a strategy with a grid and a pass criterion declared before running. Not yet measured on real candles. |
| [`atr-bands-exits.md`](atr-bands-exits.md) | **(2026-12-04) measured.** Eleven candidate defensive exits over 45 cells, three periods and two assets: **none survives its controls**. What does is the user's **bear-market gate** — no long while BTC is under its daily 100-day mean — which lowers the drawdown and raises the net in 6 of 6 asset × period cells and raises the matched-exposure percentile in all six. Also the first honest batch numbers for the «ATR Bands» baseline since its fill was fixed (profit factor 0.96-1.05, the three executions indistinguishable), the random-walk null that kills two candidates, and five defects found by reading the output. |
| [`atr-bands-results.md`](atr-bands-results.md) | **(2026-12-04) the results report of the «ATR Bands» run, every table in one place.** The baseline in its three executions over three periods, the MAE and holding-time distributions by class, **all forty-five exit cells** with their fire rates and their deltas, the continuation map C11, the random-walk null, the multiplicity haircut, the single ETHUSDT confirmation and the bear-market gate on two assets. Read it for a number; read `atr-bands-exits.md` for why that number decides something. |
| [`batch-backtest.md`](batch-backtest.md) | **(2026-12-04) the standard comparison against buy & hold, and how to run it.** The whole store from 2017 in 3- and 6-month calendar batches. A batch holding an open trade is extended until it closes, and buy & hold is measured over the same dates. Indicators run continuous across batches. «ATR Bands» with and without the gate G, and what G blocks. The command line (`scripts/atr_batch_backtest.py`), the page view (`trading/batch_view.py`, from «ATR Bands»), what is saved and how to read it back. Run on the real store for the first time through the parameter grid (2026-12-04). |
| [`atr-param-grid.md`](atr-param-grid.md) | **(2026-12-04) «ATR Bands»: KAMA × ATR window × G's mean through the batch backtest.** 27 cells, 15 symbols, 1- and 3-month batches. No cell's rank carries between halves, so the baseline stays; KAMA 288, ATR 8 and G 200 are ruled out; G beats the strategy alone in 98.5% of runs at 100. The rising batches are lost by the upper-band exit (exposure 43-52% in every run), not by any parameter. |
| [`atr-trend-capture.md`](atr-trend-capture.md) | **(2026-12-06) «ATR Bands»: the stop at the level, and the strong rises.** The stop resting at the last bar's level is rejected at 6 and 9 ATR. The rising months are lost behind G (37%) and after the upper-band sale (33%), not waiting for the band (2%). Holding past the band while a daily trend flag is on multiplies the total on BTC and ETH with all three flags tried; the pullback re-entry and a G override lose. A candidate until the other symbols confirm it. In the page as two switches, G and Turtle, on by default (user, 2026-12-06). |
| [`atr-short.md`](atr-short.md) | **(2026-12-07) «ATR Bands» short: the mirror, measured alone.** Every rule inverted, entries only while G is closed, built on the reflected price and audited trade by trade. The criterion declared before the run is not passed: BTC +33% and ETH +121% over nine years, but the typical batch with a trade loses, 6 of 15 symbols are positive and the stop closes half the shorts. No funding yet. |
| [`live-bot-okx.md`](live-bot-okx.md) | **(2026-12-07) the live bot on OKX, as a Render background worker: architecture and plan, not built.** At OKX spot fees the backtest halves; the perpetual at leverage 1 beats spot even after funding; post-only makers at the bands, the stop the only taker; a pure strategy step with a parity test, the 10-second cycle that rebuilds its memory from OKX (2026-12-08), the orders each rule becomes, safety, phases to demo and live. Since 2026-12-12: up to three assets and N users, each user a sub-account linked to one asset with its own capital share and leverage, the EEA X-Perp as the instrument, how the state is rebuilt every cycle, a 120 s dead-man switch, Telegram as an optional module with four commands, and the bot as its own small package `bot/` in this repository. |
| [`atr-regimes.md`](atr-regimes.md) | **(2026-12-07) why the short is not the long's mirror, and G as a crossover.** The band rule earns the daily drift it holds through; BTC's bear regime has none in arithmetic terms. No SMA/EMA crossover replaces G, and no short variant passes, the Turtle-only short included. |
| [`atr-ride-exit.md`](atr-ride-exit.md) | **(2026-12-04) «ATR Bands»: after the upper-band sale.** The ride (hold under a trailing stop instead of selling), designed and declared, then set aside by the user. The user's re-entry on a later close above the band, measured on discovery (BTC 2021-2023) only: it fires after half of all exits, two in three re-entries lose, and the best exit adds about +10 points over three years. The outer bands KAMA ± 6·ATR: the breakout entry loses; the crash exit with a disarm until KAMA became the strategy's default stop (on the whole BTC store with G: +286% → +354%, matched-exposure pctl 88.5 → 96.5), with a fixed % as an option that never beats it. |
| [`hourly-rotation.md`](hourly-rotation.md) | **(2026-12-02) specification agreed with the user; module and page view built, lab next.** A cross-sectional rotation on 8 liquid assets, ranked every hour by five technical components, with eligibility filters, a daily regime switch, a k/m buffer, maker execution, and the page view that replaces the current rotation view. Open decisions in §6. |
| [`MAPPA-modello-ai.md`](MAPPA-modello-ai.md) | **a pre-registration**: the success criteria of the AI-model work, declared *before* the measurements. It is here on purpose, to check the target was not moved after seeing it — and it moved twice. It is not a specification to execute. |

## Rules

- documentation is written **in English**, always, including new documents and edited lines;
- whatever is decided goes **in that piece's document**, not just in the commit message;
- `git log` remains the densest source on the *why* of every choice: the messages are long on purpose;
- measurements come with their numbers and with the command that reproduces them, otherwise they are
  not verifiable;
- a negative result is written up the way a positive one is. Half of these documents close a road,
  and that is what stops it being reopened for the third time.
