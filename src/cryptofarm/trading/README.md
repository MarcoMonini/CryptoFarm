# `trading/` — the page, the strategies, the accounting

Everything that goes from candles to trades, plus the Streamlit page that shows it and the bot that
places real orders. The dependencies form a DAG and **there is no re-export facade**: whoever needs a
strategy imports it from the module that holds it.

```
market_data ─┐
indicators ──┼→ strategies ────┐
indicators_extra                ├→ simulator (the page)
mtf → voters → confluence ─────┤
strategies_ls → pnl ───────────┘
config, panels, tuned_defaults → simulator
                                  rotation, portfolio (the other two questions)
```

## The files

| file | lines | what it is for |
|---|---|---|
| `hourly_rotation.py` | 780 | the hourly rotation (2026-12-02): 8 liquid assets ranked every hour on five technical components, eligibility, a daily regime, a k/m buffer, maker execution. Pure, no Streamlit (`.claude/docs/hourly-rotation.md`) |
| `rotation_view.py` | 868 | the page's *Hourly rotation* view: last hours or a date range, sidebar with every parameter, summary, capital vs references, positions timeline, last-hour ranking, one candlestick chart per asset with every buy and sell, trades table |
| `config.py` | 344 | the widgets' starting values and the menu lists. No logic |
| `market_data.py` | 401 | point downloads from Binance for the page (the public REST, not the dumps), one symbol or a whole universe, last hours or between dates |
| `indicators.py` | 214 | the classic indicators, plus the numpy ATR/EMA core |
| `indicators_extra.py` | 199 | ADX, Donchian, Bollinger/Keltner, StochRSI, OBV/MFI, Ichimoku, behind a cache |
| `strategies.py` | 1,178 | from candles with indicators to `(buy_signals, sell_signals)` — long only |
| `strategies_ls.py` | 537 | from candles to **position changes** `(when, price, +1\|0\|-1)` — long, flat, short |
| `pnl.py` | 562 | from signals to trades: commissions, maker fills, leverage, carry cost, windowed benchmark, and `batch_estesi`, the batches of the standard comparison |
| `mtf.py` | 87 | the alignment between intervals: it reads the **closed** long bar, never the current one |
| `voters.py` | 217 | from position changes to a vote per bar, with memory and decay |
| `confluence.py` | 1444 | the confluence strategy: seven voters on four planes (an eighth, `modello`, out of the default), dynamic threshold |
| `portfolio.py` | 308 | one capital across several assets: it opens on the first that speaks |
| `rotation.py` | 214 | cross-sectional rotation: it chooses *which* asset, not *when* |
| `panels.py` | 1,550 | the registry: which strategy uses which indicators, which parameters, how they are drawn |
| `tuned_defaults.py` | 61 | **generated** by `scripts/tune_defaults.py`: measured starting values, per interval |
| `simulator.py` | 960 | the Streamlit page, two views, plus the batch backtest reached from «ATR Bands» |
| `live_bot.py` | 472 | the headless bot that places real orders |
| `decomposer.py` | 1,667 | a second Streamlit page, from TradingVision: what one pair's candles look like, before any model |
| `candle_features.py` | 313 | TradingVision's 29 candidate columns, copied unchanged: the decomposer's indicator section reads them |
| `zones.py` | 262 | the twenty zones of `reports/zones_study.html`, the twenty of `scripts/zones_scan.py`, and the measurement that reads one |
| `project_features.py` | 127 | this project's own indicators (stochastic, StochRSI, MFI, OBV, Bollinger, Donchian, squeeze, ATR bands, Ichimoku, EMA crossovers) as 13 columns in `candle_features`' contract |
| `zone_signals.py` | 202 | the report's Top 10 zones as signals: tail edges from the pair's 2017-2020 store history, which candles fire. The simulator's «Zone Signals» marks them |
| `swing_structure.py` | 395 | the close's swing hierarchy with no window, every pivot dated from its live confirmation, and Wyckoff's last point of support on it as position changes: the simulator's «Swing Structure (Wyckoff LPS)» |
| `trade_book.py` | 398 | every «ATR Bands» trade with the bars it lived through: the signal layer, the baseline trace (with the bear-market gate), and one row per trade with ATR₀, the bands at entry and MAE/MFE in ATR₀ units (`atr-bands-exits.md`) |
| `batch_backtest.py` | 997 | «ATR Bands» against buy & hold in 3- and 6-month calendar batches over the local store, each extended until its open trade closes, with and without the gate G; long or **short** (every rule mirrored on the reflected price, entries only while G is closed, the passive short as the batch benchmark); save, read back, Markdown report. No Streamlit, no network (`.claude/docs/batch-backtest.md`) |
| `batch_view.py` | 1175 | the page view of the batch backtest, opened from «ATR Bands»: local store or a saved run, the summary as large numbers, heatmaps of every batch, excess bars, the whole run, each batch on its candles with KAMA, bands, stop level, trades by exit reason, G and Turtle strips, small multiples, what G blocks, tables; the variant without G behind a switch, off; a «Side» selector for the short, with the passive short as benchmark |
| `exit_conditions.py` | 473 | the eleven candidate defensive exits and the bear-market gate (the close against its mean, or a crossover of two means), as a registry a bench can sweep. Three order kinds, each with its own fee: market at the next open, stop below, limit above |

## The functions

**`config.py`** — the `Param` class and the constants: `STRATEGIES`, `INTERVALS`, `AI_STRATEGY`,
`CONFLUENCE_STRATEGY`, `ROTATION_MODES`, the voters' `CONF_*`, the indicator windows, and
`SWING_TARGET_TEMPO` — the temporal smoothing the page draws the swing label with. That last one is a
**copied literal** of `ml/labeling.TIME_WEIGHT`, because this module imports nothing by design; a
test pins the two together, and without it the page would draw one label while the model trains on
another.

**`market_data.py`** — `get_market_data`, `get_market_data_between_dates`, `download_market_data`,
`interval_to_minutes` (handles `"1d"` since 2026-12-02; it returned 0 and the page's daily interval
failed), `LimiteRichieste` (raised at the first Binance refusal for request weight, so a batch stops
and nothing failed is cached), `get_universe_data` and `get_universe_data_between` (several symbols, last hours or between
two dates, their own caches of 4 entries, errors per symbol instead
of silence) and `solo_chiuse`, which drops the candle still forming: the REST returns it last, and
deciding on it is deciding on a close that will change.

**`indicators.py`** — `add_technical_indicator`, `latest_bands`, `calculate_latest_indicators`.
`_atr_ema` replicates `ta` 0.11's formulas in numpy line by line and is what makes
`simulate_candles` forty times faster: **if it is changed, it must be reverified against `ta`**,
because a silent divergence here moves every signal.

**`indicators_extra.py`** — `ExtraCache`: it computes one family of indicators at a time and
keeps it, so a panel asking for three does not recompute the candles three times. And `atr_ta`,
`ta`'s ATR returning NaN on a series shorter than its window instead of raising `IndexError` from
its seed: every ATR the page reads goes through it, and `ExtraCache.adx` (two windows) and
`keltner` (the ATR's window) carry the same guard (`tests/test_short_history.py`).

**`strategies.py`** — `simulate_candles` (the engine) and thirteen strategies:
`buy_sell_limits_simulation`, `buy_sell_limits_close_simulation`,
`close_rsi_buy_sell_limits_simulation`, `atr_buy_sell_simulation`, `close_atr_buy_sell_simulation`,
`close_ema_crossover_simulation`, `close_bullish_ema_simulation`, `tp_sl_simulation`,
`green_candles_simulation`, `supertrend_simulation`, `trend_zone_simulation`, `ai_model_simulation`,
`open_close_ema_simulation`, plus the helpers `bullish_condition`, `bearish_condition`,
`identify_trend_zones`, `get_green_red_percentage`, `corpo_medio`.
**`atr_buy_sell_simulation` («ATR Bands») takes two daily filters since 2026-12-06**, one boolean per
bar each: `ingresso` (G, entries admitted) and `tieni` (the Turtle hold, no sale at the upper band).
`None` is the plain rule; the page computes them in `simulator.filtri_atr`.

**`atr_buy_sell_simulation` («ATR Bands») has three executions since 2026-12-03** and no stop loss or
PSAR any more. Before, it recorded its trades at `Lower_Band[i]`/`Upper_Band[i]`, which are computed
with the bar's close and so did not exist while the price was at them. `"chiusura"` fills
at the close of the bar whose low (high) reached the band; `"banda"` recomputes the band inside the
bar with the running price as the close (`_LiveBands`, `ta`'s KAMA and Wilder ATR one step at a
time, checked against the frame) and fills where the price meets it; `"precedente"` rests a limit
order at the previous closed bar's bands, known in full at the open, and fills at that level or at
the open on a gap — **the default since 2026-12-04**, on the page and in the function, because it is
the order a bot can place (the golden master and the sweep name `"chiusura"`, which they pinned and
measured). The page picks one with the «Execution» selector. How far the live band follows the
price is about `ATR_MULTIPLIER / ATR_WINDOW` plus KAMA's share (one ATR of drop moves the band by 0.52
ATR at KAMA 100 / ATR 6 / ×3, by 0.12 at KAMA 100 / ATR 30 / ×3): a long KAMA window alone does not make
the recomputation negligible. The page asks
`add_technical_indicator(..., con_psar=False)`: no menu entry reads the PSAR now.
**The menu reaches eight of them.** `open_close_ema_simulation` («Open/Close EMA», 2026-12-01) is the
signal the defective «Trend Zones» measured before August 2026 — the EMA of the close above the EMA
of the open, i.e. the mean candle body (`corpo_medio`) is green — with up to three lengths voting
(`.claude/docs/open-close-ema.md`). Of the five left out, four **exited by being measured**
(`.claude/docs/ricerca-quant-ml.md` §2) and `buy_sell_limits_simulation` is broken: it reads `MACD`,
which stays commented out in `add_technical_indicator`, so it raises `KeyError` as soon as it is
called. `close_rsi_buy_sell_limits_simulation` has instead **come back**, because the reason that
excluded it holds at 15 minutes and not at daily scale: a strategy excluded on one interval is not
excluded on all of them.

**`strategies_ls.py`** — `donchian_breakout`, `squeeze_breakout`, `trend_pullback`,
`ichimoku_trend`, `band_reversion_gated`, `atr_band_bounce`, `trend_zone`. The menu's first three
entries come from here (Ichimoku Trend, Squeeze Breakout, Donchian Breakout); `trend_pullback` and
`band_reversion_gated` are among the seven that exited by being measured.

**`pnl.py`** — `simulate_trading_with_commisions` and
`simulate_trading_with_commisions_multiple_buy` for the long-only signals, `simulate_positions` for
the position changes (leverage and carry cost included), `drawdown` and `annualised` to read the
outcome. **`FEE_PERCENT = 0.02`** is the project's commission base per side (Binance USD-M futures
maker, decided 2026-12-01); `config.FEE_PERCENT` is its literal copy. `maker_fills` rewrites
alternating signals as limit orders — an entry fills only on a later bar that trades through it,
missed entries drop with their exit, unfilled exits go to market at `TAKER_FEE_PERCENT` — because the
maker fee without a fill model assumes the taker's certain execution. `finestre_contro_buy_hold`,
`sintesi_contro_buy_hold` and `calmar` compare with buy & hold window by window instead of over one
period decided by its start date. **`batch_estesi`** is the project's standard version of that
(2026-12-04): calendar batches anchored on 1 January (3 months = quarters, 6 = halves,
`etichetta_batch` names them), each **extended until the trade open at its end closes**, for one or
several variants at once, so variants compared side by side share their dates.
It unpacks the signals with `[:2]`: any strategy can add elements after the two the engine uses, and
that is how the confluence makes the explanation travel with the signal.

**`hourly_rotation.py`** — `UNIVERSO_PREDEFINITO` (BTC, ETH, SOL, XRP, BNB, ADA, LINK, UNI),
`CANDIDATI`, `ESCLUSI`, `MASSIMO_ASSET`, `simboli`, `valida_universo`; `Parametri`; the component
registry `COMPONENTI` with `registra`, `pesi`, `rsi`; `componenti`, `ranghi_percentili`, `punteggio`,
`classifica`, `idoneita`, `regime`; `decidi` (one bar's rules, pure); `simula` (the hourly loop with
shared capital in `k` slots and the maker fill rule); `ruota` (the whole pipeline); `riferimenti`,
`statistiche`. Every decision at bar t reads closed bars up to t, and the daily regime only once its
bar has closed.

**`mtf.py`** — just `align_to_lower`. It is the point where a multi-timeframe strategy cheats, and
the defence is to shift the long plane's state by a whole period before reading it.

**`voters.py`** — `held_state`, `decayed_vote`.

**`confluence.py`** — `piani`, `ore_richieste`, `scala_fuori_misura`, `Par`, `Votante`, `registra`,
`selezione`, `votanti_predefiniti`, `Confluenza`, `valori_del_votante`, `stati_dei_votanti`,
`evaluate`. Adding a voter is `registra(Votante(...))` and from there families, weights, panels and
the bench's grid adapt by themselves; the only list to keep aligned by hand is the *Voters* panel's
traces in `panels.INDICATORI`, and a test notices.
`Confluenza.perche_non_entra()` exists because **zero trades is not a result, it is a question**.

**`portfolio.py`** — `Portafoglio`, `simulate_shared_capital`, `simulate_slots`, `curva_capitale`.
It always reports the opportunities missed while the capital was committed, and the concentration:
above 0.9 the basket is fiction.

**`rotation.py`** — `load_universe`, `backtest`, `benchmarks`. It reads the local store and **does
not use the network**: in production, where there is no persistent disk, it says so instead of
attempting fifteen downloads. The reference to beat is the equal-weight universe, not BTC.

**`panels.py`** — the types `Traccia`, `Indicatore`, `Strategia` and the query functions:
`indicatori_di`, `parametri_di`, `pannelli_di`, `pannelli_degli`, `gruppi_di`, `ancora_di`,
`valori_misurati`, `valori_del_piano`, `valori_predefiniti`, `confluenza_di`,
`diagnosi_confluenza`. The map is **verified by hand**: a static scan of the columns read is not
enough, because at least one strategy takes the moving averages with a variable slice that syntax
tree analysis does not see.

**`simulator.py`** — `available_strategies`, `trading_analysis` (*Single asset* view),
`modello_di_sessione`, `modelli_dingresso`. The *Hourly rotation* view is `rotation_view.pagina`.

**`rotation_view.py`** — `Finestra` (the period shown: last hours, or From/To dates — added so a long
bear market, where the regime keeps everything in cash, can still be looked at in a past period),
`Richiesta` and `richiesta_di` (what was downloaded: assets, quote, source, period — never the
strategy's parameters), `barra_laterale` (with the «FETCH CANDLES» button: the only thing that downloads) (every widget, keys prefixed `hr_`; starting values read from
`hourly_rotation.Parametri`, the only place they are written), `carica` (exchange by default, local
store on request; always `riscaldamento(p)` extra hours and BTC as the reference), `figura_capitale`,
`figura_posizioni` (the timeline of positions held, which replaced the unreadable ranking heatmap),
`classifica_attuale` (the last hour's ranking with each component's rank), `figura_candele`, `tabella_operazioni`, `riepilogo`, `pagina`. Replaced the weekly
rotation view on 2026-12-02; `rotation.py` stays for the measurements in `ricerca-quant-ml.md`.

**`decomposer.py`** — `streamlit run src/cryptofarm/trading/decomposer.py`. Reads the local store
through `klines.load_klines(..., clip=False)` and downloads nothing. Sections: the candles and the
same candles from zero, each colour's mean body over N candles in a third chart on the same time axis (`side_means`), the close's
turns marked on request by persistence or swing level
(`persistence`, `swing_levels`, no window), the histogram with, under it, each level's legs of the swing hierarchy — how many, their mean size in % and mean length in candles (`level_legs`) — the autocorrelation, and two heatmaps of the
mean change N candles after the close — banded by body in σ, and in deciles by any of the 27
columns of `candle_features` and `project_features` that held in at least one study (`COLUMNS`; the fifteen
that did not, RSI and TSI among them, are `DROPPED`). *What is left of the leg*: TradingVision's pivots
(`pivots`, its `data.pivots.find_pivots`) at windows 6, 12, 24 and 48, and one histogram per window of the legs
between them (`legs_of`) or of what each candle had left to its next pivot (`to_pivot`), long and short folded
together, on two buttons. *Pivots of a size*: the legs whose change falls in a slice, 1% to 1.2% by
default, up and down apart, and where every indicator stands on the pivot they start on: the share of the
slice's pivots in each decile over every candle (`decile_codes`, `excess`), marked where it is beyond 3 standard
errors of every candle's or every same-kind pivot's share, and one indicator decile by decile over the 96 candles
before the pivot (`excess_figure`). Last, *The zones of the study*: pick one of
`zones.ALL_ZONES` — the report's twenty and the twenty `scripts/zones_scan.py` found among this project's
indicators, in one list by family — and get a 2 × 3 grid of small heatmaps (BTC and ETH × discovery, confirm, recent), every 2017-2020 quantile
band against every N, the zone's cell outlined, with its numbers and its trades against the fee
underneath. On this store they match the report's table to the third digit. Its numbers were measured in TradingVision; the study they led to is
[`reports/zones_study.html`](../../../reports/zones_study.html). Both `_selfcheck`s run in
`tests/test_decomposer.py`. It is independent of `simulator.py` and of `ml/features.py`.

**`batch_backtest.py`** — `Configurazione` (symbol, interval, dates, batch lengths, execution, the
frozen baseline KAMA 96 / ATR 32 × 3, G's mean and reference, G as a crossover (`gate_veloce`, `gate_tipo`), entries only in the Turtle (`solo_in_turtle`), fee override, control size, warm-up),
`carica_dati` (the asset and G's daily reference from the store, whole history), `esegui` (indicators
once over the whole history; the run starts on the first bar where every indicator, G's mean
included, exists; both variants' trade books; per-bar equity; the shared extended batches; one row per
length × variant × batch, and the summary), `percentile_quando` (the matched-exposure control),
`salva` / `carica` / `elenca_run` (a folder per run: `meta.json`, `summary.csv`, `batches.csv`,
`trades.csv`, `curves.parquet`, `report.md`), `tabella_sintesi`, `tabella_batch`, `rapporto`,
`markdown`. The `atr` rows carry what G blocks: the strategy's own trades opened while G was closed,
and their compounded net.

**`batch_view.py`** — `pagina` (sidebar, run button, session result, save), `mostra`, and the figures:
`figura_heatmap` (year × period, one panel per variant, five metrics), `figura_eccessi`,
`figura_intera`, `figura_batch` (candles, levels, exits by reason, capital, G / Turtle / position
strips), `figura_tutti`, `figura_g`; `trade_del_batch` and the large-number blocks `riepilogo` and
`_metriche_batch`. It reads the store only, never the
exchange, and its computation is cached with `ttl`/`max_entries` like every widget-keyed cache here.

**`trade_book.py`** — `riferimenti` (F's columns as numpy arrays), `segnali` (the per-bar entry/exit
conditions and fills for the three executions, plus `prossima_uscita`, the first target bar from here
in one reverse scan), `traccia` (the baseline sequence of trades, with `regime` as the gate G),
`costruisci` (F + S + T), `Gamba` (one stretch of being long: entry bar, price, ATR₀, last bar),
`classi` and `soglia_grandi` (winners / small losers / large losers, the worst 10% by the user's
decision). No parquet cache and no per-bar table: the frame builds in 0.7 s over nine years and a
condition is written on a leg, so neither would guard anything. The parity test against
`strategies.atr_buy_sell_simulation` is what keeps the trace honest.

**`exit_conditions.py`** — `Condizione` (name, grid, `valuta`, order kind, `livello`), `c1`…`c9b`,
`CONDIZIONI` and `PER_NOME` (45 cells), `Contesto` (the multiplier and the derived series — the
efficiency ratio and KAMA's slope, cached per window), `prima_accensione` (the first firing bar and
the fill its order kind implies, inside the window where it is still *earlier* than the upper band),
and `gate_orso` — the bear-market gate, read on the last **closed** daily bar through
`mtf.align_to_lower`. `turtle_giornaliero` (the Turtle flag on daily closes, on at the 20-day high, off at
the 10-day low) and `bandiera_turtle` (that flag read the same way as the gate) are the Turtle trend
hold of «ATR Bands» (`.claude/docs/atr-trend-capture.md`). `hourly_rotation.regime` could not be reused: it adds the daily bar's duration
to an index it assumes is hourly, which on 15m bars reads a daily bar an hour before it closes.

**`swing_structure.py`** — `turns`, `hierarchy`, `climb` (every level of every pivot dated from the bar it
became final on; rerun on every prefix it revises nothing), `structure`, `lps`, `signals`, `posizioni` (the rule
as `(when, price, +1|0|-1)` for `pnl.simulate_positions`), `pivots_of` (the chart's markers), `trades`, `holds`, `shifted` and `control` (the random control at matched
exposure).
`python -m cryptofarm.trading.swing_structure` prices the rule over the store at 15m and 1h, 2018-2022 against
2023-2026; the numbers are in the module docstring. The default cell, 15m level 4, is one candidate out of 192
measured, not a result; `--control` puts it at the 98th / 94th percentile against the same holds placed at
random. Tested in `tests/test_swing_structure.py` and, as a page, in `tests/test_simulator_page.py`.

**`live_bot.py`** — `fetch_initial_candles`, `run_socket_with_reconnect`, `add_technical_indicator`,
`get_asset_balance`, `adjust_quantity`, `place_order`, `proceed_buy`, `proceed_sell`,
`print_user_and_wallet_info`. **It places real orders**, it wants `API_KEY`/`API_SECRET`, and it is
not a compose service on purpose: it starts the `while True` loop at import, with no `main()` and no
signal handling. Before containerising it, that refactor is needed.

## Three things that are not visible from the code

**Per-row reads go through numpy arrays extracted before the loop**, not `df["Col"].iloc[i]`. That is
where most of the speed comes from (the whole simulator: 4295 ms → 125 ms). Keep the style.

**The starting values are central, not optimal.** On the rotation the correlation between in-sample
and out-of-sample return is −0.69: looking for the in-sample maximum transfers worse than picking a
configuration at random. Whoever changes the defaults to "the ones that return most in the chart" is
making exactly the measured mistake.

**Below the hour, no measurement in this project has ever found anything that beats passive
holding.** The 15m defaults are the best *among those tried*, not good.

## Documents

[`backtest-strategie.md`](../../../.claude/docs/backtest-strategie.md) ·
[`strategie-nuove.md`](../../../.claude/docs/strategie-nuove.md) ·
[`strategia-confluenza.md`](../../../.claude/docs/strategia-confluenza.md) ·
[`ricerca-quant-ml.md`](../../../.claude/docs/ricerca-quant-ml.md)
