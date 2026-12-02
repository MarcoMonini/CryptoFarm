# Hourly rotation — specification (draft, 2026-12-02)

**Status: specification approved 2026-12-02 with the changes in §6. Steps 2 and 3 done: the module
`trading/hourly_rotation.py` (23 tests) and the page view `trading/rotation_view.py` (2 AppTest tests). Next: the
lab of §4.** Agreed with the user on 2026-12-02 in three
steps: (1) specify every aspect of the strategy, (2) implement its base functions in their own
module, (3) rebuild the page view that shows it. A model comes later; for now the assets are ranked
with technical indicators. This document is step 1 and is to be approved before step 2 starts.

## 0. Why a new strategy

The existing rotation (`trading/rotation.py`, `ricerca-quant-ml.md` §2.5) ranks five majors by their
raw return over 20 daily bars and rebalances weekly. Two objections from the user, both accepted:

- **too slow**: a weekly decision on daily bars cannot react to anything that happens within days;
- **a raw past return is a weak reason to expect a future one**. The literature has both momentum
  (weeks) and reversal (hours to days) in crypto, and this project never measured which one holds
  here: the slow rotation's "89% of configurations profitable out of sample" lacks the control
  with random selection, so it may be the universe rising and nothing else.

The new strategy ranks a small, liquid universe **every hour** on a composite of technical
indicators, holds the top few, and stays out in bear markets. What it keeps from the measured past:
equal weights by default (estimated weights are a selection, and selection transfers badly here:
ρ = −0.69), cash rather than the "least bad" asset, one regime switch for the whole portfolio.

## 1. The strategy

### 1.1 Universe

- **Default, 8 assets**: BTC, ETH, SOL, XRP, BNB, ADA, LINK, UNI (USDT pairs, the store's quote).
- **Candidates the user can add** (sidebar, up to **10** in total): AVAX, DOT, LTC, TRX, NEAR, ATOM.
- **Excluded by rule, not by choice in the sidebar**: meme coins (DOGE is in the store and is not
  offered). The user's criterion: only the most liquid and most watched assets.
- An asset with no candle yet at a bar (listed later) is simply not eligible at that bar. Nothing is
  filled with zeros.
- **Known bias, to be written next to every result**: the universe is chosen today among the
  survivors. SOL did ×44 in 2021-2023 and any rule that holds it "finds" it.

### 1.2 Clock and timing

- Base interval **1 hour**. Every decision is taken at the **close of bar t** with data up to and
  including bar t, and executed from bar t+1 (§1.7). Nothing reads bar t+1 to decide at t.
- The regime (§1.5) uses **daily** bars: at hour t it reads the last **closed** daily bar, through
  `mtf.align_to_lower`, the project's only defence against multi-timeframe look-ahead.

### 1.3 The score: five technical components, ranked across assets

Every hour each component gives one raw number per asset. Raw numbers are not comparable across
components, so each one is turned into a **cross-sectional percentile rank** in [0, 1] at that hour
(1 = best of the universe), and the score is the **weighted mean of the ranks** of the enabled
components. Ranking first makes the score scale-free and robust to one asset's outlier.

| # | component | raw value at bar t (closed bars only) | default params | why it might help |
|---|---|---|---|---|
| C1 | **Risk-adjusted trend** | mean over horizons h ∈ {6, 24, 72} h of `ret(h) / (vol_1h · √h)`, where `vol_1h` is the std of hourly log returns over 72 h | horizons 6/24/72, vol window 72 | a move per unit of the asset's own noise: 3% on BTC and 3% on AVAX are not the same news |
| C2 | **Strength against BTC** | 24 h change of the ratio `asset / BTC` (0 for BTC itself) | window 24 | what the asset does beyond the market: the slow rotation mostly ranked by beta |
| C3 | **Trend structure** | `(close − EMA50) / ATR14`, counted only if `EMA20 > EMA50`, else the value itself is kept negative; capped at ±4 | EMA 20/50, ATR 14 | a trend that already has a shape, not one spike |
| C4 | **Volume confirmation** | signed relative volume over 6 h: `Σ(volume · sign(close − open)) / median 7-day volume of 6-h blocks` | window 6, baseline 168 | a rise with participation rather than on thin volume |
| C5 | **Over-extension (penalty)** | `−max(0, RSI14 − 70)` | RSI 14, threshold 70 | short horizons tend to give back the steepest spikes: the reversal side of the debate |

- **Default weights: all equal (1)**. The sidebar can switch any component off or change its weight;
  weights are **not** optimised by any code in this project (ρ = −0.69).
- C1 and C5 pull in opposite directions on purpose: momentum and short-term reversal are the two
  readings of "it went up", and the measurement (§4) is what decides which deserves weight.
- All indicators come from `indicators_extra.ExtraCache` (ATR, EMA, ADX, Bollinger, Donchian, RSI is
  added there if missing) so the page, the strategy and the lab compute them in one place.

### 1.4 Eligibility: absolute filters before the relative rank

Ranking says who is best; it does not say anyone is good. An asset can be bought only if, at bar t:

- `close > EMA50` (1 h) — it is in an up-trend on its own, not just the least bad;
- C1 > 0 — its risk-adjusted trend is positive;
- it has at least the warm-up history every enabled component needs.

An asset that is not eligible is never bought, and if held it is sold (§1.6). This is the hourly
equivalent of the slow rotation's "negative strength goes to cash".

### 1.5 Regime filter: no trading in bear markets

- **Default**: BTC's last closed **daily** close above its **100-day SMA**. Below it, the portfolio
  closes every position and opens none.
- **Optional, off by default**: breadth — at least 50% of the universe above its own 50-day EMA on
  the last closed daily bar. When on, both conditions must hold.
- It is one switch for the whole portfolio, on purpose: in crypto correlations go to one on the way
  down, and picking the best of eight falling assets protects from nothing.
- Measured caution: on the slow rotation the BTC 50-day switch lowered the drawdown but also the
  out-of-sample return of the top-10 configurations (+79% with, +126% without). The 100-day window is
  a different, slower switch and is not measured yet.

### 1.6 Selection and holding rules (evaluated every hour)

Parameters: `k` held slots (default **3**), `m` exit rank (default **5**, m ≥ k), `min_hold` hours
(**off by default**: a checkbox on the page, 3 h when switched on — the user was not convinced by a
forced minimum hold), `stop_atr` (default **0** = off).

1. If the regime is off: exit everything, enter nothing.
2. **Exits** (reason recorded on the trade):
   - `rank` — the asset's rank is worse than `m` (buffer: between k+1 and m it stays held), and, when
     the minimum hold is switched on, it has been held at least `min_hold` hours;
   - `ineligible` — it fails §1.4 (applies even before `min_hold`: it is a risk rule, not an opinion);
   - `regime` — §1.5;
   - `stop` — if `stop_atr > 0`, the close falls below `max close since entry − stop_atr · ATR14`,
     with the ATR of the bar before (the trailing-stop look-ahead already met once in this project).
3. **Entries**: free slots are filled with the best-ranked eligible assets not already held, in rank
   order, as long as their rank is ≤ k.
4. One asset occupies at most one slot. No short side (outside the mandate, measured at a loss).

The buffer (`m > k`) and `min_hold` are the structural levers against turnover: at 0.04% a round trip
a slot swapped every hour pays ~350% a year in fees, swapped once a day ~15%.

### 1.7 Sizing, execution, costs

- **Sizing**: at entry a slot gets `min(cash, equity / k)` at the fill price. Empty slots stay in cash.
  No re-weighting of held positions while they are held (no extra turnover).
- **Execution**: two modes, chosen in the sidebar:
  - `maker` (default) — limit order at the close of bar t, through `pnl.maker_fills`: an entry fills
    only if bar t+1 trades through the price, otherwise the slot stays empty and the asset can be
    re-evaluated at the next hour; an unfilled exit goes to market at the taker fee;
  - `taker` — market at the close of bar t, 0.05% per side.
- **Fee**: `pnl.FEE_PERCENT` (0.02% maker) and `pnl.TAKER_FEE_PERCENT` (0.05%), the project's base.

### 1.8 What is reported

Per trade: asset, entry time and price, quantity, exit time and price, gross %, fees, net P&L, exit
reason, rank and score at entry, hours held.

Per run:

| group | metrics |
|---|---|
| result | total return, net P&L, CAGR (if ≥ 6 months), max drawdown, Calmar |
| activity | trades, trades per day, average hours held, exposure % (time with ≥ 1 slot used), average slots used, turnover, fees paid, maker fill rate |
| quality | win rate, average net per trade, payoff ratio |
| against references | equal-weight universe held (same assets, same window) and BTC held: total, and **by windows** (`pnl.finestre_contro_buy_hold`: weekly and monthly on the page) with up/down capture |

The equal-weight universe is the benchmark that counts: it carries the same survivorship bias, so
the comparison isolates what the ranking adds.

## 2. The module: `trading/hourly_rotation.py`

Pure functions, no Streamlit, numpy arrays inside loops (the project's style). Proposed public API:

| name | what it does |
|---|---|
| `UNIVERSO_PREDEFINITO`, `CANDIDATI`, `ESCLUSI`, `MASSIMO_ASSET = 10` | the universe rules of §1.1 |
| `Parametri` (frozen dataclass) | every parameter of §1.3-1.7 with its default; one object for page, lab and tests. Weights are fields (`peso_*`), zero switches a component off |
| `Componente` (dataclass) + `COMPONENTI` registry | name, label, parameters, `calcola(candles, cache, p) -> np.ndarray`, sign; adding a component is one registration, the sidebar adapts (the confluence's pattern) |
| `componenti(candele: dict[str, DataFrame], p) -> dict[str, DataFrame]` | raw values, index = hours, columns = assets |
| `punteggio(componenti, p) -> DataFrame` | cross-sectional percentile ranks, weighted mean; NaN where an asset is not ranked |
| `idoneita(candele, componenti, p) -> DataFrame[bool]` | §1.4 |
| `regime(giornaliere, indice_1h, p) -> Series[bool]` | §1.5, through `mtf.align_to_lower`, evaluated at the decision time (open + 1 h), so the daily bar that closes at midnight is usable at the close of the 23:00 bar and not before |
| `decidi(held_hours, rank, eligible, regime_on, stop_hit, p) -> (exits, entries)` | §1.6 for one bar, pure and price-free: who exits with which reason, who enters in rank order |
| `simula(candele, punteggio, rango, idoneita, regime, p) -> Esito` | §1.7: the hourly loop. Decisions and execution are coupled — a maker entry that does not fill leaves its slot empty, and the next hour's decision must know it — so `simula` calls `decidi` bar by bar instead of consuming precomputed signals. Shared capital in `k` slots, the `maker_fills` rule (patience 1, through), fees; `Esito` holds `operazioni`, `equity`, `slot_usati`, the score, rank, eligibility and regime frames, and the fill counts |
| `statistiche(esito) -> dict` and `riferimenti(candele) -> dict` | §1.8 |
| `ruota(candele, giornaliere, p) -> Esito` | the whole pipeline in one call, for the page and the lab |

Data loaders stay **outside** the module, so the module never touches the network:

- `market_data.get_universe_data(symbols, interval, hours)` — new, Binance REST, `@st.cache_data`
  with its **own** `ttl=300, max_entries=4` (the single-asset loader keeps `max_entries=8`; sharing it
  would evict the main page's candles eight at a time). 30 days of 1 h are one request per asset.
- the local store (`klines.load_klines(symbol, "1h")`, derived from 5 m) for long histories and the lab.
- daily bars for the regime come from the same two sources with `interval="1d"` and at least
  `sma_window + 5` bars, independent of the hours shown.

The slow `rotation.py` and `scripts/cross_section.py` **stay as they are**: they reproduce the numbers
in `ricerca-quant-ml.md`. Only the page view is replaced.

## 3. The page: the «Hourly rotation» view

It replaces the current *Cross-asset rotation* view (`simulator.rotation_page`), which reads only
the local store, shows one equity chart and a list of holdings, and is empty in production. The view
code moves to `trading/rotation_view.py` (`simulator.py` is already 948 lines) and `simulator.py`
calls it from the existing switch.

### 3.1 Sidebar

| group | fields |
|---|---|
| **Universe** | multiselect of assets (default the 8, max 10, meme coins not offered); quote currency (USDT default, USDC); data source: *Exchange, recent hours* (default, works in production) or *Local store* (long history, needs `market_data/`); **period**: *Last hours* (default 720 = 30 days) or *Date range* with From/To dates (added 2026-12-02, see §9); wallet |
| **Execution** | fee per leg % (0.02); mode `maker` / `taker` |
| **Portfolio** | assets held `k` (1-5, default 3); exit rank `m` (k-n, default 5); minimum hold hours (3); trailing stop in ATR (0 = off) |
| **Regime** | on/off; BTC daily SMA window (100); breadth filter on/off and threshold (50%) |
| **Score** | one expander per component C1-C5: enabled, weight, its windows and thresholds. Labels in English, keys including the interval as the main page does |
| **Charts** | indicators drawn on the candles (EMA20/EMA50, Donchian, none); show regime shading |

### 3.2 Body, top to bottom

1. **Summary**: metric cards for total return, net P&L, trades, win rate, max drawdown, exposure, fees
   paid; a second row with the equal-weight universe and BTC over the same window, and windows won
   against the universe (weekly). A one-line caption with turnover and maker fill rate.
2. **Equity curve**: strategy against equal-weight universe and BTC, with the regime-off periods
   shaded and the number of slots used as a thin area below.
3. ~~Ranking heatmap~~ — **replaced (2026-12-02)**: unreadable over hundreds of hours, said the user, and
   it was. In its place a **timeline of the positions held** (one row per asset, one bar per holding,
   green closed in profit, red at a loss, grey open; hover with dates, gross, net, exit reason) and the
   **ranking at the last hour** (rank, score, each component's percentile rank, eligible, held). The
   rest of the original item, for the record: assets × hours, colour = rank, the held cells outlined — the one chart that
   explains *why* each trade happened.
4. **One candlestick chart per asset**, in a two-column grid, each with:
   - buy ▲ and sell ▼ markers (green/red, the page's state colours), hover with time, price,
     quantity, exit reason, rank and score at entry;
   - the selected indicators overlaid (blue/orange only over candles, the palette rule);
   - regime-off shading;
   - a title with the asset's net P&L and number of trades.
5. **Trades table**: every trade of §1.8, sortable, newest first, with a CSV download.

Rendering budget: 8 assets × 720 candles is light; at 2,160 hours (90 days) the grid stays under
~20k candles. Above that the page shows the last 2,160 hours of candles and computes on everything.

### 3.3 Degradation

- No network and no store: the view says so and stops, as the current one does.
- An asset missing on the exchange in the chosen quote (e.g. a USDC pair that does not exist): it is
  dropped with a visible warning, never silently.
- Fewer than `k + 1` assets with data: warning, no run.

## 4. Measurement (after steps 2-3, not part of this plan's implementation)

Declared now so that it cannot be shaped by what the page shows:

- `scripts/hourly_rotation_lab.py` on the local store, 1 h, discovery 2021-2023, confirmation
  2024 → 2026-08-19, forward after;
- **component diagnostic first**: cross-sectional rank IC of each component against the next 1 h,
  4 h and 24 h relative return. This answers "does a past rise say anything?" per horizon and sign;
- **controls**: random selection of `k` eligible assets at the same rebalance times, same buffer,
  same regime (≥ 95th percentile required); equal-weight universe by windows; DSR over the
  configurations tried;
- the default parameters above are **not** to be tuned on the page's charts.

## 5. Tests to write with step 2 and 3

- **no look-ahead**: cutting the candles at an hour inside a day leaves every decision up to that hour
  unchanged, regime included;
- the buffer: rank k+1..m stays held, rank > m exits after `min_hold`; ineligibility exits at once;
- regime off: flat and no entries; regime back on: entries resume at the next hour;
- capital: never more than `k` positions, never more than the equity invested; fees reconcile; equity
  at the end equals cash after the last exit;
- maker never beats taker-free gross on candles where every limit fills (the check that caught the
  fill look-ahead);
- percentile ranks: invariant to scaling a component, ties handled, NaN assets excluded;
- the page with `AppTest`: renders with fake candles via a patched loader, one chart per asset, as many
  markers as trades, and a clean warning with no data.

## 6. Decisions taken with the user (2026-12-02)

1. **Universe**: UNI instead of AVAX in the default 8; AVAX stays among the candidates.
2. **Regime**: BTC's last closed daily close above its **100-day SMA**; breadth optional, off.
3. **Page**: the hourly rotation **replaces** the current rotation view; `rotation.py` and
   `scripts/cross_section.py` stay for the documented measurements.
4. **Starting values**: `k = 3`, `m = 5`, the five components at equal weight; the **minimum hold
   is a checkbox, off by default** (3 h when on).

## 7. Implementation notes (step 2, 2026-12-02)

- **Maker cash timing.** The proceeds of a maker exit decided at bar t arrive during bar t+1, so they
  do not fund entries decided at bar t; a slot opens with `min(cash, equity / k)` and stays empty if
  that is below half of `equity / k`. In taker mode exit proceeds are reinvested at the same close.
- **The last bar.** A maker order decided on the last bar has no bar to execute in: positions stay
  open and are marked to market, reported with reason `open`, instead of inventing an exit.
- **Gaps in a held asset's data** keep its last known close for valuation.
- **RSI** is computed in the module with Wilder's formula (the same as `ta.momentum.RSIIndicator`);
  EMA and ATR come from `ExtraCache`, i.e. from `ta`, like the rest of the project.
- **Tests** (`tests/test_hourly_rotation.py`): universe rules and defaults; percentile ranks invariant
  to scale with missing assets excluded; `decidi` rule by rule (buffer, minimum hold only when on,
  ineligibility exiting inside the minimum hold, regime, entries within k only); the regime reading the
  daily bar only after it closes; **no look-ahead** with a cut inside a day, for five variants (default,
  stop, taker, breadth, minimum hold); capital reconciling to the cent in both execution modes; a bear
  market that never trades; the maker fill bar by bar; the stop level known one bar earlier.

## 8. Implementation notes (step 3, 2026-12-02)

- **The view** is `trading/rotation_view.py`; `simulator.py` calls `rotation_view.pagina` from the
  existing switch, now labelled *Hourly rotation*. The weekly view and its `config.ROTATION_*`
  parameters are gone; `rotation.py` and `scripts/cross_section.py` stay.
- **Data**: exchange by default through `market_data.get_universe_data` (one symbol after another,
  errors collected per symbol and shown), local store on request. The candle still forming is
  dropped (`market_data.solo_chiuse`). `riscaldamento(p)` extra hours are loaded and the window shown
  starts after them, so it is all tradable. BTC is always loaded, traded or not
  (`ruota(..., riferimento=...)`).
- **A defect found on the way**: `market_data.interval_to_minutes("1d")` returned 0, so
  `get_market_data` refused the daily interval the single-asset menu offers. Fixed; the golden
  master's `interval_to_minutes` entry changed from 0 to 1440 and nothing else.
- **Checked rendered, not only tested**: with synthetic candles the page shows the summary, the
  capital chart with regime shading and slots, the positions timeline and the last-hour ranking
  (which replaced the heatmap), eight candlestick
  charts with buy/sell markers and hover (quantity, rank, score, exit reason), and the trades table
  with CSV download. Two layout defects were fixed after looking at it: the legend covering the first
  chart's title, and sidebar selects truncated in two columns.
- **First reading of the synthetic run, not a result**: most exits were `ineligible` (close dipping
  under EMA50 or trend turning non-positive), averaging ~9 h held. If real candles show the same, the
  eligibility exit is the turnover driver and the place for hysteresis — to be decided on the lab,
  not on the chart.

## 9. The date range (2026-12-02, after the merge of PR #14)

Asked by the user right after the view went online: in a bear market that has lasted more than a
year the regime keeps the strategy in cash, so the last hours show **no trade at all** — correctly,
and uselessly for looking at the strategy. The sidebar's *Period* now offers *Last hours* or *Date
range* (two date fields, From and To, inclusive, UTC, default the last 180 days).

- **Loading**: `market_data.get_universe_data_between` (exchange, own cache, `ttl=3600`) or the local
  store sliced by dates. Before *From* the view loads `riscaldamento(p)` hours and the days the regime
  mean needs, so the window starts tradable even in the past; a *To* of today stops at the last closed
  hour, not at tomorrow's midnight (`Finestra.limiti`).
- **Limits**: more than 1,095 days from the exchange is refused with the reason (about nine REST
  requests per asset per year); the local store has no such limit. The candlestick charts show at
  most the last six months of the period (`ORE_GRAFICI`), with a caption saying so; summary, capital,
  positions and trades always cover the whole period.
- **No trades** is now explained: the message gives the share of the window with the regime off.
- Tests: `Finestra` by hours and by dates, the store sliced by dates, and the page in *Date range*
  mode with synthetic candles, including «From» after «To» giving a warning instead of an error.

## 10. Downloads only on «FETCH CANDLES» (2026-12-02)

**A defect that got the user's IP banned by Binance** (code −1003, "way too much request weight").
The view downloaded on every rerun, and the cache key of the download held `riscaldamento(p)`, which
depends on the indicator windows: every change of a parameter was a new key, i.e. nine symbols
downloaded again, and the date fields rerun the page at every click. Fixed the way the single-asset
view already works:

- **a «FETCH CANDLES» button**; the candles live in `st.session_state` and every other widget reruns
  the strategy on them without touching the exchange. A test counts the loader calls: two (hourly and
  daily) on the button, zero after changing k, an indicator window and the breadth filter;
- **the request no longer depends on the strategy's parameters**: a fixed warm-up of
  `ORE_RISCALDAMENTO = 720` hours (222 needed with the defaults; a warning if the windows need more)
  and `GIORNI_REGIME = 310` daily bars (the regime mean's field stops at 300), daily bars for every
  asset so the breadth filter switches on without a download. `Richiesta` (assets, quote, source,
  period) is what was downloaded; when the sidebar differs, the view says so and keeps showing the last
  download until the button is pressed. Deselecting an asset needs no download;
- **a ban stops the batch**: `market_data.LimiteRichieste` is raised at the first refusal (−1003,
  HTTP 418/429) instead of asking the other eight symbols — Binance lengthens a ban at every request
  made during it — and, being an exception, it is not kept by `st.cache_data`, so after the ban a new
  press really downloads. The page shows until when the IP is blocked.
