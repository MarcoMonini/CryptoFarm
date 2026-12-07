# The live bot: «ATR Bands» long on OKX, spot or perpetual, as a Render background worker (2026-12-07)

The user's brief: put «ATR Bands» long (spot, ATR + G + Turtle + the 6-ATR stop, the rules of
`HANDOFF.md` and `atr-trend-capture.md`) into a bot that runs 24/7. The broker is **OKX**, not
Binance. The host is a **Render background worker**. Orders go through OKX's API.

This is the architecture and the work plan. **Nothing in it is built yet.** Facts about OKX and
Render were checked on 2026-12-07 and are marked where they still need confirming on the account.

## 1. What exists, and why it is replaced rather than adapted

`trading/live_bot.py` is a Binance bot for a different strategy (RSI + SMA + ATR conditions). It
starts its `while True` loop at import and has no `main()` and no signal handling. That is why
CLAUDE.md keeps it out of compose. Nothing in it carries over: not the exchange, not the strategy,
not the loop. The new bot is a new module. The old file is deleted when the new one trades.

## 2. Before writing code: the numbers at OKX's costs

The backtests use Binance USD-M futures fees: 0.02% maker, 0.05% taker. OKX **spot** at the Regular
tier is **0.08% maker and 0.10% taker** (OKX notice on fee groups, effective 2026-08-14; confirm the
live rate on the account's fee page). That is four times the maker fee the strategy was measured with.

The batch backtest re-run at those fees (BTCUSDT and ETHUSDT 15m, whole store, ATR + G + Turtle + stop):

| | today's fees | OKX spot fees |
|---|---|---|
| BTC total | +2,892%, DD 53.0% | **+1,446%**, DD 55.3% |
| BTC median excess over buy & hold, 6-month batches | −0.8 pt | **−4.1 pt** |
| ETH total | +8,124%, DD 53.0% | **+4,154%**, DD 54.8% |
| ETH median excess, 6-month batches | +2.4 pt | **−3.3 pt** |

At spot fees the strategy halves, and its typical 6-month batch falls behind buy & hold on both assets.

### 2.1 Every OKX fee option (checked 2026-12-07)

| route | maker | taker | source |
|---|---|---|---|
| spot, Regular tier | 0.080% | 0.100% | OKX notice, fee groups (2026-08-14) |
| **USDT perpetual, Regular tier** | **0.020%** | **0.050%** | OKX notice, same family |
| perpetual, VIP 1 | ~0.016% | ~0.045% | third-party tables only, thresholds disputed |
| perpetual, VIP 7-9 | negative (a rebate) | ~0.02% | OKX's own tables; volumes far beyond this bot |
| OKB holding discount | | | third-party only, figures conflict; not counted |

At the base tier OKX's perpetual fees are the same as Binance USD-M (0.02% / 0.05%), and a little
cheaper in taker than Bybit (~0.055%) and Bitget (~0.06%). **OKX is among the cheapest, not uniquely the
cheapest.** VIP tiers need 30-day volume or assets this bot will not have. The lever that matters is
**spot vs perpetual**, not the tier.

### 2.2 The perpetual at leverage 1, with funding

A perpetual long pays funding every 8 hours (OKX's BTC-USDT-SWAP), at the rate of that moment times
the position's value. Binance's USD-M funding history is in the store (`data/positioning.py`, from
2021-01). OKX's rate is not the same but moves with it, so it is the proxy. Over **2021-01 → 2026-08**
(the funding history's span), ATR + G + Turtle + stop, 15m, compounded:

| | BTC | ETH | median of 15 symbols |
|---|---|---|---|
| perpetual fees, no funding | +291% | +1,998% | +415% |
| **perpetual fees + funding** | **+174%** | **+1,694%** | **+339%** |
| perpetual VIP 1 fees + funding | +183% | +1,751% | +352% |
| spot fees (no funding on spot) | +160% | +1,280% | +246% |
| funding paid, summed | 38% of capital | 17% | 19% |

The long sits in the market 32% of the time and still pays a third of BTC's gross to funding: it is long
exactly in the rising stretches, which is when funding is highest. **Even so, the perpetual with funding
beats spot on all 15 symbols** over this window. VIP 1 adds a few points. On BTC the two routes are
close (+174% against +160%); on the median symbol the perpetual is a third better.

Leverage 1 on an isolated-margin long puts liquidation near zero.

## 3. The shape of the bot

```
      at each 15m close: compute, then re-place the orders that rest through the next bar
  OKX REST ──► candles (asset 15m, BTC 1D UTC) ──► strategy step ──► orders ──► OKX REST
                                                   (pure, tested)      │
                         balances, open orders ◄───────────────────────┘ reconcile
  logs + alerts (Render logs, Telegram)
```

### 3.1 The strategy step: one function, shared with the backtest

The core is a **pure function**: `passo(stato, barra, filtri) -> (stato, azioni)`.
- `stato` holds whether the strategy is in position, whether the stop is armed, and the entry bar.
- `barra` is the last closed 15m candle with its KAMA, ATR and bands.
- `filtri` are G and the Turtle for that bar.
- `azioni` are "rest a buy at X", "rest a sell at Y", "sell at market now", or nothing.

It is `trade_book.traccia_difesa` turned inside out, one bar at a time. It is the only place the rules
live in the bot.

The test that makes it trustworthy is **parity**: replaying the step bar by bar over the store must
give exactly the trades `trade_book.costruisci` gives, with the same entry bar, exit bar, prices and
reasons. Without that test the bot is a second, untested implementation of the strategy. Writing it
first costs nothing that touches the exchange.

Because the step is deterministic, the bot needs **no saved state**. On every start it downloads
enough history (KAMA 96 and ATR 32 need about 300 bars; G needs 100 days and the Turtle 20) and replays
the step to now. That rebuilds the disarm and every other flag. What the exchange knows (balances,
open orders) overrides what the replay expects, and any difference is logged and alerted. No disk on
Render, nothing to corrupt on a restart.

### 3.2 Market data

- **Candles**: `GET /api/v5/market/candles` (public, no key), `instId=BTC-USDT`, `bar=15m`. Use only
  candles OKX marks as confirmed (`confirm = 1`). The last row is the one still forming. That is the
  same rule as `market_data.solo_chiuse`.
- **G and the Turtle read BTC's daily close in UTC.** OKX's plain `1D` bar closes at UTC+8. The UTC
  daily bar is `1Dutc` (to confirm in the API docs). The wrong one moves every G and Turtle switch by
  eight hours.
- **The source changes.** Every measurement here ran on Binance candles; the bot trades on OKX's. The
  two exchanges' bands differ slightly, so their touches differ too. Phase 2 (§5) measures how much
  before any money moves.
- Polling REST every 15 minutes is enough for a 15m strategy. A websocket adds reconnection logic and
  buys nothing here.

### 3.3 Execution: what each rule becomes as an order

The bot **reads** the market at each 15m close, but the band orders **fill during the bar**, on the
exchange, the moment the price reaches them. That is the backtest's «Previous bar's band» execution: a
limit resting at the band computed at the last close, which fills if the next bar's low (or high)
reaches it. The cycle, at every close (user, 2026-12-07):

1. compute the closed bar's KAMA, ATR, bands and stop level, and read G and the Turtle;
2. if the close is under KAMA − 6·ATR with a position open: cancel the resting orders and **sell at
   market** (the backtest's "next open"), then set the disarm;
3. otherwise **cancel the previous bar's unfilled orders and rest the new ones** at the new bands, as
   **post-only maker** orders. An order that does not fill costs nothing.

| rule | order | fee |
|---|---|---|
| entry: flat, armed, G open | **post-only limit buy** at the new lower band, resting through the next bar. Size: the whole free balance minus a fee margin, rounded down to `lotSz` / `tickSz`, skipped under `minSz` | maker |
| target: in position, Turtle off | **post-only limit sell** of the whole position at the new upper band, resting through the next bar | maker |
| Turtle on | **no sell order resting**: the Turtle does not exit, it only suspends the target. Nothing else changes | — |
| the 6-ATR stop | decided **at the close only**, executed as a **market sell** at once | **taker, the only one** |
| G closed | no new buy order. An open position runs to its target or its stop | — |

**The stop is not a resting stop order, deliberately.** A stop-trigger order resting at
`KAMA − 6·ATR` would fire on a wick inside the bar. That is a different rule, measured and rejected
(`atr-trend-capture.md`: it fires twice as often and its sign depends on the period). The Turtle has no
stop of its own: while it is on, the exit is this same 6-ATR stop.

**What a real book changes** (measured 2026-12-07 on the store):

1. **Maker-only loses almost nothing.** A post-only buy is rejected when the price is already below the
   band at the moment it is placed. In the backtest that is a fill at the bar's open below the band. Over
   2021-2026 that happened on **0-2 entries per symbol** out of 312-413 trades, and on 0-2 target exits.
   Post-only it is.
2. **The queue is the real risk.** The backtest fills on a **touch**: low ≤ band. A real order at the
   band waits behind the orders already there, and is certain to fill only when the price trades
   **through** it. With a fill that needs the price to go past the band by a margin
   (`trade_book.segnali(penetrazione_bp=...)`), ATR + G + Turtle + stop, 15m, whole store:

   | margin | 0 bp | 1 bp | 2 bp | 5 bp | 10 bp |
   |---|---|---|---|---|---|
   | BTC total | +2,892% | +2,725% | +2,502% | +2,249% | +1,335% |
   | ETH total | +8,124% | +7,356% | +6,344% | +5,063% | +3,789% |

   One tick on BTC-USDT is about 0.01 bp, so on BTC a trade-through is a fraction of a basis point and
   the 1-bp row is already conservative. On a thin altcoin the margin is wider. The demo phase (§5)
   measures the real fill rate at the band. This is the number to watch.
3. **Partial fills.** A buy half filled when its bar ends: cancel the rest and hold what was bought.
   The position is always the real balance, never the intended one.

### 3.4 Safety

- **A dedicated sub-account** holding only the bot's capital. The bot cannot touch what is not there.
- **API key with trade permission only, never withdraw.** OKX keys have a key, a secret and a
  passphrase, all three in Render's secret environment variables and nowhere else.
- **No IP binding** (user, 2026-12-07). OKX deletes a trade key with no bound IP only after 14 days of
  **inactivity** (OKX API FAQ), and the bot calls it every 15 minutes, 24/7. The cost is that a leaked
  key works from anywhere: keep withdrawals off and the capital limited to the sub-account. Should it
  ever be needed, the options on Render are dedicated IPs (Pro workspace, about $100 a month) or a
  static-IP proxy.
- **Switches in the environment**: `TRADING_ENABLED` (off means compute and log, no orders),
  `OKX_DEMO` (OKX demo trading: a separate demo key and the `x-simulated-trading: 1` header),
  and a cap on order size.
- **On a restart or deploy** the bot replays and reconciles (§3.1). Resting orders stay on the book,
  where they belong. Render sends SIGTERM before stopping the process: the bot finishes the current
  step and exits, and leaves its orders in place.
- **Deploys are manual** for the worker (`autoDeployTrigger: off`). A push to `main` must not restart a
  bot that is placing orders.

### 3.5 Observability

- One structured log line per bar: the candle, KAMA, the bands, the stop level, G, the Turtle, the
  state, the action, and the order ids. Render keeps the logs. A trade can be rebuilt from the log alone.
- **Alerts** (a Telegram bot is the cheapest) on: a fill, a stop, an order rejected, a difference
  between replay and exchange, no candle for more than two bars, an exception. A heartbeat once a day.
- A daily line comparing the bot's trades with a backtest replay of the same days.

### 3.6 On Render

- **Background worker**, region **frankfurt** (OKX does not serve US residents, and Frankfurt keeps the
  bot next to the existing service). Render has no free background workers. The smallest paid
  instance is listed at about $7 a month (confirm on Render's pricing page). No persistent disk is
  needed with the replay design.
- A new Dockerfile stage `bot`, placed **above** `web`. `web` must stay the last stage (CLAUDE.md,
  *Docker and CI*). It is the `runtime` image with the bot's entry point. A second service in
  `render.yaml`, `type: worker`, with the secrets declared `sync: false`.
- Environment: `OKX_API_KEY`, `OKX_API_SECRET`, `OKX_PASSPHRASE`, `OKX_DEMO`, `TRADING_ENABLED`,
  `BOT_SYMBOL` (default `BTC-USDT`), `BOT_MAX_NOTIONAL`, and the alert token.

### 3.7 The client library

Two choices:
- `ccxt` covers OKX's signing, instrument precision, rate limits and demo mode (`set_sandbox_mode`),
  and keeps the exchange swappable;
- OKX's own `python-okx` follows the v5 API one to one.

Either is one dependency. **ccxt** is the default here, because Binance and OKX already appear in this
project. OKX's v5 order endpoint is limited to about 60 requests per 2 seconds; a bot that sends a few
requests every 15 minutes is far from any limit.

## 4. Open decisions for the user

1. **Spot or the USDT perpetual at leverage 1.** The measurement favours the perpetual even after
   funding (§2.2). Check first that the account can trade perpetuals: EEA accounts are served by a
   separate OKX entity, with its own products and its own API base URL.
2. **Which asset and how much capital.** BTC alone is the measured primary (`BTC-USDT` on spot,
   `BTC-USDT-SWAP` on the perpetual). One asset per worker keeps the bot simple.
3. ~~How to bind the API key's IP~~: decided, no binding (user, 2026-12-07; §3.4).
4. ~~Plain limit or post-only~~: decided, post-only maker on the bands, market only on the stop (user,
   2026-12-07; §3.3).

## 5. The work, in order

| phase | what | done when |
|---|---|---|
| 0 | the decisions of §4 | written in this document |
| 1 | `passo` + the parity test against `trade_book.costruisci` | every trade of the store matches, bar for bar |
| 2 | the batch backtest on **OKX's** candles at OKX's fees, side by side with Binance's | the user has seen the difference and still wants to go on |
| 3 | the exchange adapter and the loop, `TRADING_ENABLED=0`, on Render | a week of logged decisions that match a replay of the same days |
| 4 | OKX demo trading | 2-4 weeks of demo fills compared with the replay: fill rate at the band, taker fills, slippage on stops |
| 5 | live, small capital, sub-account | the user's call, after phase 4 |

Phases 1 and 2 need no key and no money.
