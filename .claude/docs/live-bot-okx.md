# The live bot: «ATR Bands» long, spot, on OKX, as a Render background worker (2026-12-07)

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
That is a decision for the user before any bot is built. Two ways to lower the cost: OKX's VIP tiers
(by 30-day volume or assets), or trading on OKX futures at leverage 1. Futures carry 0.02% / 0.05%
fees but pay funding, which the long side mostly pays in a bull market. Funding was never measured
here.

## 3. The shape of the bot

```
                 every 15 minutes, a few seconds after the candle closes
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

At each close, after the step:

| rule | order on OKX spot |
|---|---|
| entry at the previous bar's lower band | a **limit buy** at the lower band just computed, resting for the next 15 minutes. At the next close, cancel or amend it to the new band. Size: the whole USDT balance minus a fee margin, rounded down to the instrument's `lotSz` and `tickSz`, and skipped under `minSz` |
| target at the upper band (Turtle off) | a **limit sell** of the whole base balance at the upper band, re-placed every bar the same way |
| Turtle on | no sell order resting. The position stays until the stop, or until the Turtle is off and the band is touched |
| stop: a close under KAMA − 6·ATR | cancel the resting orders, then a **market sell** at once (the "next open" of the backtest), and set the disarm |
| G closed | no new buy order. An open position is left alone, as in the backtest |

Three gaps between the backtest's fill model and a real order book. Each needs a decision or a
measurement:

1. **Post-only or plain limit.** When a bar closes below the band it just computed, a buy limit at that
   band is already marketable. `post_only` rejects it (no trade), while a plain `limit` fills at once
   as a taker at about the close. The backtest fills it at the band with the maker fee. **Plain limit**
   keeps the trades the backtest has, at the taker fee on those fills. The bot should log how often it
   happens.
2. **Queue position.** The backtest fills when the low reaches the band. A real order at that price
   waits behind the orders ahead of it. `trade_book.segnali(penetrazione_bp=...)` already measures a
   fill that needs the price to go through by a margin. Run it at 1-3 bp before going live.
3. **Partial fills.** A buy half filled when its bar ends: cancel the rest and hold what was bought.
   Position is always the real balance, never the intended one.

### 3.4 Safety

- **A dedicated sub-account** holding only the bot's capital. The bot cannot touch what is not there.
- **API key with trade permission only, never withdraw.** OKX keys have a key, a secret and a
  passphrase, all three in Render's secret environment variables and nowhere else.
- **IP binding.** OKX deletes a key with trade permission and **no bound IP after 14 days of
  inactivity** (OKX API FAQ). Up to 20 IPs per key. A bot that calls every 15 minutes is never
  inactive, but a bound key is also useless if it leaks. On Render the options are:
  - the region's shared outbound ranges (free, but shared with every Render service in Frankfurt);
  - Render dedicated IPs (Pro workspace, about $100 a month for a set of three);
  - a static-IP proxy (QuotaGuard and similar).
  This is a decision for the user.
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

1. **Spot at 0.08% / 0.10%**, which halves the measured result, or a cheaper route (§2).
2. **Which asset and how much capital.** BTC-USDT alone is the measured primary. One asset per worker
   keeps the bot simple.
3. **How to bind the API key's IP** (§3.4).
4. **Plain limit or post-only** for the entry (§3.3).
5. **The OKX account's API domain.** EEA accounts are served by a separate OKX entity; check which base
   URL the account's API keys belong to.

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
