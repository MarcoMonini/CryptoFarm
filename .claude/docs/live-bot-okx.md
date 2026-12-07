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
  daily bar is `1Dutc` (confirmed in the API docs, §6). The wrong one moves every G and Turtle switch by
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
| the 6-ATR stop | decided **at the close only**, executed as a **reduce-only market sell** at once, re-sent until flat on the perpetual (§6.2) | **taker, the only one** |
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
   funding (§2.2), and the API supports it at leverage 1 (§6.1). What is left to check is the account:
   Futures mode set once on the website, KYC level 2, and for an EEA account the permission to trade
   derivatives.
5. **An emergency stop resting on the exchange**, for the case where the bot is down during a crash
   (§6.5).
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

## 6. What OKX's API documentation says, read against this design (2026-12-07)

The whole v5 reference (https://www.okx.com/docs-v5/en/, and the EEA copy at my.okx.com) was read for
the endpoints this bot touches. The live instrument data was queried from the public API the same day.
The findings, the critical ones first.

### 6.1 The perpetual at leverage 1: possible, with one setting made by hand

- **Leverage 1 is allowed.** `POST /api/v5/account/set-leverage` takes `lever` as a string. The docs
  show `"1"` in their own examples (a cross position, the position builder's default). BTC-USDT-SWAP's
  maximum is 100. Leverage 2 is not needed as a fallback.
- **The account must be in Futures mode.** In Spot mode the only trade mode for SPOT is `cash`, and
  SWAP is not offered. Cross FUTURES/SWAP needs Futures mode (or the two margin modes).
  **The first switch to a mode must be made on the website or app**, not by API (*Account mode*,
  *Set account mode*). Do it once by hand on the bot's sub-account, then check
  `GET /api/v5/account/config` (`acctLv = 2`) at start-up and refuse to trade otherwise.
- **The setting is a cap, not the exposure.** With cross margin, `lever = 1` makes the initial margin
  equal to the notional, so the account cannot open more than its equity. The bot still sizes the
  position itself: `sz = floor(equity / (price × ctVal) / lotSz) × lotSz` contracts. BTC-USDT-SWAP:
  `ctVal = 0.01` BTC, `lotSz = minSz = 0.01` contracts (0.0001 BTC), `tickSz = 0.1`.
- **Net position mode and `reduceOnly` on every sell.** In net mode a sell larger than the position
  opens a short. `reduceOnly = true` on the target and the stop makes that impossible. It is only
  available in Futures and Multi-currency margin mode, which is where the bot is.
- **EEA accounts** use `https://eea.okx.com` for REST and `wss://wseea.okx.com` for WebSocket (demo:
  `wss://wseeapap.okx.com`). `openapi.okx.com` does not work for them. The EEA reference documents the
  SWAP endpoints, so the API itself offers perpetuals there. Whether the account may trade them (an
  appropriateness test, retail limits) is decided in the app, not in the API.
- **KYC level 2** is required to place orders through the API (error 59113).

### 6.2 Orders

| finding | consequence for the bot |
|---|---|
| A post-only order that would take liquidity is **accepted (`sCode = 0`) and then cancelled**, with the reason in `cancelSource`. It is not rejected at placement | the response does not say whether the order is resting. Read its state after placing it |
| Every place / amend / cancel response is **only an acknowledgement**; the result is the order's state (`live`, `partially_filled`, `filled`, `canceled`) | the bot confirms through `GET /api/v5/trade/order` (or the private `orders` WebSocket channel) before it acts on an order |
| `clOrdId`: up to 32 alphanumerics, unique among pending orders | give each order an id built from its bar and role (`b20261207T1415`, `t…`, `s…`). A repeated request after a timeout cannot create a second order |
| Amend changes `newPx` / `newSz`, at most 3 amends in flight per order; whether it keeps queue priority is not stated (a price change normally loses it) | cancel-and-replace or amend makes no difference to priority at a new price. Amend with `cxlOnFail = true` saves a round trip |
| **Price limits** reject a buy above `buyLmt` and a sell below `sellLmt`. BTC-USDT-SWAP today: about ±0.5% of the index (`floatPxLmtPct = 0.005`) | the band orders sit on the passive side (a buy below the price, a sell above it) and are never affected |
| A **market order on a perpetual** is placed at the most aggressive price the price limit allows. It is a limit about 0.5% away, not a sweep | **in a crash the stop can stay partly unfilled** while the price runs past the limit. The bot must check the fill and re-send until the position is flat. On spot a market order sweeps the book, and it is cancelled if the estimated price is more than 5% from the best price |
| `expTime` header on place and amend: a request that arrives late is dropped | set it to a few seconds, so an order delayed by a network problem is never placed on a stale band |
| **Cancel All After** (`POST /api/v5/trade/cancel-all-after`): cancels every pending order if not renewed within 10-120 s | a dead-man switch. Without it, a bot that dies leaves a buy resting, and **a buy that fills while the bot is down has no stop watching it**. With it, the bot renews the timer every minute |

### 6.3 Market data

- `GET /api/v5/market/candles`: the latest **1,440** candles, at most 300 per request, field order
  `[ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]`, `ts` = the candle's **open** in Unix ms. The
  first row is the current, unfinished candle (`confirm = 0`). 1,440 candles at 15m are 15 days, more
  than the ~300 bars the warm-up needs. `history-candles` goes back years, for phase 2.
- **`1D` opens at UTC+8; `1Dutc` at UTC+0.** G and the Turtle must read `1Dutc`.
- The candle endpoints are limited **per IP**: 40 requests per 2 s, and 20 for history. Render's
  outbound IPs are **shared by every service in the region**, so another tenant hitting OKX could use
  up the budget. The bot asks once per 15 minutes; on error 50011 it waits and retries.
- **Funding history is limited to 3 months** (`funding-rate-history`). OKX's funding cannot be
  backtested over years; Binance's stays the proxy (§2.2). The bot logs every funding payment from its
  bills (subtypes 173 and 174), which builds OKX's own record from the first day.
- Funding settles every 8 h on BTC-USDT-SWAP (`fundingTime` → `nextFundingTime`), capped at ±0.375%
  per period.

### 6.4 Plumbing

- **Clock**: a request more than 30 s from server time is rejected (50102). Check the offset against
  `GET /api/v5/public/time` at start and hourly.
- **Rate limits**: placing an order is 60 per 2 s per instrument; positions 10 per 2 s; set-leverage 20
  per 2 s. The bot sends a handful of requests per bar, far below every limit.
- **WebSocket** (only if used): a connection with nothing pushed for 30 s is closed, so send `ping`
  every <30 s. A `notice` event (64008) arrives 60 s before a service upgrade. Port 8443 is retired;
  use 443.
- **Errors to handle**: 50001 (service unavailable, retry), 50011 (rate limit, back off), 50102 (clock),
  51513 (too many amends in flight), 59113 (KYC), 54094 (cool-off: non-reduce-only derivative orders
  refused).
- **Demo trading**: the same REST host with the header `x-simulated-trading: 1`, a separate demo key
  that does not expire, its own WebSocket hosts. Deposits and withdrawals are not available in demo.

### 6.5 What this changes in the design

1. One manual step before anything: the sub-account in **Futures mode**, net position mode, leverage 1,
   then KYC level 2 confirmed. The bot checks all of it at start-up.
2. **Every order is confirmed by its state**, never by the response.
3. **`reduceOnly` on every sell**, so a race can never leave a short.
4. **The stop re-sends until flat** on the perpetual.
5. **A dead-man switch** with Cancel All After, renewed every minute.
6. **A decision for the user**: an emergency stop resting on the exchange. Cancel All After removes
   resting orders when the bot dies, but an open position stays open with nothing watching it. A
   trigger order far below the 6-ATR level (for example 15% under the entry) would only act if the bot
   were down during a crash. It is not part of the measured strategy.
