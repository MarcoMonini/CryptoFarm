# The live bot: «ATR Bands» long on OKX, spot or perpetual, as a Render background worker (2026-12-07)

The user's brief: put «ATR Bands» long (spot, ATR + G + Turtle + the 6-ATR stop, the rules of
`HANDOFF.md` and `atr-trend-capture.md`) into a bot that runs 24/7. The broker is **OKX**, not
Binance. The host is a **Render background worker**. Orders go through OKX's API.

This is the architecture and the work plan. **Nothing in it is built yet.** The same design drawn as
diagrams for a newcomer is `reports/live_bot_architecture.html`; this document stays the source of truth. Facts about OKX and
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

Leverage 1 on an isolated-margin long puts liquidation near zero. Leverage above 1 is a per-user
option, unmeasured, which brings a liquidation price (§3.8).

## 3. The shape of the bot

```
  every 10 seconds, the same cycle (§3.2):
    1. candles   each asset's 15m + BTC 1Dutc, in memory ── stale or holed? reload all
    2. account   balance, position, open orders, orders newer than the last one held
    3. checks    on the data of 1 and 2 ── one fails? stop here, retry next cycle
    4. orders    every cycle: the orders that should rest (§3.3) against those that do; fix the gap
                 at a 15m close also: new bands, and the stop decision
  logs + alerts (Render logs, Telegram)
```

Step 1, the bands and the arm are computed **once per asset** (up to three), G and the Turtle **once**;
steps 2-4 run **once per user**, on the asset it is linked to (§3.8).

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

The bot keeps **no saved state**: what the step needs comes, at every cycle, from the candles and
from the exchange (§3.2).

**How the state is rebuilt every cycle** (user, 2026-12-12):

| piece of state | rebuilt from | shared, per asset or per user |
|---|---|---|
| bands, stop level | the asset's candles in memory | per asset |
| G, Turtle | BTC's daily candles in memory | shared |
| armed / disarmed | the stop rule replayed over the 15m candles in memory. A disarm lasts at most 1.6 days and memory holds 15, so the start of the replay does not matter | per asset |
| flat / long / short and the size | the wallet (`account/positions`, or the asset balance on spot) | per user |
| when the position opened | the position's `cTime` | per user |
| an exit already in this candle | the order history: any sell filled inside the current candle, the bot's or the owner's | per user |

Four rules settle what the bot does after an absence or an odd open:
- **a missed stop is executed late.** In position, and a close under `KAMA − 6·ATR` happened after the
  position opened (`cTime`): sell at market now. That is what the backtest would have done. A manual buy
  made *after* that close is not sold;
- **a missed entry is never recovered.** The band has moved; chasing the price is not the strategy;
- **an exit in this candle blocks a buy until the next one**, whoever made the exit (the bot, the stop,
  the owner);
- **a price already through the band gets no special case.** The backtest fills at the open, a post-only
  that would cross is cancelled; the reconciler re-places it every cycle and it rests as soon as the price
  is back at the band. It happens on 1 of 573 BTC entries and 0 of 295 take profits (ETH: 2 of 573, 2
  of 285; store, ATR + G + Turtle + stop).

Orders rest before they are needed, so a short absence loses nothing: the orders on the book work
without the bot. What an absence costs is set by Cancel All After (§3.4).

### 3.2 The cycle: every 10 seconds, as if it were a start (user, 2026-12-08)

The bot runs one cycle every **10 seconds**, and every cycle behaves like a start. Memory holds the
candles and the order history only so they are not downloaded again: it is a cache, never a source of
truth. If what is in memory is missing, old or has a hole, the cycle rebuilds it. A new start, a bot
that was stuck and a network outage therefore take the same path as a normal cycle.

A cycle costs about six requests. OKX's limits on those endpoints are 10 to 60 requests every 2 seconds,
so a 10-second cadence is far from any of them. The reason for 10 seconds rather than 60: a fill is seen
within 10 seconds, and after each 15m close the orders move to the new bands within 10 seconds instead
of resting for up to a minute at the old ones.

**The cadence is `CYCLE_SECONDS`** (user, 2026-12-12): default **10**, any whole number from 1 to 120,
and anything else falls back to 10 with a line in the log, like `USER<n>_WALLET`. It is set once, so it
is not fenced more tightly. Two things move with it: a fill and a new band are seen within one cycle,
and Cancel All After (120 s, §3.4) is renewed once a cycle, so near 120 a slow cycle lets OKX cancel the
buys, which the next cycle places again.

**Step 1: candles.** Two series, both from the public endpoint `GET /api/v5/market/candles` (no key):

| series | what for | held in memory |
|---|---|---|
| each asset, `bar=15m` (`BTC-USD_UM_XPERP-310404`; up to three, §3.8) | KAMA, ATR, bands, the stop level | the last **1,440** rows, the most this endpoint returns (5 requests of 300) |
| BTC's daily candle in UTC, `instId=BTC-USDT`, `bar=1Dutc` | G and the Turtle | the last **300** rows (1 request) |

- **Normal cycle**: ask each series for its last two rows. The row still forming (`confirm = 0`)
  replaces the forming row in memory, so both the current 15m candle and the current daily candle are
  always up to date, even though the strategy reads the daily one only once it closes. A confirmed row
  newer than the last confirmed one in memory is appended, and the oldest row drops out.
- **Start, stuck bot, or a hole**: if memory is empty, or the last confirmed row in memory is older than
  the previous candle of its series, the series is **reloaded whole**, as at the first start
  (user, 2026-12-08). That is six requests and about a second. There is no second code path that
  downloads only the missing stretch and stitches it in.
- **Only confirmed candles decide** (`confirm = 1`). The forming row is kept for the log and for
  checks, never for a signal. That is the rule of `market_data.solo_chiuse`.
- **`1Dutc`, not `1D`**: OKX's plain `1D` closes at UTC+8 and would move every G and Turtle switch by
  eight hours.

How much history is enough, measured on BTC (2026-12-08): the bands start from a value that is not the
backtest's (the backtest computes them from 2017), and the difference fades with the bars.

| history | lower band vs the backtest's, over 300 random dates |
|---|---|
| 300 bars of 15m | up to **40 bp** off (median 1.4, 95th percentile 11.7) |
| 600 bars | up to 0.52 bp |
| 900 bars | up to 0.008 bp |
| 1,200 bars or more | identical to three decimals of a bp |

The 1,439 confirmed rows the endpoint gives are therefore enough, with a margin. The daily series needs
100 closes for G and **at least 60 for the Turtle**: its flag depends on the last switch, not only on
the 20- and 10-day windows. Started from 30 days it is wrong on 25 days out of 2,966, from 60 never.
300 rows covers both. This replaces the earlier figure of "about 300 bars" for the bands, which was wrong.

**Step 2: account.** Private endpoints, with the key:

| what | endpoint | when |
|---|---|---|
| balance | `GET /api/v5/account/balance` | every cycle |
| position (the perpetual) | `GET /api/v5/account/positions` | every cycle, first and again last: if it moved in between, the account is read anew |
| open orders | `GET /api/v5/trade/orders-pending` | every cycle |
| order history | `GET /api/v5/trade/orders-history-archive` | at start: **the last 3 months** (user, 2026-12-08), OKX's maximum, paged 100 at a time |
| new orders since the last one held | `GET /api/v5/trade/orders-history`, `before=<last ordId in memory>` | every cycle |

On spot there is no position: the asset balance is the position. The history holds completed orders
only; the ones still resting come from `orders-pending`.

**Step 3: checks.** Every check reads the data of steps 1 and 2. **If one fails, the cycle stops here:**
no decision, no order, and the next cycle starts again from step 1. A candle check that fails empties
that series in memory, so the next cycle reloads it whole.

- candles: consecutive confirmed rows are exactly 15 minutes (one day) apart, with no hole;
- candles: the last confirmed 15m row is the candle that closed most recently by the clock, and the last
  confirmed daily row is yesterday's (UTC);
- candles: there are at least 1,200 confirmed 15m rows and 100 daily ones;
- candles: every row has `Low ≤ Open, Close ≤ High` and positive prices;
- account: every open order and every order in the history belongs to the configured instrument;
- account: the request succeeded (`code = "0"`) and the answer is complete, not a page cut short.

The checks between the account and the strategy (is the position the one the strategy expects?) belong
to the next piece, with the step's state.

**Step 4: orders, every cycle** (user, 2026-12-08). The strategy does not act only at the close: its
orders fill during the bar, when the price reaches the last closed bar's band. So every cycle computes
the orders that **should** be resting and compares them with the ones that **are** (§3.3). The first
cycle after a 15m close also moves the bands and decides the stop.

**Why REST and not a websocket**: REST every 10 seconds already sees a fill within 10 seconds. A
websocket adds reconnection and resynchronisation logic and buys nothing a 15m strategy needs.

**The source changes.** Every measurement here ran on Binance candles; the bot trades on OKX's. On BTC's
daily candle that is close to nothing: over 3,219 common days the closes differ by 0.9 bp at the median,
G switches on the same day on all 3,109 days measured, the Turtle on all but 4. The 15m bands differ
slightly, so their touches differ too. Phase 2 (§5) measures how much before any money moves.

### 3.3 Execution: what each rule becomes as an order

The band orders **fill during the bar**, on the exchange, the moment the price reaches them. That is
the backtest's «Previous bar's band» execution: a limit resting at the band computed at the last close,
which fills if the next bar's low (or high) reaches it.

**Every cycle reconciles** (user, 2026-12-08). From the live position (the exchange's), the last closed
bar's bands, G, the Turtle and the disarm, the cycle computes the orders that should be resting (the
table below). It compares them with the open orders: one missing is placed, one at the wrong price or
size is amended, one that should not be there is cancelled. It is the same function on every cycle.
Between two closes the bands do not move, so inside a bar it acts only when something changed:

- **a buy filled** → the sell at the upper band is placed **in that same cycle, inside the bar**, and
  resized as a partial fill grows. The part of the buy still unfilled rests until the close, then is
  cancelled, because from the close on the strategy is in position and wants no buy;
- **the sell filled** → no new buy until the next bar: the backtest never enters on the bar of an exit;
- **an order is missing** (OKX cancelled a post-only that would have crossed, or the bot restarted) →
  it is placed again. A post-only re-sent while the price is already past the band is cancelled again,
  and the cycle keeps trying: that is the 0-2 lost fills per symbol measured below.

**At a 15m close** two more things happen, and only then:

1. the bands move to the new closed bar, so every resting order is amended to its new price;
2. the stop is decided: a close under KAMA − 6·ATR with a position open cancels the resting orders and
   **sells at market** (the backtest's "next open"), then sets the disarm.

An order that does not fill costs nothing.

**One rule differs from the backtest.** The trade book never sells on the bar of the entry; a sell placed
inside that bar can. Measured (ATR + G + Turtle + stop, 15m, whole store): the entry bar also reaches the
upper band with the Turtle off on **8 of 573** BTC trades and **4 of 573** ETH trades. Sold there they
would gross +1.92% on average against the +0.81% the backtest gave them (BTC; ETH +1.91% against
+0.90%). That is an upper bound: on a 15m candle it is unknown whether the high came after the low. The
parity test (§5, phase 1) must list those bars as known differences, and the store's 5-minute candles
can say which came first. **Kept in the bot** (user, 2026-12-08): the backtest cannot assume the take
profit on the entry bar, because it cannot know which extreme came first; a real order that fills there
is a gain.

| rule | order | fee |
|---|---|---|
| entry: flat, armed, G open, no exit in this bar | **post-only limit buy** at the last closed bar's lower band. Size: `USER<n>_WALLET`% of the account's equity × `USER<n>_LEVERAGE`, capped by `USER<n>_MAX_NOTIONAL` and the free margin less a fee margin, rounded down to `lotSz` / `tickSz`, skipped under `minSz` (§3.8) | maker |
| target: in position, Turtle off | **post-only reduce-only limit sell** of the whole position at the last closed bar's upper band, from the cycle that sees the fill | maker |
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
   the 1-bp row is already conservative. On a thin altcoin the margin is wider. The small-capital phase (§5)
   measures the real fill rate at the band. This is the number to watch.
3. **Partial fills.** A buy half filled when its bar ends: cancel the rest and hold what was bought.
   The position is always the real balance, never the intended one.

### 3.4 Safety (user, 2026-12-08)

**Once, on the account** (the user, on OKX's website):
- **a dedicated sub-account** holding only the bot's capital. The bot cannot touch what is not there;
- **an API key with trade permission only, never withdraw.** Key, secret and passphrase live in Render's
  secret environment variables and nowhere else;
- **no IP binding** (user, 2026-12-07). OKX deletes a trade key with no bound IP only after 14 days of
  inactivity (OKX API FAQ), and the bot calls it every 10 seconds. The cost is that a leaked key works
  from anywhere: withdrawals stay off and the capital stays in the sub-account;
- the account in **Futures mode**, net position mode, isolated margin, leverage 1 on the user's
  instrument (§6.1), or the `USER<n>_LEVERAGE` it is configured with (§3.8).

**At every start the bot refuses to trade if any of these fails:**
- the account's configuration read through the API (`GET /api/v5/account/config`, the leverage) is the
  one above;
- the instrument's specification is read from the API, never written in the code: contract value,
  `lotSz`, `minSz`, `tickSz` (`GET /api/v5/public/instruments`);
- the bot's clock is within a few seconds of OKX's (`GET /api/v5/public/time`). OKX rejects a request
  more than 30 seconds off (error 50102).

**Before every order, every cycle.** A check that fails stops that order, not only the cycle:
- **exposure cap**: no order above `USER<n>_MAX_NOTIONAL`, above `USER<n>_WALLET`% of the equity ×
  `USER<n>_LEVERAGE`, or above what the free margin carries at that leverage;
- **lot size**: the size is rounded down to `lotSz`, the price to `tickSz`, and an order under `minSz`
  is not sent;
- **plausible price**: an order more than **5%** from the last price is not sent (a constant in the
  code, user 2026-12-12). It means bands computed on bad data;
- **action cap**: at most **10** orders a minute per user (a constant in the code, user 2026-12-12). The reconciliation re-sends a post-only that OKX cancelled;
  if that ever runs in circles, the bot stops trading and alerts.

**Every cycle, on the account** (step 3 of §3.2):
- **the bot aligns to the wallet** (user, 2026-12-08). The position on the account is the strategy's
  position, whoever made it. A manual buy puts the bot **in position**: from that cycle it manages it
  like its own, with the take profit on the whole position, the Turtle and the 6-ATR stop. A manual sale
  that empties the position puts it **flat**: it looks for a new entry by the strategy's rules, from the
  next bar, as after any exit. A partial manual buy or sale only resizes the take profit. Every bot order
  carries a prefix in its `clOrdId`, so the bot tells its orders from the user's: it amends and cancels
  **only its own** and never touches a manual order resting on the book. A manual order that fills
  changes the wallet, and the next cycle aligns to it. The exposure cap still holds: a manual position
  above `USER<n>_MAX_NOTIONAL` is managed, never added to;
- **a short on the wallet, decided by G** (user, 2026-12-08). On the perpetual, in net mode, a manual sale
  larger than the position opens a short; on spot it cannot happen. The strategy is long only, so G
  decides. **G closed**: the strategy is not trading, so the bot does nothing and the short stays open.
  **G open**: the strategy would be looking for an entry, so the bot closes the short with a reduce-only
  market buy (taker), re-sent until flat as the stop is, and from the next bar it is flat and looks for
  an entry. A short left open while G is closed is closed on the first cycle after G opens. While a short
  is open the bot places no band order, and the take profit, the Turtle and the 6-ATR stop do not apply
  to it. G alone decides: a disarmed stop does not keep a short open;
- **OKX's status** (`GET /api/v5/system/status`, at most one request every 5 seconds, so once a cycle):
  a maintenance or disruption that is `ongoing` on the trading service, or `scheduled` to start within
  the next bar, stops trading for the cycle. OKX reports `maintType` 1 scheduled, 2 unscheduled,
  3 system disruption, and `preOpenBegin`, after which cancelling and post-only orders are allowed again;
- **OKX's answers decide whether an order exists.** A response only says the request was received
  (§6.2): an order counts as placed, amended or cancelled once the bot has read it back in that state.
  Errors split into two kinds: transient (rate limit, timeout, clock) are retried at the next cycle;
  permanent (KYC, insufficient balance, permissions) stop trading and alert.

**When the bot is not there: Cancel All After, on the buys only.** `POST /api/v5/trade/cancel-all-after`
takes a `tag`: it cancels only the orders carrying that tag if the bot does not renew the timer within
10-120 seconds. The buys carry the tag, the take profit does not. If the bot dies, no buy can fill with
nobody to run the stop, and the take profit keeps working on the book. Renewed every cycle.
- **`timeOut` = 120 s, OKX's maximum** (user, 2026-12-12). The user asked for about 5 minutes, to give a
  crashed bot time to come back; the API does not allow more than 120 s;
- **a new instance renews it from its first cycle**, during its 2-minute wait too: renewing places no
  order, so it is safe while two instances overlap. A worker that Render restarts within 120 s of the last
  renewal finds its buys still resting;
- an absence longer than that cancels the buys, and the reconciler places them again on return. What is
  lost is only a fill during the absence, which is the fill the switch exists to prevent.

**One bot at a time.** Render starts the new instance of a worker **before** stopping the old one: during a
deploy the old instance keeps running for about 60 seconds, then gets SIGTERM, then SIGKILL after the
shutdown delay (default 30 seconds, `maxShutdownDelaySeconds`, at most 300) (Render docs, *Deploys*,
checked 2026-12-08). So for about a minute on every deploy two bots would trade the same sub-account.
- **A new instance trades only after 2 minutes**: it runs its cycles (candles, account, checks) but sends
  no order until 120 seconds after start, longer than the 60 + 30 seconds of the old one's life. The
  figure follows Render's defaults: a longer shutdown delay needs a longer wait;
- **on SIGTERM** the bot sends no further order, finishes the cycle and exits. Its orders stay on the book;
- **deploys are manual** for the worker (`autoDeployTrigger: off`): a push to `main` must not restart a bot
  that is placing orders;
- Render's docs do not say whether a restart after a crash can overlap the old process. The 2-minute wait
  covers that case too.

**Switches in the environment**: `TRADING_ENABLED` (off: compute and log, no orders), `USER<n>_MAX_NOTIONAL`.
There is no `OKX_DEMO`: the demo phase was dropped (user, 2026-12-12; §5).

**Not done, decided** (user, 2026-12-08):
- **no emergency stop resting on the exchange.** Cancel All After already removes the buys of a dead
  bot. A resting stop would only act on a position opened before the bot died, during a crash, and that
  is not a fix: the fix is getting the bot back up, which is designed later;
- **no watchdog and no external ping for now.** Render restarts a process that exits, not one that hangs;
  how to detect and restart a hung bot comes back with the restart question.

### 3.5 Observability

- `LOG_LEVEL` (default `INFO`; `DEBUG` for a dry run, `WARNING` for less) sets how much the log says.
- One log line per bar and asset (close, bands, stop level, G, the Turtle) and one per user (position, what
  it wants, equity), then one per order and per fill. Render keeps the logs. A trade can be rebuilt from the
  log alone.
- **The log is read by a person at INFO and by a program at DEBUG** (user, 2026-12-19). The code logs
  `event key=value`; DEBUG prints that line whole, INFO turns it into a short sentence. Icons mark only what
  matters (a fill, a problem, a filter switching), so the routine lines recede. Every sentence, the Telegram
  messages included, is in `bot/okxbot/testi.py`, and a test fails if an event above DEBUG has none.
- **Alerts and commands through Telegram, an optional module** (§3.9) on: a fill, a stop, an order
  rejected, a difference between the strategy and the exchange, no candle for more than two bars, an
  exception. Without it the log is the only record. (A daily heartbeat waits with the watchdog, §3.4.)
- A daily line comparing the bot's trades with a backtest replay of the same days.

### 3.6 On Render

- **Background worker**, region **frankfurt** (OKX does not serve US residents, and Frankfurt keeps the
  bot next to the existing service). Render has no free background workers. The smallest paid
  instance is listed at about $7 a month (confirm on Render's pricing page). No persistent disk is
  needed: every cycle rebuilds its memory from OKX (§3.2).
- **Its own small image, not a stage of the project's Dockerfile** (§3.10, 2026-12-12): `bot/Dockerfile`
  with `bot/` as the build context, so the main Dockerfile and its `web`-last rule are not touched. A
  second service in `render.yaml`, `type: worker`, `dockerfilePath: ./bot/Dockerfile`,
  `dockerContext: ./bot`, with the secrets declared `sync: false`.
- Environment (§3.8): `ASSET1`-`ASSET3`, OKX `instId`s such as `BTC-USD_UM_XPERP-310404`; per user
  `USER<n>_OKX_API_KEY`, `_OKX_SECRET_KEY`, `_OKX_PASSPHRASE`, `_ASSET`, `_MAX_NOTIONAL` and optionally
  `_WALLET` (default 100), `_LEVERAGE` (default 1) and `_TELEGRAM_CHAT_ID`; `TRADING_ENABLED`,
  `CYCLE_SECONDS` (default 10, §3.2), `LOG_LEVEL` (default `INFO`, §3.5); and, only if Telegram is wanted,
  `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (§3.9). `OKX_BASE_URL` (default `https://eea.okx.com`)
  points the client at the host the account belongs to; `bot/.env.example` lists every variable.

### 3.7 The client library

Two choices:
- `ccxt` covers OKX's signing, instrument precision, rate limits and demo mode (`set_sandbox_mode`),
  and keeps the exchange swappable;
- OKX's own `python-okx` follows the v5 API one to one.

Either is one dependency. **ccxt** was the default here, because Binance and OKX already appear in this
project. **Decided with the separate image** (user, 2026-12-12; §3.10): **`python-okx`**, OKX's own
client (0.4.5, updated 2026-11-18). It follows the v5 endpoints one to one, which is what the X-Perp, Cancel
All After and the order history need, and it is light (`httpx`, `requests`, `websockets`, `loguru`). ccxt
carries every exchange it supports and the bot needs one. The client must point at the EEA host the
account belongs to (`my.okx.com` / `eea.okx.com`): to check in phase 3. OKX's v5 order endpoint is limited to about 60 requests per 2 seconds; a bot that sends about
six requests every 10 seconds, few of them orders, is far from any limit.

### 3.8 Up to three assets, N users (user, 2026-12-12)

The bot takes **up to three assets** and **any number of users**. An asset is a market: its candles, its
indicators, its signal, computed once. A user is an OKX sub-account with its own keys: it trades the one
asset it is linked to, with its own state and its own checks. Every user's account is configured as §3.4
describes (its own sub-account, Futures mode, net, isolated, its configured leverage, trade-only key).

```
  ASSET1=BTC-USD_UM_XPERP-310404 ──► dataset: 15m candles, KAMA/ATR/bands, arm, stop ──┐
  ASSET2=ETH-USD_UM_XPERP-310404 ──► dataset                                           ├─ + BTC 1Dutc: G, Turtle
  ASSET3 (unset)                                                                      ─┘   (one series for all)
  USER1_ASSET=ASSET1   USER2_ASSET=ASSET1   USER3_ASSET=ASSET2   ...
```

| shared by everyone | per asset, computed once per cycle | per user |
|---|---|---|
| BTC's `1Dutc` candles, **G and the Turtle** | its 15m candles and their checks | balance, position, open orders, order history (step 2) |
| OKX's status, the clock | its instrument specification (`ctVal`, `lotSz`, `tickSz`, `minSz`) | its checks: account config at start, every answer, its orders' instrument |
| | KAMA, ATR, the bands, the stop level | its gates: exposure cap, lot size, plausible price, action cap |
| | the arm / disarm (a function of its candles alone) | "an exit already in this candle", the position's entry time |
| | the stop decision at a close | the orders: sizing from its own balance, reconcile, read back |
| | | its own `clOrdId` prefix, Cancel All After, alerts tagged with its name |

**G and the Turtle stay BTC's for every asset.** That is how they were measured: on all fifteen symbols
the gate and the trend hold read BTC's daily close, not the symbol's own (`atr-bands-exits.md` §6,
`atr-trend-capture.md` §5). So the BTC daily series is loaded even when no asset is BTC, and it is the
only market data every user depends on.

**The strategy's parameters are the same for every asset** (KAMA 96, ATR 32 × 3, the 6-ATR stop): one
set was measured across the fifteen symbols, and nothing measured a per-asset tuning. No `ASSET1_...`
parameter exists.

**Configuration.** Read once at start; changing it is a redeploy (and the 2-minute wait of §3.4).

| variable | meaning |
|---|---|
| `ASSET1`, `ASSET2`, `ASSET3` | the asset, written as OKX's `instId`, exactly: `BTC-USD_UM_XPERP-310404`. At most three; any may be unset |
| `USER<n>_OKX_API_KEY`, `USER<n>_OKX_SECRET_KEY`, `USER<n>_OKX_PASSPHRASE` | the user's key, in OKX's own three names. `<n>` is any positive integer |
| `USER<n>_ASSET` | `ASSET1`, `ASSET2` or `ASSET3`: the link between the user and a dataset |
| `USER<n>_MAX_NOTIONAL` | the user's exposure cap, in USD (§3.4) |
| `USER<n>_WALLET` | optional: the percentage of the account a trade uses, 1-100; default **100** if unset or invalid (below) |
| `USER<n>_LEVERAGE` | optional: the leverage, a whole number from 1 to the instrument's maximum; default **1** if unset or invalid (below) |
| `USER<n>_TELEGRAM_CHAT_ID` | optional: the chat that receives and commands this user only (§3.9) |

- **Users are found by scanning** the environment for `USER<n>_OKX_API_KEY`, any `<n>`. Gaps are allowed:
  removing `USER2` must not silently drop `USER3`, which a "stop at the first gap" rule would do. A user
  is named `USER<n>` in logs and in Telegram.
- **An asset no user links to is not loaded**: no requests, no dataset.

**Capital and leverage per user** (user, 2026-12-12). Two optional variables say how much of a user's
account one trade uses:

- `USER<n>_WALLET`: the **percentage of the account's capital** a trade uses, a number from 1 to 100.
  **Default 100**, also when the value is not a number or lies outside 1-100;
- `USER<n>_LEVERAGE`: the leverage, a whole number from 1 to the instrument's maximum (OKX's `lever`,
  50 on the BTC X-Perp, 10-20 on many others). **Default 1**, also when the value is not a whole number,
  is under 1, or exceeds the instrument's maximum.

A value that falls back to its default is **said aloud at start**: one log line and, with Telegram, one
message naming the variable, the value read and the value used. It matters most for `WALLET`, where a
typo means the whole account: `5O` instead of `50` trades 100%. `USER<n>_MAX_NOTIONAL` stays the hard cap
above both.

The size of a buy, computed each time it is placed or re-placed (every close, §3.3):

```
equity    = the account's equity in its margin coin (USDC), read this cycle
notional  = min( equity × WALLET / 100 × LEVERAGE ,
                 USER<n>_MAX_NOTIONAL ,
                 free margin × LEVERAGE − a fee margin )
contracts = floor( notional / (band price × ctVal) / lotSz ) × lotSz      skipped under minSz
```

With `WALLET` under 100 the rest of the account stays idle in USDC; the bot holds one position at a time,
so it is not used for a second one. The take profit and the stop always cover the **whole** position,
whatever its size, as for a manual buy (§3.4).

**The leverage on the account is set by hand and checked, never set by the bot**, as leverage 1 was
(§3.4): at start the leverage of the user's instrument, isolated, must equal `USER<n>_LEVERAGE`, or the
user is refused with a message saying which value to set on the website. So a `USER<n>_LEVERAGE` that
falls back to 1 on an account set to 3 refuses the user rather than trading at a size nobody asked for.

**Leverage above 1 has not been measured.** Every number in this project is at leverage 1. At leverage L
each trade's gain and loss are about L times larger on the account, and so are the fees and the funding
paid on it; the drawdowns compound worse than L times. And it brings what leverage 1 does not have, a
**liquidation**: an isolated long is liquidated about `1/L` under its entry, a little sooner because of
the maintenance margin. The 6-ATR stop is decided at a 15m close, so a fall inside one bar can reach the
liquidation price first.


**What makes an asset unusable, and what follows.** At start, and again whenever its series is reloaded,
an asset is checked:
- the `instId` exists in `GET /api/v5/public/instruments` and its `state` is `live`;
- it is a linear contract (FUTURES or SWAP) settled in a USD coin, the kind the sizing and the exposure
  cap in USD assume;
- its 15m series fills the memory: **the 1,439 confirmed candles** of step 1 (the bands are exact from
  1,200). A contract listed less than 15 days ago cannot be initialised; it becomes usable on its own once
  it has the history;
- its candles pass the checks of step 1 every cycle (fresh, no hole).

An asset that fails is **down**: every user linked to it stops trading for as long as it is, with one
alert naming the asset and its users. The users of the other assets are not touched. A user whose
`USER<n>_ASSET` names an unset or down slot does not trade, and says why. While an asset is down its
users place and move nothing: resting orders stay as they are, and Cancel All After (buys only, §3.4)
takes the buys off after 120 s. **The BTC daily series failing stops new entries for every user**, since
G and the Turtle cannot be read; an asset's own failure stops only that asset's users.

**What makes a user unusable.** At start, per user, besides §3.4's account checks:
- **the asset is in the account's own list**, `GET /api/v5/account/instruments` (instruments available to
  this account): an EEA account sees X-Perps, not every market;
- **`USER<n>_LEVERAGE` (1 by default), isolated, on that instrument**, read with the leverage endpoint:
  OKX keeps leverage per instrument, so a sub-account set to 1× on BTC is not set on ETH;
- **the key's crypto filter includes the asset's coin.** OKX documents nothing about it (§4); the first
  far-away test order per asset decides it. A key restricted to BTC will not trade ETH;
- **no position on any other instrument.** One user trades one asset, and the account is dedicated to
  it. This also catches the dangerous change: `USER1_ASSET` moved from `ASSET1` to `ASSET2` while USER1
  holds a BTC position. The bot would then look only at ETH and leave the BTC position with no stop. With
  this check it refuses USER1 and says which position to close by hand;
- **one account, one user.** Two users whose keys reach the same account (the same `uid` in
  `GET /api/v5/account/config`) would fight over the same orders: the second is refused.

A failure is local: a refused user, a rejected key or a permanent error stops that user only.

- **The signal is one per asset; the fills are not.** Two users on the same asset can diverge: one buy
  fills and another's post-only is cancelled, one is flat because its owner sold by hand. Each user
  aligns to its own wallet (§3.4), so a divergence is a state, not an error.
- **Per-asset numbers.** Every price is rounded to the asset's `tickSz` and every size to its `lotSz` in
  contracts of `ctVal`: they differ between assets (BTC 0.1 and 1 contract of 0.0001 BTC; AVAX's lot is
  0.1 contract). Funding differs too, and the bot does not use it.
- **What has been measured.** All fifteen symbols of the store have an X-Perp (BTC, ETH, BNB, SOL, XRP,
  ADA, DOGE, AVAX, LINK, DOT, LTC, TRX, ATOM, NEAR, UNI; listed 2026-12-12). OKX lists about 280
  X-Perps, shares and gold among them: the bot accepts any of them, but **nothing in this project has
  measured the strategy outside the fifteen**.
- **Limits.** Market data is read per IP: one request per asset plus one for BTC's daily each cycle, four
  at most, and five per asset on a full reload. Private endpoints are limited per account, so users do
  not share a budget; a cycle costs about six requests per user. At 10 seconds a few tens of users stay
  far from any limit (not measured beyond the request counts).
- **Order of work.** Assets first, then users, one after the other inside the cycle, not in parallel:
  the number is small and order matters only within a user.

### 3.9 Telegram: an optional module (user, 2026-12-12)

**Optional means the bot does not know it exists.** With `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`
unset, the bot is exactly the one this document describes, and nothing else changes. With them set, a
separate module adds notifications and four commands. The core talks to it through two seams only:
- **events out**: the core emits events (a fill, a stop, an alignment to a manual order, a rejection, a
  failed check, an exception); a notifier receives them. Without Telegram the notifier only logs;
- **requests in**: at the start of each cycle the core reads a per-user set of requests ("paused",
  "flatten"); Telegram is what fills it. Without Telegram it is always empty.

The core never imports the module; the entry point wires it in when the two variables are set.

How it talks to Telegram: the Bot API over HTTPS, with `requests`, no new dependency. Sending is one
`POST https://api.telegram.org/bot<TOKEN>/sendMessage`. Commands are read once per cycle with
`getUpdates` (timeout 0, the offset of the last update read), so a command is seen within 10 seconds.
The worker calls Telegram; nothing calls the worker, so it needs no public address and no webhook.

| command | what it does |
|---|---|
| `/status [user]` | each user's asset, position, resting orders, G, the Turtle, armed or not, the last cycle's time, any failed check, and any asset that is down. Reads only |
| `/pause [user]` | no new buys: the resting buys are cancelled. **An open position stays managed** (take profit, Turtle, stop): a paused bot with a position and no stop would be worse than a running one |
| `/resume [user]` | back to normal from the next cycle |
| `/flat [user] confirm` | cancels the bot's orders, closes the user's whole position at market (reduce-only, re-sent until flat, like the stop) and **pauses** the user, otherwise the next band would buy again. Without `confirm` it only replies with what it would do |

Without a user name (`USER2`) a command applies to every user the chat may command.

Rules:
- **only the configured chats are obeyed.** A message from any other chat is ignored and logged. A
  user may have its own `USER<n>_TELEGRAM_CHAT_ID`; that chat receives and commands only that user,
  `TELEGRAM_CHAT_ID` all of them. **One Telegram bot, one token** (`TELEGRAM_BOT_TOKEN`) serves every
  chat: a token per user would mean one `getUpdates` poll per user and nothing gained;
- **Telegram never stops trading.** Every call has a timeout of a few seconds; a failure is logged and
  the cycle goes on. A cycle never waits for Telegram;
- **no bursts.** Telegram takes about one message a second per chat. A problem repeated every cycle is
  sent once, then again only when it changes or clears. No message carries a key or a full balance;
- **a message is a bold title with an icon and one fact per line** (user, 2026-12-19). The bold is an explicit
  entity, not markup, so no text from outside is interpreted. A market order that fills is told once, with its
  price; before, it was told when sent and again when filled. An order only partly filled at market is told at
  once;
- **a pause lives in memory and does not survive a restart** (the bot keeps no disk, §3.1). Every start
  sends "Bot started: real orders" so a lost pause is visible. A stop that survives restarts is
  `TRADING_ENABLED=0` on Render.

The commands are a security surface: whoever holds the bot token or the phone can pause or flatten,
never withdraw or move funds. The token is a Render secret like the OKX keys.

### 3.10 Where the bot's code lives (user, 2026-12-12)

The concern: a Render build of the whole project is slow. Measured on 2026-12-12, the slow part is not
the repository but the image: the tracked files are 5 MB in 420 files (the `.git` history is 55 MB,
and `.dockerignore` already keeps it out of the context), while the `web` image is about 700 MB because
it carries Streamlit, pandas, pyarrow and the rest. The bot needs `requests` and `numpy`.

**Decided: the same repository, a separate package with its own image** (user, 2026-12-12). It takes the
libraries it needs and nothing else; it never imports `cryptofarm`.

```
bot/
├── pyproject.toml     python-okx, ta (with pandas, numpy); nothing from cryptofarm
├── Dockerfile         python:3.12-slim + the package; context = bot/
├── okxbot/            the core (cycle, passo, reconciler, gates, OKX client)
│   └── telegram.py    the optional module (§3.9)
└── tests/             the bot's own tests, no store needed
tests/test_bot_parity.py   in the project: passo replayed over the store against trade_book.costruisci
```

- **Libraries, not rewrites** (user, 2026-12-12): `ta` for KAMA and ATR, the same library and version
  (0.11) the backtest's indicators come from, which makes parity easier rather than harder; `python-okx`
  for the exchange (§3.7); pandas and numpy come with `ta`. The band arithmetic, the SMA100 and the Turtle
  are a few lines of pandas;
- **what stays out**: Streamlit, Plotly, pyarrow, scikit-learn, scipy, TensorFlow. Installed sizes in this
  project's environment: pandas 70 MB, numpy 31 MB, ta 0.5 MB, the OKX client and its dependencies a few
  MB, against pyarrow 126 MB, scipy 98 MB, Plotly 63 MB, scikit-learn 47 MB and Streamlit 30 MB. The bot's
  image is the slim base plus about 110 MB, against about 700 MB for the page's;
- **fast builds**: a context of a few files; Render's build filter and `autoDeployTrigger: off` keep a
  push to `main` from rebuilding it;
- **no import from `src/cryptofarm` at run time.** The rules are written again in `passo`, which is the
  point of §3.1: one small function the parity test holds to the backtest;
- **parity stays possible**: the project's test suite installs `bot/` and compares it with the
  backtest on the store. That test is why the bot is in this repository: in its own repository the
  bot would be a second implementation of the strategy with nothing to check it against.

A separate repository is the alternative: its own history and CI, and nothing of the research in the
bot's clone. It costs the parity test, which would have to fetch a pinned `cryptofarm` and the store,
or be given up. The build time is the same either way, because it is set by the image.

### 3.11 What was built (2026-12-12)

The bot exists in `bot/` (`bot/README.md` lists its files): everything up to the live money is built and
tested against an in-memory exchange (`bot/tests/fake_okx.py`); nothing is deployed. What the build
decided that the sections above leave open:

- **the action cap** is 10 post-only placements and amends a minute per user. Reduce-only market orders
  (the stop, the short close, `/flat`) and cancels do not count: a stop re-sent during a crash must never
  be what the cap stops. Hitting it stops the user until `/resume` or a restart;
- **the take profit covers the whole position**, resized as a partly filled buy grows it. A resting order
  is compared by its unfilled rest, and an amend asks for the rest plus what already filled, because
  OKX's `newSz` is the order's new total;
- **a missed stop is sold late only if the close under the stop came after the position opened**
  (`cTime`): a buy made by hand after that close is managed, not sold;
- **the daily replay line** compares the arm, G and the Turtle exactly and the bands to 1 bp: the replay's
  memory starts a day later than the one the live close saw, and the KAMA's seed fades slowly when the
  efficiency ratio is low (7e-6 on a pure sine). A wrong formula moves them by percent;
- **on Render** the worker deploys by hand only (`autoDeployTrigger: off`), and every variable is
  `sync: false`, so a Blueprint sync never overwrites the dashboard: `TRADING_ENABLED` unset is the dry
  run, and `USER<n>_MAX_NOTIONAL` has no default at all;
- **OKX's history of the X-Perp starts on 2026-04-01 04:45**, not on the 2026-03-30 listing:
  `scripts/okx_candles.py` downloaded 24,538 15m candles to 2026-12-12 with no hole, and BTC-USDT `1Dutc`
  from 2018-01-11. The funding history served is three months (286 rates from 2026-09-08).

**Security review (2026-12-12).** What is worth stealing or breaking is the sub-accounts' money: the keys
are trade-only (never withdraw), so the attacker's prize is orders, not transfers. The trust boundaries
and what holds each one:

| boundary | threat | what holds it |
|---|---|---|
| environment (Render) | a typo or a hostile value | `USER<n>_MAX_NOTIONAL` must be finite and positive (`inf` was no cap); `OKX_BASE_URL` must be https on `okx.com`, or the default is used and said aloud, so the signed headers cannot go elsewhere; secrets never in a `repr`; every Render variable `sync: false` |
| OKX's answers | malformed numbers, a lost answer | `nan` / `inf` read as missing; every gate fails closed; the exposure cap counts position + every own resting buy + the order; an implausible instrument spec takes the asset down; a placement with no answer is read back by `clOrdId`, and if unreadable the same id is reused, which OKX refuses for a pending order |
| Telegram | a stranger, a replayed command | only configured chat ids (a group id authorises every member); commands older than 2 minutes not obeyed (`getUpdates` replays them at start); strangers get no answer and one INFO line; plain-text replies |
| the log | forged lines, leaked secrets | values escaped (a quote or a newline stays in its field); python-okx's loguru sink removed (its helpers print the passphrase with their default `debug=True`); urllib3 / httpx held at WARNING (urllib3 logs Telegram's token-bearing path); notification errors logged by type only |
| the image | a dependency resolved on build day | `requirements.lock` pins the whole closure, installed with `--no-deps` and checked with `pip check`; `pip-audit` on the lock in CI; non-root user |
| one user or asset | an exception stopping everyone | an unexpected exception costs only its asset or user; an asset that failed leaves no market behind |

Left as they are, knowingly: the base image is a tag, not a digest, and the lock has versions, not hashes
(both need the first CI build); whoever holds the Telegram token or phone can pause and flatten; Render's
logs hold equity and positions at INFO (the logs are private to the account, messages carry no balance).

**The orders on the real account (2026-12-13).** `python -m okxbot.prova` ran its fifteen steps on the BTC
X-Perp with 2 contracts, all passed: every read, a post-only placed far, amended in price and in size, and
cancelled; a post-only over the price accepted and cancelled by OKX; a reduce-only sell refused while flat
(51169, classed as rejected, the sender went on); a Cancel All After left to expire cancelling the tagged
buy; the maker buy filled in 22 s, the maker reduce-only sell, the market sell, a short opened by a maker
sell in 45 s (three post-onlys cancelled as crossing first) and closed at market. Equity 10.7028 → 10.6876
USDC, −0.0152: about 0.012 of fees, the rest price. Two things found on the way and fixed: the X-Perp's
margin coin is the account's settle currency, not the instrument's "USD" (§4), and the balance read is the
trading account's.

**Telegram on the real bot (2026-12-19).** Run locally in dry run on the real account, flat: `/status`,
`/pause`, `/resume`, `/flat`, `/flat confirm` and `/resume` were all received and carried out, each read at
the next cycle, with no refusal from Telegram. Then `okxbot.prova` with real orders, 15 of 15 steps and −0.0125
USDC: the nine messages expected, in order, each with the price and size of its fill, the two maker fills whose
time OKX gives sent 2 and 4 s after it; no "changed by hand". Not seen yet: `/flat confirm` with a position
open. One start-up message hit the 3 s timeout (`ReadTimeout`). **A message that fails is not sent
again**, and since `Allarmi` sends a problem once, an alarm lost that way stays only in the log.

**Two defects in the account reading, found and fixed (2026-12-19)** while checking the fill messages, each
reproduced on the fake exchange before the fix:
- **a buy filled while the account was being read was bought twice.** The position was read flat, the order
  was then gone from the book, and the bot placed a second full-size buy for one cycle (the exposure cap saw
  the same stale position). The position is now read again at the end of the reading;
- **an order that completed after a newer one was never seen.** New orders were those above the newest
  completed `ordId`, so an order the owner placed and cancelled while the bot's buy rested hid the buy's
  fill: the chat said "changed by hand", and a sale hidden that way would not have blocked a buy in the same
  candle. The reading now starts under the oldest order still open at the previous read.

Still open: the batch backtest on OKX's candles (phase 2, `tasks/todo.md` T5), the first build of the
image (by the CI; there is no Docker on the development machine) and the dry week on Render. The one test
order per asset is done for BTC (above); an ETH user would need the same run.

## 4. Open decisions for the user

1. ~~Spot or the USDT perpetual at leverage 1~~: decided by the account, **the X-Perp
   `BTC-USD_UM_XPERP-310404` at leverage 1** (user, 2026-12-12): the EEA account does not offer
   `BTC-USDT-SWAP`. The rest of this item is kept as it was written.
   **Spot or the USDT perpetual at leverage 1.** The measurement favours the perpetual even after
   funding (§2.2), and the API supports it at leverage 1 (§6.1). What is left to check is the account:
   Futures mode set once on the website, KYC level 2, and for an EEA account the permission to trade
   derivatives.
2. ~~Which asset~~: decided, up to three assets per worker and one asset per user (user, 2026-12-12;
   §3.8). ~~How much capital~~: decided, `USER<n>_WALLET` and `USER<n>_LEVERAGE` per user (user, 2026-12-12;
   §3.8).
3. ~~How to bind the API key's IP~~: decided, no binding (user, 2026-12-07; §3.4).
4. ~~Plain limit or post-only~~: decided, post-only maker on the bands, market only on the stop (user,
   2026-12-07; §3.3).
5. ~~An emergency stop resting on the exchange~~: decided, none (user, 2026-12-08; §3.4).
6. ~~One account or several~~: decided, N users on up to three assets (user, 2026-12-12; §3.8).
7. ~~Telegram~~: decided, an optional module with notifications and `/status`, `/pause`, `/resume`,
   `/flat` (user, 2026-12-12; §3.9).
8. ~~Where the code lives~~: decided, `bot/` in this repository with its own image, `ta` and `python-okx`
   as libraries, no import of `cryptofarm` (user, 2026-12-12; §3.10).

**The instrument for an EEA account (found 2026-12-12).** The user's OKX account offers
"BTCUSD UM X-PERP", i.e. `BTC-USD_UM_XPERP-310404`: a FUTURES instrument with `ruleType = xperp`
("perpetual-style futures"), linear, settled in USD (USDC), `ctVal` 0.0001 BTC, `lotSz` 1, `tickSz`
0.1, listed 2026-03-30, expiring 2031-04-04, with funding "at varying intervals depending on trading
pair" and a successor contract at expiry (OKX's EEA expiry-futures agreement). Its 15m candles are
served by the same public endpoint. **The account cannot trade `BTC-USDT-SWAP`** (user, 2026-12-12), so
the bot's instrument is the X-Perp: the sub-account's margin is a USD-equivalent coin (USDC), not USDT,
and in the API key's markets it is **Expiry** (an X-Perp is a FUTURES instrument). **Which coin is the
account's, not the instrument's** (first real run, 2026-12-13): the X-Perp's `settleCcy` reads `"USD"`, which
names the class of USD-margined contracts (USD, USDC, USDG), and the coin is the account's own `settleCcy`
in `GET /api/v5/account/config` (changed on the website or with `set-settle-currency`, refused while USD
contracts hold positions or orders). The bot looked the balance up in "USD" and found nothing; it now reads
it in the account's coin and refuses a user whose setting is not a USD coin. The balance it reads is the
**trading** account's: funds left in the funding account, or held in EUR, do not count. Its funding is paid
every 8 hours: the last 100 payments (from 2026-11-09) average +0.0049% each, i.e. a long pays about
0.015% a day. The daily G and Turtle keep reading `BTC-USDT` `1Dutc`, which the EEA host serves as public
data. And §2.2's funding proxy (Binance's
USDT perpetual) needs checking against it. The fees are 0.02% maker / 0.05% taker, as the user read
them on OKX's page (confirmed 2026-12-12). The design does not change: an X-Perp is ordered,
read and closed through the same endpoints.

**The X-Perp voucher does not fit the bot** (OKX help pages, read 2026-12-12). It is main-account
only ("Participation is restricted to the user's main account only"), isolated margin, at most 5×,
**one position per voucher, opened with the full amount in one action**, capped at 250 USDC, lost to
the extent of a loss, and its profits are withdrawable only after a deposit. The pages say nothing
about API orders. The bot trades sub-accounts, at leverage 1, entering at a band and resizing: none of
that is a single full-amount position. If used, it is used by hand, on the main account, which no bot
key reaches.

## 5. The work, in order

| phase | what | done when |
|---|---|---|
| 0 | the decisions of §4 | written in this document |
| 1 | `passo` + the parity test against `trade_book.costruisci` | every trade of the store matches, bar for bar |
| 2 | the batch backtest on **OKX's** candles at OKX's fees, side by side with Binance's | the user has seen the difference and still wants to go on |
| 3 | the exchange adapter and the loop, `TRADING_ENABLED=0`, on Render | a week of logged decisions that match a replay of the same days |
| 4 | live, small capital, sub-account (no demo phase) | 2-4 weeks of real fills compared with the replay: fill rate at the band, taker fills, slippage on stops |
| 5 | live, normal capital | the user's call, after phase 4 |

Phases 1 and 2 need no key and no money.

**No demo phase** (user, 2026-12-12). OKX demo trading is not used: the bot is verified on the real
account with a small `USER<n>_MAX_NOTIONAL`, after the dry week of phase 3 and one post-only test order per
asset placed, read back and cancelled. The plan is `tasks/plan.md`.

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
| **Cancel All After** (`POST /api/v5/trade/cancel-all-after`): cancels every pending order, or only those carrying its `tag`, if not renewed within 10-120 s (1 request a second) | a dead-man switch. Without it, a bot that dies leaves a buy resting, and **a buy that fills while the bot is down has no stop watching it**. The buys carry the tag and the take profit does not; renewed every cycle (§3.4) |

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
5. **A dead-man switch** with Cancel All After, on the buys only (its `tag`), renewed every cycle (§3.4).
6. ~~An emergency stop resting on the exchange~~: decided against (user, 2026-12-08; §3.4). The answer to
   a dead bot with a position open is restarting the bot, designed later.
