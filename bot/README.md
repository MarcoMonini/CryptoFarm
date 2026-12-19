# bot/ — the live bot on OKX

«ATR Bands» long on OKX X-Perps, as a Render background worker. The design is
`.claude/docs/live-bot-okx.md`; the work plan is `tasks/plan.md` and `tasks/todo.md`.

This is its own package (`okxbot`) with its own image. It never imports `cryptofarm`: the rules are
written again in `okxbot/passo.py`, and `tests/test_bot_parity.py` in the project's suite replays them
over the candle store against the backtest's trade book.

## Running it

```bash
pip install -e ./bot                                   # from the repository root
.venv312/bin/python -m pytest bot/tests                # no store, no network
cp bot/.env.example bot/.env && chmod 600 bot/.env    # once; fill it in (gitignored)
cd bot && ../.venv312/bin/python -m okxbot             # reads ./.env, then the environment
docker build -t okxbot bot && docker run --rm --env-file bot/.env okxbot
```

With `TRADING_ENABLED` unset or `0` it is the **dry run**: candles, account, checks and decisions run
in full, and every order it would send is logged (`would place ...`); nothing reaches the exchange.
A new instance sends nothing for 2 minutes (Render overlaps the old and the new worker on a deploy),
and SIGTERM stops every further order. Resting orders stay on the book; Cancel All After takes the
buys off two minutes after the last cycle that renewed it.

The variables are listed, with their defaults, in `.env.example`. Locally they sit in `bot/.env`, read from
the working directory as literal `KEY=VALUE` lines (no shell: a `$` in a passphrase stays as it is); a
variable set in the real environment wins over the file, and on Render there is no file. A user without `USER<n>_MAX_NOTIONAL`
does not trade; a value that is not valid falls back to its default and is said aloud at start.

### Testing every order on the real account: `python -m okxbot.prova`

While G is closed the strategy places nothing, so the orders cannot be seen working. `okxbot.prova` runs every
call and every kind of order the bot sends, one step at a time, at the smallest size the wallet carries
(temporary and local only: Render's worker runs `python -m okxbot` and never this). The orders go through the
bot's own reconcile, gates, sender and account reader, and each step is checked by reading OKX back:

| step | what | proves |
|---|---|---|
| 0 | clock, status, instrument, account checks, balance, positions, orders, history, funding, candles; Cancel All After disarmed | every read the bot makes |
| 1 | the bot's orders cancelled, a position left open closed at market | starting flat |
| 2 | post-only buy 2% under the price, tag `cfbbuy` | the band buy placed and read back |
| 3 | its price amended to 1.5% under | an amend of the price |
| 4 | its size amended to one contract | an amend of the size |
| 5 | cancelled | a cancel |
| 6 | a post-only buy over the price | OKX accepts and cancels it; nothing fills |
| 7 | a reduce-only sell while flat | OKX refuses it; the sender logs it and goes on |
| 8 | a tagged buy and a 10 s Cancel All After not renewed | the dead-man switch cancels it |
| 9 | maker buy at the touch, moved every 10 s until filled | the entry and the fill |
| 10 | maker reduce-only sell of all but one contract | the take profit |
| 11 | market reduce-only sell of the rest | the stop |
| 12 | maker sell at the touch that opens a short | a manual short, which the bot adopts |
| 13 | market reduce-only buy that closes it | closing a short while G is open |
| 14 | flat, nothing of the bot's left, equity before and after | the account is as it was, less fees |

```bash
cd bot && ../.venv312/bin/python -m okxbot.prova        # TRADING_ENABLED off: step 0 only, nothing written
cd bot && TRADING_ENABLED=1 ../.venv312/bin/python -m okxbot.prova   # about 5 minutes, a few cents of fees
```

Stop the bot first: two processes on one account fight over the orders, and OKX's `system/status` allows one
call in 5 s per IP. It pauses 15 s between steps, stops at the first that fails, and whatever happens (a failed
step, Ctrl-C, the IDE's stop button) it ends by cancelling its own orders and closing any position at market.

With Telegram configured the chat gets **the bot's own messages**: fills, stop and covers go through the same
code the bot uses. A full run sends seven, in this order:

| step | title of the message |
|---|---|
| start | 🧪 Order test started |
| 9 | 🟢 Bought at the lower band |
| 10 | 💰 Take profit |
| 11 | 🛑 Stop |
| 12 | 🧪 Test short opened |
| 13 | 🔄 Short closed |
| end | ✅ Order test passed |

Steps 2-8 fill nothing and send nothing. A position left open at the start, or one split over several orders,
adds its own. Commands are not read during the test.

## Security

The keys are trade-only: an attacker's prize is orders, never transfers. The review of 2026-12-12 and what
holds each trust boundary (environment, OKX's answers, Telegram, the log, the image) are in
`.claude/docs/live-bot-okx.md` §3.11. In short: every order gate fails closed and the cap counts the whole
long side; a lost answer cannot become two orders; `OKX_BASE_URL` must be https on `okx.com`; Telegram obeys
only configured chats and no command older than 2 minutes; log values are escaped and no secret reaches a
line; the image installs `requirements.lock` exactly and CI audits it.

## Files

| file | what it holds |
|---|---|
| `pyproject.toml` | the package: `ta` 0.11 (the backtest's indicators), `python-okx`, `pandas`, `numpy`, `requests` |
| `requirements.lock` | every package of the image at its exact version, the transitive ones included |
| `Dockerfile`, `.dockerignore` | `python:3.12-slim`, the lock installed exactly and `pip check`, a non-root user |
| `.env.example` | every variable the bot reads |
| `okxbot/indicatori.py` | KAMA, ATR, the bands, the stop level, G and the Turtle, equal to the backtest's |
| `okxbot/passo.py` | the strategy step: the only place the rules live |
| `okxbot/replay.py` | `passo` replayed over candles with the fills simulated on them |
| `okxbot/registro.py` | the log: three levels; short sentences at INFO, every field as `key=value` at DEBUG |
| `okxbot/testi.py` | every sentence a person reads: the log's INFO lines and the Telegram messages |
| `okxbot/config.py` | the environment read once at start: assets, users, fallbacks |
| `okxbot/okx.py` | the OKX v5 client: every answer checked, every error classified (transient, permanent, rejected) |
| `okxbot/candele.py` | the 15m and `1Dutc` series in memory, reloaded whole when stale or holed |
| `okxbot/conto.py` | one user's account every cycle: balance, position, open orders, order history |
| `okxbot/avvio.py` | the start-up checks that take an asset down or refuse a user |
| `okxbot/ordini.py` | the orders that should rest, the diff against the resting ones, the gates before each order |
| `okxbot/invio.py` | sending one user's orders, each read back; the action cap |
| `okxbot/eventi.py` | the seam for a notifier, and alarms sent once until they change or clear |
| `okxbot/ciclo.py` | the bot: the cycle, assets, users, `/status`, the daily replay line |
| `okxbot/telegram.py` | optional: notifications and `/status` `/pause` `/resume` `/flat`; loaded only by `__main__` |
| `okxbot/__main__.py` | `python -m okxbot`: the environment, Telegram if configured, SIGTERM |
| `okxbot/prova.py` | `python -m okxbot.prova`: every order and call on the real account, one step at a time |
| `tests/` | the bot's own tests, against `tests/fake_okx.py`, an in-memory exchange |

## Reading the log

```
2026-12-19 16:30:06  BTC          close 47150.6 · bands 46446.8 - 47485.5 · stop 45927.4 · G closed · Turtle off
2026-12-19 16:30:06  USER1        flat, G closed · equity 10.69 USDC
2026-12-19 16:42:03  USER1        lower-band buy 2 @ 47145.3 placed #09
2026-12-19 16:42:15  USER1        lower-band buy moved 47145.3 -> 47153.7 #09
2026-12-19 16:42:38  USER1     🟢 BOUGHT 2 @ 47168.6 (lower-band buy) · now long 2 #09
2026-12-19 16:40:22  USER1     ⚠️ WARNING OKX refused the take profit: ... (51169)
```

Times are UTC. The source is one word: `BOT`, an asset's coin, a user, `TELEGRAM`, `TEST` (`okxbot.prova`).
**An icon marks what matters**: a fill (🟢 buy, 💰 take profit, 🛑 stop, 🔄 short closed, 🏁 closed on request,
✋ by hand), a problem (⚠️) and its end (✅), G or the Turtle switching, a start and a stop. `#09` is the counter
that ends the order's `clOrdId`: it follows one order from line to line.

`LOG_LEVEL` picks how much it says (`okxbot/registro.py` has the full list):

- **WARNING** — only what needs a person: a refused user, an asset down, BTC's daily series unreadable,
  a blocked or rejected order, the action cap, a fallback, an exception, Telegram not answering;
- **INFO** (default) — what the bot does: per 15m close one line per asset and one per user; every order
  placed, moved, cancelled or simulated; every fill; every switch of G, the Turtle or the arm; the daily
  check against the backtest and the funding payments;
- **DEBUG** — every field of every event, as `event key=value`, with milliseconds and full order ids: the
  requests and their timing, the candles loaded, the account snapshot, the desired orders against the
  resting ones even when nothing changes, each Telegram message sent. Use it to investigate; a line reads
  back with `registro.leggi_kv`.
