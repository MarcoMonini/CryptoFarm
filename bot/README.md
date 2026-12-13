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
in full, and every order it would send is logged as `ordine_simulato`; nothing reaches the exchange.
A new instance sends nothing for 2 minutes (Render overlaps the old and the new worker on a deploy),
and SIGTERM stops every further order. Resting orders stay on the book; Cancel All After takes the
buys off two minutes after the last cycle that renewed it.

The variables are listed, with their defaults, in `.env.example`. Locally they sit in `bot/.env`, read from
the working directory as literal `KEY=VALUE` lines (no shell: a `$` in a passphrase stays as it is); a
variable set in the real environment wins over the file, and on Render there is no file. A user without `USER<n>_MAX_NOTIONAL`
does not trade; a value that is not valid falls back to its default and is said aloud at start.

### Testing the order path: `TEST_ORDERS`

While G is closed the strategy places nothing, so the order path cannot be seen working on the real account.
`TEST_ORDERS=1` (temporary, local only, **never on Render**) replaces the strategy with one action per start,
decided at the first read of the wallet and sent through the same reconcile, gates and sender:

- **flat** → a post-only buy one tick under the last price, sized like the band buy (all the equity, the
  cap, the free margin), moved to the price every cycle until something fills. It exercises the post-only
  placement, the read-back, the amend, Cancel All After and the fill;
- **long** → the whole position sold at market, reduce-only, re-sent until flat: the stop's path.

Then it wants nothing: a filled buy has no target and no stop until the mode is switched off. It still waits
the 2 minutes after a start, and with `TRADING_ENABLED` off it only logs `ordine_simulato`. Each step is an
INFO `prova_stato` line.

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
| `okxbot/registro.py` | the log: three levels, one `key=value` line per event, readable back |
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
| `tests/` | the bot's own tests, against `tests/fake_okx.py`, an in-memory exchange |

## Reading the log

`LOG_LEVEL` picks how much it says (`okxbot/registro.py` has the full list):

- **WARNING** — only what needs a person: a refused user, an asset down, BTC's daily series unreadable,
  a blocked or rejected order, a permanent error, the action cap, a fallback, an exception;
- **INFO** (default) — what the bot does: one `barra` line per 15m close per asset (candle, KAMA, bands,
  stop level, G, Turtle, arm, and what it would do flat and in position), one `utente_barra` line per user
  (equity, position, state, the orders it wants), every order placed, amended, cancelled or simulated,
  every fill (`eseguito`, the bot's or by hand), every switch of G, the Turtle or the arm, the daily
  `replay_giornaliero` / `replay_utente` lines and the funding payments;
- **DEBUG** — every cycle in full: each request with its timing, the account snapshot, the desired orders
  against the resting ones even when nothing changes.

Loggers are named by what they speak for: `okxbot.ciclo`, `okxbot.asset.<instId>`,
`okxbot.utente.USER<n>`, `okxbot.okx`, `okxbot.telegram`. A line reads back with `registro.leggi_kv`.
