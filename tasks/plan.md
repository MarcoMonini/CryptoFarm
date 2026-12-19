# Implementation Plan: the live bot on OKX («ATR Bands» long, Render worker)

The specification is `.claude/docs/live-bot-okx.md` (2026-12-07, last decisions 2026-12-12). This plan
does not repeat it: every task points at the section it implements. When the two disagree, the
specification wins and this plan is corrected.

Tasks are in `tasks/todo.md`, one entry per task with acceptance criteria and verification.

## Overview

A new package `bot/` (its own `pyproject.toml`, its own slim image, never importing `cryptofarm`) that
runs «ATR Bands» long — ATR 32 × 3 on KAMA 96, the gate G, the Turtle hold, the 6-ATR stop with its
disarm — on OKX X-Perps for up to three assets and N users (sub-accounts), as a Render background worker
that runs one stateless cycle every `CYCLE_SECONDS` (default 10). The rules live in one pure function,
`passo`, held to the backtest by a parity test that replays it over the candle store against
`trade_book.costruisci`. The work follows §5: parity → OKX candles → dry run → **live with small
capital** → normal capital. Phases 1 and 2 need no key and no money.

**No demo phase** (user, 2026-12-12). OKX demo trading is not used: the first orders go to the real
account with a small `USER<n>_MAX_NOTIONAL`, and that is where the bot is verified. The risk this moves
onto real money is covered by the dry week first, a far-away test order per asset, and a cap small
enough that a defect costs little (see Risks).

## Architecture decisions (already taken in the specification)

- **One pure step, one parity test** (§3.1). `passo(stato, barra, filtri) -> (stato, azioni)` is the only
  place the rules live in the bot. `tests/test_bot_parity.py`, in the project's suite, replays it over the
  store and must reproduce `trade_book.costruisci` trade for trade. Built first, before anything touches
  the exchange.
- **Indicators from `ta` 0.11**, the same library and version as `trading/indicators.add_technical_indicator`
  (`KAMAIndicator`, `AverageTrueRange`). G and the Turtle are rewritten in a few lines of pandas from
  `exit_conditions.gate_orso` / `turtle_giornaliero`, read at each 15m bar's **open** on the last closed
  daily bar (the alignment rule of `mtf.align_to_lower`).
- **No saved state** (§3.1, §3.2). Every cycle behaves like a start: candles are a cache, the wallet and
  the order history are the truth. The four absence rules of §3.1 are part of the desired-orders function.
- **Reconcile every cycle** (§3.3). "Orders that should rest" minus "orders that rest" → place / amend /
  cancel. Bands and the stop move only at a 15m close. Post-only makers at the bands, a reduce-only market
  order for the stop (re-sent until flat), never a resting stop-trigger.
- **Orders exist only once read back** (§3.4, §6.2). Every place / amend / cancel is confirmed by the
  order's state.
- **Safety in three rings** (§3.4): refuse at start (account config, leverage, instrument spec, clock,
  account instruments, one account per user, no foreign position); gate every order (exposure cap, lot /
  tick, `minSz`, 5% plausible price, 10 orders a minute); every cycle (align to the wallet, short decided by
  G, OKX status, Cancel All After 120 s on the buys only, 2-minute wait for a new instance, SIGTERM).
- **Assets, then users, sequentially** (§3.8). An asset is computed once; a user is isolated: a down asset
  stops only its users, a refused user stops only itself, the BTC daily series failing stops every entry.
- **Telegram behind two seams** (§3.9): events out, requests in. The core never imports it.
- **`python-okx`** as the client (§3.7), pointed at the EEA host; REST, no websocket (§3.2).
- **Deployment** (§3.6, §3.10): `bot/Dockerfile` with `bot/` as context, a `type: worker` service in
  `render.yaml`, `autoDeployTrigger: off`, secrets `sync: false`. The main Dockerfile and its `web`-last
  rule are not touched.

## Decisions this plan adds (small, reversible; say so if any is wrong)

1. **Module layout** in `bot/okxbot/`: `indicatori.py` (bands, G, Turtle), `passo.py` (the step),
   `replay.py` (the replay harness), `config.py` (environment), `candele.py` (cache + checks), `okx.py`
   (client calls, error classes), `conto.py` (account snapshot + checks), `avvio.py` (start-up checks),
   `ordini.py` (desired orders, sizing, gates, reconcile), `invio.py` (sending and read-back), `eventi.py`,
   `ciclo.py` + `__main__.py` (the loop and the entry point), `telegram.py` (optional). Code identifiers
   follow the project's Italian; every document is English (CLAUDE.md).
2. **The exchange is faked in the bot's tests** by a small in-memory class with the same function names as
   `okx.py`. No network in any test; no mocking library.
3. **The parity test has two levels**: on the synthetic candles of `tests/conftest.py` it always runs
   (so CI covers it); on the real store for BTCUSDT and ETHUSDT it runs when the store is present and
   skips otherwise, like the other store tests.
4. **Phase 2's OKX history** comes through a script in `scripts/` (research side, it may import
   `cryptofarm`), not through the bot.
5. **No `OKX_DEMO` switch**: with no demo phase it would be a code path nothing exercises.
6. **`trading/live_bot.py` is deleted** when the new bot leaves the small-capital phase (§1), with
   CLAUDE.md's *Configuration* and *Docker and CI* sections rewritten for the new variables.

## Dependency graph

```
T1 indicators ──► T2 passo ──► T3 parity ══ Checkpoint 1 (user)
                                   │
T4 OKX history ──► T5 batch at OKX fees ══ Checkpoint 2 (user: go / no go)
                                   │
T6 config ─┐                       │
T7 okx.py ─┼─► T8 candles ─┐       │
           └─► T9 account ─┼─► T10 start-up checks
                           └─► T11 desired orders (uses T2) ──► T12 gates + reconcile (dry)
                                                                     │
                                         T13 cycle + entry point ◄───┘
                                                │
                       T14 image + render.yaml + CI ──► T15 replay line ══ Checkpoint 3 (a week dry)
                                                │
                                         T16 sending orders ──► T17 events seam ──► T18 Telegram
                                                │
                                         T19 live, small capital, measured ══ Checkpoint 4 (user)
                                                │
                                         T20 normal capital + delete live_bot.py ══ Checkpoint 5 (user)
```

T4-T5 (research) and T6-T7 (plumbing) do not depend on T1-T3 and can run in parallel with them. T18
(Telegram) is off the critical path: the bot runs without it.

## Task list

### Phase 1 — the rules, held to the backtest (no key, no money)
- [ ] T1: `bot/` package and the indicators (bands, G, Turtle) equal to the backtest's
- [ ] T2: `passo`, the pure strategy step
- [ ] T3: the parity test against `trade_book.costruisci`

### Checkpoint 1 — parity
- [ ] every trade of the store matches bar for bar (BTCUSDT, ETHUSDT), the entry-bar take-profit bars
      listed as the only known difference
- [ ] `pytest` and `pytest bot/tests` green, `ruff` / `black` clean
- [ ] user review before anything touches OKX

### Phase 2 — OKX's candles and fees (no key, no money)
- [ ] T4: OKX candle history for the X-Perps and BTC-USDT `1Dutc`
- [ ] T5: the batch backtest on OKX candles at OKX fees, side by side with Binance's

### Checkpoint 2 — go / no go
- [ ] the user has seen the difference (and the X-Perp's funding) and still wants to go on (§5, phase 2)

### Phase 3 — the loop, dry (`TRADING_ENABLED=0`, live keys, no order sent)
- [ ] T6: configuration from the environment
- [ ] T7: `okx.py`, the client calls and the error classes
- [ ] T8: candle cache and candle checks
- [ ] T9: account snapshot and account checks
- [ ] T10: start-up checks: users refused, assets down
- [ ] T11: desired orders: state rebuild, sizing, the absence rules, the short
- [ ] T12: per-order gates and the reconcile diff, dry
- [ ] T13: the cycle and the entry point
- [ ] T14: image, Render worker, CI
- [ ] T15: the daily replay line and the per-bar log

### Checkpoint 3 — a week dry on Render
- [ ] a week of logged decisions that match a replay of the same days (§5, phase 3)

### Phase 4 — live with small capital (replaces the demo phase)
- [ ] T16: sending orders: read-back, amend, market re-send until flat, Cancel All After
- [ ] T17: the events seam and the requests seam (log-only notifier)
- [ ] T18: the Telegram module (optional)
- [ ] T19: 2-4 weeks live with a small `MAX_NOTIONAL`, measured against the replay

### Checkpoint 4 — small-capital verdict
- [ ] fill rate at the band, taker fills, slippage on stops written down; the user decides on phase 5

### Phase 5 — normal capital
- [ ] T20: the capital the user chooses; `trading/live_bot.py` deleted; CLAUDE.md updated

### Checkpoint 5 — complete
- [ ] the user's call (§5, phase 5)

## Manual steps that only the user can do (on OKX's website or Render)

Needed before the task named; the bot checks each one and refuses to trade without it.

| step | needed by |
|---|---|
| a live API key per sub-account (trade only, never withdraw), no IP binding (§3.4) | T13 (reads only while dry) |
| each sub-account in Futures mode, net position mode, isolated, leverage = `USER<n>_LEVERAGE` on its instrument, KYC level 2 | T10 (refuses otherwise) |
| the Render worker created from the Blueprint, secrets entered by hand (`sync: false`) | T14 |
| a small amount of USDC in the first sub-account, and `USER<n>_MAX_NOTIONAL` set to match | T16 |
| the key's crypto filter includes each asset's coin; whether it needs USD/USDC (open in HANDOFF) | T16 (first far-away order) |
| the normal capital per sub-account | T20 |

## Risks and mitigations

| risk | impact | mitigation |
|---|---|---|
| **no demo: a defect in the order path spends real money** | High | a week dry first (Checkpoint 3); in T16 a far-away post-only per asset placed, read back and cancelled before `TRADING_ENABLED=1`; a `MAX_NOTIONAL` small enough that a full loss is acceptable; leverage 1; one user on one asset until T19 is clean |
| parity fails on G / Turtle alignment (read at the bar's open on the last *closed* daily bar) | High | T1 tests the bot's G and Turtle against `gate_orso` / `bandiera_turtle` on the same index before T2 is written |
| bands from a 1,440-row window differ from the store's full-history bands | Med | measured at ≤ 0.008 bp from 900 bars (§3.2); T3 asserts it on the store |
| the X-Perp's own history starts 2026-03-30: phase 2 has eight months of it | Med | T5 runs the X-Perp where it exists and OKX's BTC-USDT / BTC-USDT-SWAP history for the long view; says which is which |
| the queue: a fill on touch in the backtest is not a fill on the book | High | what phase 4 measures (§3.3 item 2); T19 reports the fill rate at the band against the 1-bp row |
| a small notional sits close to `minSz` and fills in one or two contracts | Low | BTC X-Perp: 1 contract = 0.0001 BTC, so tens of USDC already size; T19 records the contract count of every fill |
| `python-okx` and the EEA host (`eea.okx.com` / `my.okx.com`) | Med | T7 checks the client's domain parameter with one public and one private read before anything depends on it; signed `requests` calls for whatever it lacks |
| a post-only is accepted then cancelled; a perpetual market order is a limit at ±0.5% | High | read-back and re-send until flat (T16); both faked in the bot's tests |
| two instances overlap on a Render deploy | High | 2-minute wait before any order, Cancel All After renewal safe during it, manual deploys (T13, T14) |
| Render's outbound IPs are shared; the candle endpoints are limited per IP | Low | ~6 requests per cycle; 50011 backs off and retries next cycle (T7) |
| leverage above 1 is unmeasured and brings liquidation | Med | default 1; T10 refuses a user whose account leverage differs |

## Open questions

1. **The small capital** for phase 4 and the normal capital for phase 5: the user's.
2. **Does the API key need USD / USDC whitelisted** in its crypto filter? Answered by the first far-away
   order (T16).
3. **The X-Perp's funding in the backtest** (open in HANDOFF): T5 adds it from OKX's 3 months of funding
   history; anything older stays on Binance's proxy (§2.2). Enough for the go / no go?
4. **Funding log from bills (subtypes 173/174, §6.3)**: planned as a line in T15. Keep, or drop?
