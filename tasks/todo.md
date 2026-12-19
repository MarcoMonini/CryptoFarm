# Tasks: the live bot on OKX

Plan and decisions: `tasks/plan.md`. Specification: `.claude/docs/live-bot-okx.md` (sections cited as §).
Commands assume the repository root and `.venv312` with `pip install -e ./bot` added to the usual extras.

## Status (2026-12-12)

| task | state |
|---|---|
| T1-T3 indicators, step, parity | done: every trade of the store matches the trade book |
| T4 OKX candle history | done: `scripts/okx_candles.py`; a real run gave the BTC X-Perp from 2026-04-01 04:45, 24,538 candles, no hole |
| T5 batch backtest on OKX candles | **open**: needs the user to read it (Checkpoint 2) |
| T6-T13 config, client, candles, account, start-up checks, orders, cycle, entry point | done, against the fake exchange |
| T14 image, Render worker, CI | done in the repository; the image is built by the CI only (no Docker on the dev machine); the worker is not deployed |
| T15 daily replay line, funding log | done |
| T16-T18 sending, events seam, Telegram | done, against the fake exchange; the orders on the real account **done for BTC** (2026-12-13, `python -m okxbot.prova`, 15 of 15 steps); Telegram's commands **done on the real bot**, dry run (2026-12-19) |
| T19-T20 small capital, normal capital | **open**: live money, the user's |

Common verification for every task, not repeated below:
- `.venv312/bin/python -m pytest` (the project's suite) stays green;
- `.venv312/bin/python -m pytest bot/tests` green once `bot/` exists;
- `ruff check src scripts tests bot` and `black --check src scripts tests bot` clean;
- every touched folder's `README.md` lists its files (CLAUDE.md); every document stays English.

---

## Phase 1 — the rules, held to the backtest

## Task 1: `bot/` package and the indicators equal to the backtest's

**Description:** Create `bot/` as its own package (`pyproject.toml` with `ta==0.11.0`, `pandas`, `numpy`,
`python-okx`; nothing from `cryptofarm`) and `okxbot/indicatori.py`: KAMA (96, 2, 30), ATR (32), the bands
KAMA ± 3·ATR, the stop level KAMA − 6·ATR, G (BTC daily close above its 100-day SMA) and the Turtle flag
(20-day high on, 10-day low off), both read at each 15m bar's open on the last closed daily bar (§3.1,
§3.10). A project-side test compares them with the backtest's own functions.

**Acceptance criteria:**
- [ ] bands and stop level equal `indicators.add_technical_indicator` (to float tolerance) on the synthetic
      candles of `tests/conftest.py`, zero ATR before its seed handled as `_StopDifensivo` does
- [ ] G and Turtle per 15m bar equal `exit_conditions.gate_orso` / `bandiera_turtle` on the same index,
      including the day boundary (no look-ahead on the day's last bar)
- [ ] `import okxbot` works in an environment without `cryptofarm` installed

**Verification:**
- [ ] `.venv312/bin/python -m pytest tests/test_bot_indicatori.py bot/tests`
- [ ] `python -c "import okxbot"` from a fresh venv with only `pip install ./bot`

**Dependencies:** None

**Files likely touched:** `bot/pyproject.toml`, `bot/okxbot/__init__.py`, `bot/okxbot/indicatori.py`,
`bot/README.md`, `tests/test_bot_indicatori.py`

**Estimated scope:** M

## Task 2: `passo`, the pure strategy step

**Description:** `okxbot/passo.py`: `passo(stato, barra, filtri) -> (stato, azioni)` (§3.1). `stato`: in
position, armed, entry bar, exit in this bar. `barra`: a closed 15m bar with its bands and stop level.
`filtri`: G and Turtle for the next bar. `azioni`: rest a buy at X, rest a sell at Y, sell at market now,
nothing. It is `trade_book.traccia_difesa` turned inside out: stop decided at the close and filled at the
next open, disarm until a high reaches the previous KAMA, no entry on the bar of an exit, no target while
the Turtle is on, no new entry while G is closed.

**Acceptance criteria:**
- [ ] one unit test per rule of the table in §3.3 plus the disarm / re-arm and "no entry on an exit bar",
      on hand-built bars, no store
- [ ] the function is pure: no I/O, no clock, no globals; same input → same output
- [ ] the replay harness it needs (feeding `passo` bar by bar and filling resting orders on touch, the
      «Previous bar's band» execution) lives in `bot/` so T3 and T15 share it

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_passo.py`

**Dependencies:** T1

**Files likely touched:** `bot/okxbot/passo.py`, `bot/okxbot/replay.py`, `bot/tests/test_passo.py`

**Estimated scope:** S

## Task 3: the parity test against `trade_book.costruisci`

**Description:** `tests/test_bot_parity.py`: replay `passo` over the candles and compare with
`trade_book.costruisci(..., esecuzione="precedente", stop="atr", stop_atr=6.0, regime=G, tieni=Turtle)`
with the `config.ATR_BANDS_BASE["15m"]` parameters: same entry bar, exit bar, prices, reason (§3.1, §5
phase 1). The bars where the entry bar also reaches the upper band with the Turtle off are listed as the
only known difference (§3.3: 8 of 573 on BTC, 4 of 573 on ETH).

**Acceptance criteria:**
- [ ] on the synthetic scenarios of `tests/conftest.py`: every trade identical (runs in CI)
- [ ] on the store, BTCUSDT and ETHUSDT 15m: every trade identical, the entry-bar list reproduces the
      8 / 4 counts; skipped when the store is absent
- [ ] bands computed from the last 1,440 rows only match the full-history bands from 1,200 rows on
      (§3.2 table), asserted on the store

**Verification:**
- [ ] `.venv312/bin/python -m pytest tests/test_bot_parity.py -v` (with and without the store)

**Dependencies:** T2

**Files likely touched:** `tests/test_bot_parity.py`, `.github/workflows/ci.yml` (install `./bot`),
`pyproject.toml` (only if `testpaths` must change)

**Estimated scope:** S

### Checkpoint 1 — parity
- [ ] all of the above green; user review before anything touches OKX

---

## Phase 2 — OKX's candles and fees

## Task 4: OKX candle history for the X-Perps and BTC-USDT `1Dutc`

**Description:** A research script that downloads OKX history through the public
`GET /api/v5/market/history-candles` (§6.3: 20 requests per 2 s) into the store's layout under its own
name: the X-Perps of the fifteen symbols at 15m (from their 2026-03-30 listing), `BTC-USDT` at `1Dutc`,
and OKX's `BTC-USDT` / `BTC-USDT-SWAP` 15m for the long view. Also the X-Perp's funding history
(`funding-rate-history`, 3 months).

**Acceptance criteria:**
- [ ] `--selfcheck` runs without the network on a canned response; ordering, `confirm`, `ts` = open in ms
      handled; the forming candle dropped
- [ ] a re-run appends only what is new; holes are reported, not stitched silently
- [ ] it backs off on 50011 and never exceeds the per-IP limit

**Verification:**
- [ ] `.venv312/bin/python -m scripts.okx_candles --selfcheck`
- [ ] Manual: one real run for BTC; row count and first / last dates printed

**Dependencies:** None (parallel with T1-T3)

**Files likely touched:** `scripts/okx_candles.py`, `tests/test_okx_candles.py`, `scripts/README.md`

**Estimated scope:** S

## Task 5: the batch backtest on OKX candles at OKX fees, side by side with Binance's

**Description:** Run `batch_backtest` (ATR + G + Turtle + stop) on OKX's candles at the X-Perp fees
(0.02% / 0.05%) with the X-Perp's funding where it exists, next to the same run on Binance's candles over
the same dates (§3.2 *The source changes*, §5 phase 2). Write the result into `live-bot-okx.md` as a new
section and the HANDOFF row.

**Acceptance criteria:**
- [ ] a table per asset (BTC, ETH at least): total, drawdown, median batch excess, trade count, trades that
      differ between the two sources, for the X-Perp span and for the long OKX span, labelled
- [ ] funding paid on the X-Perp span stated separately from the fee effect
- [ ] the run is reproducible from one command written in the document

**Verification:**
- [ ] Manual: the user reads the table (Checkpoint 2)

**Dependencies:** T4

**Files likely touched:** `scripts/atr_batch_backtest.py` (a `--source okx` option) or a small new script,
`.claude/docs/live-bot-okx.md`, `.claude/docs/HANDOFF.md`

**Estimated scope:** S

### Checkpoint 2 — go / no go
- [ ] the user has seen the difference and still wants to go on

---

## Phase 3 — the loop, dry (live keys, `TRADING_ENABLED=0`, no order sent)

## Task 6: configuration from the environment

**Description:** `okxbot/config.py`: read once at start (§3.6, §3.8). `ASSET1`-`ASSET3`; users found by
scanning `USER<n>_OKX_API_KEY` for any `<n>` (gaps allowed); per user key / secret / passphrase, `_ASSET`,
`_MAX_NOTIONAL`, `_WALLET` (1-100, default 100), `_LEVERAGE` (integer ≥ 1, default 1; the instrument's
maximum is checked in T10), `_TELEGRAM_CHAT_ID`; `TRADING_ENABLED`, `CYCLE_SECONDS` (1-120,
default 10), `LOG_LEVEL`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`. Pure: takes a mapping, returns frozen
dataclasses plus the list of fallbacks.

**Acceptance criteria:**
- [ ] every fallback (`5O` for `WALLET`, `0` for `LEVERAGE`, `500` for `CYCLE_SECONDS`) is returned with the
      variable, the value read and the value used, so the entry point can say it aloud
- [ ] removing `USER2` keeps `USER3`; an asset no user links to is not in the result
- [ ] no secret appears in `repr()` of any returned object

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_config.py`

**Dependencies:** T1 (package exists)

**Files likely touched:** `bot/okxbot/config.py`, `bot/tests/test_config.py`, `bot/.env.example`

**Estimated scope:** S

## Task 7: `okx.py`, the client calls and the error classes

**Description:** The only module that imports `python-okx`. One function per endpoint the bot uses
(§3.2 tables, §3.4, §6): candles, instruments, time, system status, account config, account instruments,
leverage info, balance, positions, orders-pending, orders-history(-archive), order, place, amend, cancel,
cancel-all-after. Pointed at the EEA host (no demo header: there is no demo phase), `expTime` a few
seconds ahead on place / amend. Every answer checked for `code == "0"` and completeness; errors classified
as transient (50001, 50011, 50102, timeouts, 51513) or permanent (59113, 54094, balance, permissions).

**Acceptance criteria:**
- [ ] the fake exchange used by every later test exposes the same function names (one file, in `bot/tests`)
- [ ] a classification test per error code listed in §6.4
- [ ] Manual: against the live EEA host, `public/time` and one private read (balance) succeed; nothing is sent

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_okx.py`

**Dependencies:** T6

**Files likely touched:** `bot/okxbot/okx.py`, `bot/tests/fake_okx.py`, `bot/tests/test_okx.py`

**Estimated scope:** M

## Task 8: candle cache and candle checks

**Description:** `okxbot/candele.py` (§3.2 step 1 and the candle checks of step 3). Per asset 1,440 rows of
15m, BTC 300 rows of `1Dutc`. Normal cycle: last two rows, the forming row replaced, a new confirmed row
appended. Empty, stale or holed: reload whole. Only confirmed rows decide. A failed check empties the
series. Returns the indicator frame of T1 for the last closed bar.

**Acceptance criteria:**
- [ ] tests for: first load, normal append, a forming row replaced, a hole → full reload, stale → full
      reload, an OHLC inconsistency → series emptied
- [ ] fewer than 1,200 confirmed 15m rows or 100 daily rows → the asset (or G / Turtle) is reported down
- [ ] `1D` is never requested; the daily close is UTC

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_candele.py`

**Dependencies:** T1, T7

**Files likely touched:** `bot/okxbot/candele.py`, `bot/tests/test_candele.py`

**Estimated scope:** S

## Task 9: account snapshot and account checks

**Description:** `okxbot/conto.py`, per user (§3.2 step 2, step 3 account checks): balance (equity and
free margin in the margin coin), position with `cTime`, open orders, order history (3 months paged at the
first cycle, then `before=<last ordId>`). Checks: every order on the configured instrument, every answer
complete. Derived: "an exit already in this candle" (any reducing fill inside the current 15m candle, the
bot's or the owner's).

**Acceptance criteria:**
- [ ] paging of the archive tested across a 100-row boundary; incremental history never re-downloads
- [ ] a page cut short or `code != "0"` fails the user's cycle, not the bot
- [ ] own orders told from the owner's by the `clOrdId` prefix

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_conto.py`

**Dependencies:** T7

**Files likely touched:** `bot/okxbot/conto.py`, `bot/tests/test_conto.py`

**Estimated scope:** S

## Task 10: start-up checks: users refused, assets down

**Description:** At start, and for an asset again on every full reload (§3.4, §3.8): asset `instId` live,
linear FUTURES / SWAP settled in a USD coin, spec read (`ctVal`, `lotSz`, `minSz`, `tickSz`, max `lever`);
per user `acctLv` Futures mode, net position mode, isolated leverage on the instrument equal to
`USER<n>_LEVERAGE` (and ≤ the maximum), the asset in `account/instruments`, no position on another
instrument, `uid` not shared with another user; clock within a few seconds of `public/time` (and hourly).

**Acceptance criteria:**
- [ ] each failure refuses exactly the user (or downs exactly the asset) it concerns, with a message naming
      what to set by hand; the others go on
- [ ] the moved-asset case of §3.8 (user holds BTC, now linked to ETH) is refused with the position named
- [ ] a clock offset over the threshold refuses trading for everyone until it clears

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_avvio.py`

**Dependencies:** T8, T9

**Files likely touched:** `bot/okxbot/avvio.py`, `bot/tests/test_avvio.py`

**Estimated scope:** S

## Task 11: desired orders: state rebuild, sizing, the absence rules, the short

**Description:** In `okxbot/ordini.py`, a pure function from (the asset's closed bars and arm replay, G,
Turtle, the user's position / `cTime` / exit-in-candle / equity / free margin, the instrument spec, the
user's config) to the orders that should rest and the market actions due (§3.1 table and four rules,
§3.3 table, §3.4 wallet alignment and the short, §3.8 sizing formula). Built on `passo` for the rules; adds
only what the wallet decides.

**Acceptance criteria:**
- [ ] the four absence rules each have a test: a missed stop sold late (unless the buy came after the close),
      a missed entry not chased, an exit in this candle blocks a buy, a price through the band gets no case
- [ ] the take profit always covers the whole position, manual or not, and is placed in the cycle that sees
      the fill; a partial buy left at the close is cancelled
- [ ] a short with G open → reduce-only market buy; with G closed → nothing; no band order while short;
      sizing = the §3.8 formula, rounded down, skipped under `minSz`, never adding to a manual position over
      the cap

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_ordini.py`

**Dependencies:** T2, T6

**Files likely touched:** `bot/okxbot/ordini.py`, `bot/tests/test_ordini.py`

**Estimated scope:** M

## Task 12: per-order gates and the reconcile diff, dry

**Description:** Also in `ordini.py`: compare desired with resting (own orders only) → place / amend /
cancel. Before each, the gates of §3.4: exposure cap (`MAX_NOTIONAL`, `WALLET` × `LEVERAGE`, free margin),
`lotSz` / `tickSz` rounding and `minSz`, price within 5% of the last, at most 10 orders a minute per user
(over it: the user stops trading and alerts). `clOrdId` built from prefix, user, role and bar, ≤ 32
alphanumerics (§6.2). With `TRADING_ENABLED=0` the diff is logged, nothing sent.

**Acceptance criteria:**
- [ ] a missing order → place; wrong price or size → amend; not wanted → cancel; an owner's order untouched
- [ ] each gate blocks the one order that breaks it and logs why; the action cap stops the user
- [ ] the same desired set twice in a row yields an empty diff (idempotence)

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_riconcilia.py`

**Dependencies:** T11

**Files likely touched:** `bot/okxbot/ordini.py`, `bot/tests/test_riconcilia.py`

**Estimated scope:** S

## Task 13: the cycle and the entry point

**Description:** `okxbot/ciclo.py` and `__main__.py` (§3.2, §3.4, §3.8): every `CYCLE_SECONDS`, OKX status,
then each linked asset (candles, checks, indicators, stop decision at a close), then each user (snapshot,
checks, desired, diff). A failure stops the step it is in for that asset or user and the next cycle starts
from scratch. No order in the first 120 s after start. SIGTERM: finish the cycle, send nothing more, exit.
The fallbacks of T6 said aloud at start. One structured log line per bar per asset and per user (§3.5).

**Acceptance criteria:**
- [ ] one full cycle runs against the fake exchange with two assets and three users; a down asset stops
      only its users; the BTC daily series down stops every entry but not the stops and take profits
- [ ] no order request before 120 s; none after SIGTERM
- [ ] `python -m okxbot` with `TRADING_ENABLED=0` and no network fails cleanly with one log line, not a
      traceback loop

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_ciclo.py`

**Dependencies:** T8, T10, T12

**Files likely touched:** `bot/okxbot/ciclo.py`, `bot/okxbot/__main__.py`, `bot/tests/test_ciclo.py`

**Estimated scope:** M

## Task 14: image, Render worker, CI

**Description:** `bot/Dockerfile` (`python:3.12-slim`, context `bot/`), a `type: worker` service in
`render.yaml` (`frankfurt`, `dockerfilePath: ./bot/Dockerfile`, `dockerContext: ./bot`,
`autoDeployTrigger: off`, a build filter on `bot/**`, secrets `sync: false`), and a CI step that installs
`./bot`, runs `bot/tests` and builds the image (§3.6, §3.10). The main Dockerfile is not touched.

**Acceptance criteria:**
- [ ] the image builds and is around the slim base + ~110 MB (§3.10); no Streamlit / pyarrow / scipy in it
- [ ] the existing CI checks (the `web`-last build without `--target`, `$PORT`) still pass unchanged
- [ ] Manual: the worker deployed with `TRADING_ENABLED=0` logs its first cycles on Render

**Verification:**
- [ ] `docker build -t okxbot bot && docker run --rm okxbot python -c "import okxbot"`
- [ ] CI green on the PR

**Dependencies:** T13

**Files likely touched:** `bot/Dockerfile`, `bot/.dockerignore`, `render.yaml`, `.github/workflows/ci.yml`

**Estimated scope:** S

## Task 15: the daily replay line and the per-bar log

**Description:** Once a day, per asset, replay `passo` (T2's harness) over the same OKX candles and compare
with the decisions the bot logged; one line with the differences (§3.5). Also the funding payments read
from the bills (subtypes 173 / 174, §6.3), one line each. This is what decides Checkpoint 3.

**Acceptance criteria:**
- [ ] a test where the bot's decisions equal the replay → "0 differences"; one injected difference is named
      with its bar
- [ ] a trade can be rebuilt from the log lines alone (test parses them back)

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_replay.py`

**Dependencies:** T13

**Files likely touched:** `bot/okxbot/replay.py`, `bot/okxbot/ciclo.py`, `bot/tests/test_replay.py`

**Estimated scope:** S

### Checkpoint 3 — a week dry on Render
- [ ] seven days of `TRADING_ENABLED=0` with zero unexplained differences from the replay

---

## Phase 4 — live with small capital (no demo phase, user 2026-12-12)

## Task 16: sending orders: read-back, amend, market re-send until flat, Cancel All After

**Description:** With `TRADING_ENABLED=1` the diff of T12 is sent (§3.3, §3.4, §6.2): post-only limits,
reduce-only on every sell, amend with `cxlOnFail`, every order counted only once read back in its state;
the stop, the short close and `/flat` as reduce-only market orders re-sent each cycle until flat; Cancel
All After at 120 s with the tag on the buys only, renewed every cycle including the first 120 s.

**Acceptance criteria:**
- [ ] faked: a post-only accepted then cancelled is re-placed next cycle; a partial market fill is re-sent
      until flat; a timeout after place does not create a second order (same `clOrdId`)
- [ ] a permanent error stops that user and alerts; a transient one retries next cycle
- [ ] Manual (live, before `TRADING_ENABLED=1`): a post-only buy of `minSz` per asset about 4% under the
      price (inside the 5% plausible-price gate, unlikely to fill), placed through the normal path, read
      back, cancelled — answers open question 2

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_invio.py`

**Dependencies:** T15 and Checkpoint 3 (a week dry first); a small amount of USDC in the sub-account and
`USER<n>_MAX_NOTIONAL` set to match

**Files likely touched:** `bot/okxbot/invio.py`, `bot/okxbot/ciclo.py`, `bot/tests/test_invio.py`

**Estimated scope:** M

## Task 17: the events seam and the requests seam

**Description:** The core emits events (fill, stop, alignment to a manual order, rejection, failed check,
exception) to a notifier, and reads a per-user set of requests (paused, flatten) at the start of each
cycle (§3.9). The default notifier only logs, the default requests are always empty. A paused user keeps
managing its position; flatten closes and pauses.

**Acceptance criteria:**
- [ ] the core never imports `telegram.py` (a test greps it)
- [ ] paused: resting buys cancelled, take profit and stop untouched; flatten: own orders cancelled,
      position closed (T16's re-send), user paused
- [ ] a repeated problem produces one event until it changes or clears

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_eventi.py`

**Dependencies:** T16

**Files likely touched:** `bot/okxbot/eventi.py`, `bot/okxbot/ciclo.py`, `bot/tests/test_eventi.py`

**Estimated scope:** S

## Task 18: the Telegram module (optional)

**Description:** `okxbot/telegram.py` with `requests` only (§3.9): `sendMessage`, `getUpdates` once per
cycle with timeout 0, `/status`, `/pause`, `/resume`, `/flat [user] confirm`; only the configured chats
obeyed, a user chat commands only its user; a few seconds' timeout, never blocking a cycle; "started,
trading" at every start. Wired in by `__main__` only when both variables are set.

**Acceptance criteria:**
- [ ] with the variables unset the bot behaves byte-for-byte as without the module (no request to Telegram)
- [ ] a command from an unknown chat is ignored and logged; `/flat` without `confirm` only describes
- [ ] a Telegram outage costs at most the timeout per cycle and is logged once

**Verification:**
- [ ] `.venv312/bin/python -m pytest bot/tests/test_telegram.py`

**Dependencies:** T17

**Files likely touched:** `bot/okxbot/telegram.py`, `bot/okxbot/__main__.py`, `bot/tests/test_telegram.py`

**Estimated scope:** S

## Task 19: 2-4 weeks live with small capital, measured against the replay

**Description:** Run on the real account, one user on BTC first, with a `USER<n>_MAX_NOTIONAL` small enough
that losing all of it is acceptable and leverage 1; ETH added as a second user once BTC's first trades
match the replay. This is where the bot is verified, in place of a demo phase. Measure (§5 phase 4, §3.3): the fill
rate of the band orders on touch against the replay, the post-only re-placements lost, the taker fills and
the stop slippage against the deciding close. Write it into `live-bot-okx.md`.

**Acceptance criteria:**
- [ ] a table: band touches, fills, fill rate, implied trade-through margin compared with §3.3's 0-10 bp row
- [ ] every stop: decided price, fill price, slippage in bp, re-sends needed
- [ ] every difference from the replay explained or listed as open; any order the bot should not have sent
      stops the phase until its cause is fixed

**Verification:**
- [ ] Manual: the user reads the section (Checkpoint 4)

**Dependencies:** T16 (T17-T18 desirable, not required)

**Files likely touched:** `.claude/docs/live-bot-okx.md`, `.claude/docs/HANDOFF.md`

**Estimated scope:** S

### Checkpoint 4 — small-capital verdict
- [ ] the user decides on phase 5

---

## Phase 5 — normal capital

## Task 20: normal capital; the old bot deleted

**Description:** Raise each user's `USER<n>_MAX_NOTIONAL` and capital to what the user chooses. In the same change
delete `src/cryptofarm/trading/live_bot.py` and its `.env.example` lines (§1), and rewrite CLAUDE.md's
*Configuration*, *Docker and CI* and the entry-points block for the new bot; update HANDOFF's row.

**Acceptance criteria:**
- [ ] nothing in `src/`, `tests/` or the docs references `live_bot.py` any more
- [ ] CLAUDE.md lists the new variables and the bot's entry point and image
- [ ] Manual: the first trade at the new size logged end to end and matched by the replay line

**Verification:**
- [ ] `grep -rn live_bot src tests scripts CLAUDE.md` returns nothing
- [ ] project suite and `bot/tests` green

**Dependencies:** Checkpoint 4, the user's go

**Files likely touched:** `src/cryptofarm/trading/live_bot.py` (deleted), `.env.example`, `CLAUDE.md`,
`.claude/docs/HANDOFF.md`, `src/cryptofarm/trading/README.md`

**Estimated scope:** S

### Checkpoint 5 — complete
- [ ] the user's call
