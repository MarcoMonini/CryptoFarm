# bot/ — the live bot on OKX

«ATR Bands» long on OKX X-Perps, as a Render background worker. The design is
`.claude/docs/live-bot-okx.md`; the work plan is `tasks/plan.md` and `tasks/todo.md`.

This is its own package (`okxbot`) with its own image. It never imports `cryptofarm`: the rules are
written again in `okxbot/passo.py`, and `tests/test_bot_parity.py` in the project's suite replays them
over the candle store against the backtest's trade book.

| file | what it holds |
|---|---|
| `pyproject.toml` | the package: `ta` 0.11 (the backtest's indicators), `python-okx`, `pandas`, `numpy`, `requests` |
| `okxbot/indicatori.py` | KAMA, ATR, the bands, the stop level, G and the Turtle, equal to the backtest's |
| `okxbot/passo.py` | the strategy step: the only place the rules live |
| `okxbot/replay.py` | `passo` replayed over candles with the fills simulated on them |
| `tests/` | the bot's own tests: no store, no network |

Install for development: `pip install -e ./bot` from the repository root, then
`.venv312/bin/python -m pytest bot/tests`.
