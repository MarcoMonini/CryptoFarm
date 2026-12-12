"""The OKX history script's own self-check, with canned answers and no network (tasks/todo.md T4)."""

from scripts import okx_candles


def test_selfcheck() -> None:
    okx_candles.selfcheck()
