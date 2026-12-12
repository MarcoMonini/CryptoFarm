"""The «ATR Bands» parameter grid on synthetic candles: every cell starts on one bar, the report reads."""

from scripts import atr_param_grid


def test_selfcheck():
    atr_param_grid.selfcheck()
