"""«ATR Bands»: the two executions, and the live band they rest on.

Until 2026-12-03 the strategy recorded its trades at `Lower_Band[i]`/`Upper_Band[i]`, levels
computed with the bar's close and so unknown while the price was at them. These tests hold the two
replacements to what they claim: the close execution fills at the close of the bar that reached the
band, and the live one at the price where the price meets the band recomputed with that price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cryptofarm.trading import strategies
from cryptofarm.trading.indicators import add_technical_indicator


def _candles(rows: int = 3000, seed: int = 11, vol: float = 0.01) -> pd.DataFrame:
    """A random walk with intrabar paths, so highs and lows reach the bands on both sides."""
    rng = np.random.default_rng(seed)
    path = 100 * np.exp(np.cumsum(rng.normal(0, vol / np.sqrt(12), rows * 12))).reshape(rows, 12)
    open_ = np.r_[100.0, path[:-1, -1]]
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(path.max(axis=1), open_),
            "Low": np.minimum(path.min(axis=1), open_),
            "Close": path[:, -1],
            "Volume": 1.0,
        },
        index=pd.date_range("2024-01-01", periods=rows, freq="15min", name="Open time"),
    )


CONFIGURAZIONI = [
    dict(ema_window=10, atr_window=6, atr_multiplier=1.6),
    dict(ema_window=100, atr_window=6, atr_multiplier=3.0),
    dict(ema_window=10, atr_window=5, atr_multiplier=1.2, kama_pow1=3, kama_pow2=20),
]


def _frame(cfg: dict) -> pd.DataFrame:
    return add_technical_indicator(_candles(), con_psar=False, **cfg)


def _live_args(cfg: dict) -> dict:
    return dict(
        kama_window=cfg["ema_window"],
        kama_pow1=cfg.get("kama_pow1", 2),
        kama_pow2=cfg.get("kama_pow2", 30),
        atr_window=cfg["atr_window"],
        atr_multiplier=cfg["atr_multiplier"],
    )


@pytest.mark.parametrize("cfg", CONFIGURAZIONI)
def test_close_execution_fills_at_the_close_of_the_bar_that_reached_the_band(cfg: dict) -> None:
    frame = _frame(cfg)
    buys, sells = strategies.atr_buy_sell_simulation(frame, "chiusura")
    assert len(buys) > 5 and len(sells) > 5
    for when, price in buys:
        assert price == frame.at[when, "Close"]
        assert frame.at[when, "Low"] <= frame.at[when, "Lower_Band"]
    for when, price in sells:
        assert price == frame.at[when, "Close"]
        assert frame.at[when, "High"] >= frame.at[when, "Upper_Band"]


@pytest.mark.parametrize("cfg", CONFIGURAZIONI)
def test_the_live_band_at_the_real_close_is_the_frame_band(cfg: dict) -> None:
    """The recursion rebuilt one step at a time must agree with `ta` on every bar, not a sample."""
    frame = _frame(cfg)
    live = strategies._LiveBands(frame, **_live_args(cfg))
    closes, highs, lows = (frame[c].to_numpy() for c in ("Close", "High", "Low"))
    for i in range(live.first, len(frame)):
        upper, lower = live.bands(i, closes[i], highs[i], lows[i])
        assert upper == pytest.approx(frame["Upper_Band"].iloc[i], rel=1e-9)
        assert lower == pytest.approx(frame["Lower_Band"].iloc[i], rel=1e-9)


@pytest.mark.parametrize("cfg", CONFIGURAZIONI)
def test_the_live_fill_is_where_the_price_meets_the_band_recomputed_at_that_price(cfg: dict) -> None:
    frame = _frame(cfg)
    buys, sells = strategies.atr_buy_sell_simulation(frame, "banda", **_live_args(cfg))
    live = strategies._LiveBands(frame, **_live_args(cfg))
    position = {when: i for i, when in enumerate(frame.index)}
    assert len(buys) > 5 and len(sells) > 5
    for when, price in buys:
        i = position[when]
        o, h, low, c = frame[["Open", "High", "Low", "Close"]].iloc[i]
        assert low <= price <= max(o, h)
        if price == o:  # opened at or below the band
            assert o <= live.bands(i, o, o, o)[1]
            continue
        high_so_far = o if c >= o else h
        assert price == pytest.approx(live.bands(i, price, high_so_far, min(o, price))[1], rel=1e-9)
    for when, price in sells:
        i = position[when]
        o, h, low, c = frame[["Open", "High", "Low", "Close"]].iloc[i]
        assert min(o, low) <= price <= h
        if price == o:
            assert o >= live.bands(i, o, o, o)[0]
            continue
        low_so_far = low if c >= o else o
        assert price == pytest.approx(live.bands(i, price, max(o, price), low_so_far)[0], rel=1e-9)


@pytest.mark.parametrize("cfg", CONFIGURAZIONI)
def test_previous_bar_execution_rests_at_the_band_known_when_the_bar_opens(cfg: dict) -> None:
    """Nothing of bar `i` is read before it trades: the level is bar `i-1`'s band, the fill that level
    or the open when the bar gaps through it."""
    frame = _frame(cfg)
    buys, sells = strategies.atr_buy_sell_simulation(frame, "precedente")
    assert len(buys) > 5 and len(sells) > 5
    position = {when: i for i, when in enumerate(frame.index)}
    lower, upper = frame["Lower_Band"].to_numpy(), frame["Upper_Band"].to_numpy()
    for when, price in buys:
        i = position[when]
        assert frame["Low"].iloc[i] <= lower[i - 1]
        assert price == min(frame["Open"].iloc[i], lower[i - 1])
    for when, price in sells:
        i = position[when]
        assert frame["High"].iloc[i] >= upper[i - 1]
        assert price == max(frame["Open"].iloc[i], upper[i - 1])


def test_previous_bar_execution_ignores_the_signal_bar_close() -> None:
    """Changing only the closes from bar 1000 on cannot move a decision taken on bar 1000."""
    cfg = CONFIGURAZIONI[0]
    frame = _frame(cfg)
    altered = frame.copy()
    altered.iloc[1000:, altered.columns.get_loc("Lower_Band")] = -1.0  # bands of bar >= 1000 change
    altered.iloc[1000:, altered.columns.get_loc("Upper_Band")] = 1e12
    keep = frame.index[1000]
    original = [s for s in strategies.atr_buy_sell_simulation(frame, "precedente")[0] if s[0] <= keep]
    changed = [s for s in strategies.atr_buy_sell_simulation(altered, "precedente")[0] if s[0] <= keep]
    assert original == changed


@pytest.mark.parametrize("esecuzione", strategies.ATR_BANDS_EXECUTIONS)
def test_entry_and_exit_alternate_and_never_share_a_bar(esecuzione: str) -> None:
    cfg = CONFIGURAZIONI[0]
    frame = _frame(cfg)
    buys, sells = strategies.atr_buy_sell_simulation(frame, esecuzione, **_live_args(cfg))
    assert len(buys) - len(sells) in (0, 1)
    for k, (sold, _) in enumerate(sells):
        assert buys[k][0] < sold
        if k + 1 < len(buys):
            assert sold < buys[k + 1][0]


def test_parameters_that_do_not_match_the_frame_raise() -> None:
    """Otherwise the live band would be another strategy's band, and nothing would say so."""
    cfg = CONFIGURAZIONI[0]
    with pytest.raises(ValueError, match="do not match the frame"):
        strategies.atr_buy_sell_simulation(_frame(cfg), "banda", **{**_live_args(cfg), "atr_multiplier": 2.0})


def test_an_unknown_execution_raises() -> None:
    with pytest.raises(ValueError, match="esecuzione"):
        strategies.atr_buy_sell_simulation(_frame(CONFIGURAZIONI[0]), "banda_vecchia")


def test_a_bar_that_opens_below_the_live_band_fills_at_the_open() -> None:
    cfg = CONFIGURAZIONI[0]
    candles = _candles()
    # A gap: bar 400 opens 8% under the previous close and stays there.
    shock = candles.index[400]
    level = candles["Close"].iloc[399] * 0.92
    candles.loc[shock, ["Open", "High", "Low", "Close"]] = [level, level * 1.001, level * 0.999, level]
    frame = add_technical_indicator(candles, con_psar=False, **cfg)
    live = strategies._LiveBands(frame, **_live_args(cfg))
    assert live.buy_price(400) == level


def test_the_page_frame_without_psar_is_otherwise_the_same() -> None:
    candles = _candles(rows=800)
    with_psar = add_technical_indicator(candles)
    without = add_technical_indicator(candles, con_psar=False)
    assert {"PSAR", "PSARVP"} <= set(with_psar.columns)
    assert not {"PSAR", "PSARVP"} & set(without.columns)
    pd.testing.assert_frame_equal(with_psar.drop(columns=["PSAR", "PSARVP"]), without)


def test_the_page_offers_exactly_the_strategy_executions() -> None:
    from cryptofarm.trading import config

    assert tuple(config.ATR_BANDS_EXECUTIONS) == strategies.ATR_BANDS_EXECUTIONS
    assert config.ATR_BANDS_EXECUTION in strategies.ATR_BANDS_EXECUTIONS
