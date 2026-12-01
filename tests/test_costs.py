"""Costs: the base commission is the maker fee, and `pnl.maker_fills` says which limit orders fill.

The maker fee is only honest together with a fill model: without one the engines would charge the
maker cost and assume the taker's certain execution. These tests pin the fill rule bar by bar."""

import numpy as np
import pandas as pd
import pytest

from cryptofarm.trading import config, pnl, portfolio, rotation, simulator


def _candele(lows, highs, closes=None):
    n = len(lows)
    closes = closes if closes is not None else [(lo + hi) / 2 for lo, hi in zip(lows, highs)]
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", name="Open time")
    return pd.DataFrame({"Open": closes, "High": highs, "Low": lows, "Close": closes, "Volume": np.ones(n)}, index=idx)


def test_fee_constants_agree():
    """`config` imports nothing by design, so it holds a literal copy: the two must not drift."""
    assert pnl.FEE_PERCENT == 0.02
    assert config.FEE_PERCENT.value == pnl.FEE_PERCENT
    assert config.ROTATION_FEE.value == pnl.FEE_PERCENT
    for funzione in (
        pnl.simulate_trading_with_commisions,
        pnl.simulate_trading_with_commisions_multiple_buy,
        pnl.simulate_positions,
        portfolio.simulate_shared_capital,
        simulator.trading_analysis,
    ):
        assert pnl.FEE_PERCENT in (funzione.__defaults__ or ()), funzione.__name__
    assert rotation.backtest.__defaults__ and pnl.FEE_PERCENT in rotation.backtest.__defaults__


def test_an_entry_fills_only_when_the_next_bar_trades_through():
    df = _candele(lows=[99, 98, 99, 99, 104], highs=[101, 101, 101, 106, 106])
    acquisti, vendite, conti = pnl.maker_fills(df, [(df.index[0], 100.0)], [(df.index[3], 105.0)])
    assert acquisti == [(df.index[1], 100.0)]  # bar 1 low 98 < 100
    assert vendite == [(df.index[4], 105.0)]  # bar 4 high 106 > 105
    assert conti["ingressi_maker"] == 1 and conti["uscite_maker"] == 1


def test_a_missed_entry_drops_its_exit_too():
    df = _candele(lows=[99, 101, 102, 103], highs=[101, 103, 104, 105])
    acquisti, vendite, conti = pnl.maker_fills(df, [(df.index[0], 100.0)], [(df.index[2], 103.0)])
    assert acquisti == [] and vendite == []
    assert conti["ingressi_caduti"] == 1


def test_touching_the_price_is_not_a_fill_unless_asked():
    df = _candele(lows=[99, 100, 100], highs=[101, 101, 101])
    prudente, _, _ = pnl.maker_fills(df, [(df.index[0], 100.0)], [])
    assert prudente == []
    ottimista, _, _ = pnl.maker_fills(df, [(df.index[0], 100.0)], [], through=False)
    assert ottimista == [(df.index[1], 100.0)]


def test_an_unfilled_exit_goes_to_market_and_pays_the_taker_fee():
    df = _candele(lows=[99, 98, 100, 99], highs=[101, 101, 104, 104], closes=[100, 100, 103, 102])
    _, vendite, conti = pnl.maker_fills(df, [(df.index[0], 100.0)], [(df.index[2], 105.0)])
    sovrapprezzo = (pnl.TAKER_FEE_PERCENT - pnl.FEE_PERCENT) / 100
    assert vendite == [(df.index[3], pytest.approx(102 * (1 - sovrapprezzo)))]
    assert conti["uscite_taker"] == 1


def test_the_taker_fallback_enters_at_the_next_close():
    df = _candele(lows=[99, 101, 101, 101], highs=[101, 103, 103, 107], closes=[100, 102, 102, 106])
    acquisti, _, conti = pnl.maker_fills(df, [(df.index[0], 100.0)], [(df.index[2], 106.0)], entry_fallback="taker")
    sovrapprezzo = (pnl.TAKER_FEE_PERCENT - pnl.FEE_PERCENT) / 100
    assert acquisti == [(df.index[1], pytest.approx(102 * (1 + sovrapprezzo)))]
    assert conti["ingressi_taker"] == 1


def test_an_opposite_signal_before_the_fill_cancels_both():
    df = _candele(lows=[99, 101, 95, 95], highs=[101, 103, 103, 103])
    acquisti, vendite, conti = pnl.maker_fills(df, [(df.index[0], 100.0)], [(df.index[1], 102.0)], patience=3)
    assert acquisti == [] and vendite == [] and conti["ingressi_caduti"] == 1


def test_extra_elements_travel_with_the_signal():
    df = _candele(lows=[99, 98, 99, 99, 104], highs=[101, 101, 101, 106, 106])
    acquisti, vendite, _ = pnl.maker_fills(df, [(df.index[0], 100.0, "perche'")], [(df.index[3], 105.0, "uscita")])
    assert acquisti[0][2] == "perche'" and vendite[0][2] == "uscita"


def test_no_fill_reads_a_bar_before_its_signal():
    """Changing every bar up to and including the signal bar must not move the fill."""
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    df = _candele(lows=list(close * 0.995), highs=list(close * 1.005), closes=list(close))
    acquisti = [(df.index[i], float(close[i])) for i in range(10, 390, 40)]
    vendite = [(df.index[i], float(close[i])) for i in range(30, 400, 40)]
    base = pnl.maker_fills(df, acquisti, vendite)
    alterato = df.copy()
    alterato.iloc[:10, alterato.columns.get_loc("Low")] = 1.0  # bars before the first signal
    assert pnl.maker_fills(alterato, acquisti, vendite) == base


def test_the_rewritten_signals_go_straight_into_the_engine():
    df = _candele(lows=[99, 98, 99, 99, 104], highs=[101, 101, 101, 106, 106])
    acquisti, vendite, _ = pnl.maker_fills(df, [(df.index[0], 100.0)], [(df.index[3], 105.0)])
    operazioni = pnl.simulate_trading_with_commisions(acquisti, vendite, wallet=100)
    assert len(operazioni) == 1
    atteso = 100 / (100 * 1.0002) * 105 * (1 - 0.0002)
    assert operazioni[0]["Wallet_After"] == pytest.approx(atteso)


# --- the comparison with buy & hold, window by window -------------------------------------------


def _due_mesi():
    idx = pd.date_range("2024-01-01", "2024-02-29 23:00", freq="1h")
    gennaio = int((idx.month == 1).sum())
    # January 100 -> 110 (+10%), February 110 -> 99 (-10%) from January's last value
    asset = np.concatenate([np.linspace(100, 110, gennaio), np.linspace(110, 99, len(idx) - gennaio + 1)[1:]])
    return idx, asset


def test_windows_restart_from_the_previous_window_end():
    idx, asset = _due_mesi()
    finestre = pnl.finestre_contro_buy_hold(asset, asset, idx, "MS")
    assert list(finestre.index.month) == [1, 2]
    assert finestre["buy_hold_%"].iloc[0] == pytest.approx(10.0)
    assert finestre["buy_hold_%"].iloc[1] == pytest.approx(-10.0)
    assert (finestre["eccesso_%"] == 0).all()  # holding the asset is the benchmark itself


def test_capture_separates_rising_and_falling_windows():
    idx, asset = _due_mesi()
    contante = np.full(len(idx), 100.0)  # always out
    sintesi = pnl.sintesi_contro_buy_hold(pnl.finestre_contro_buy_hold(contante, asset, idx, "MS"))
    assert sintesi["cattura_rialzi"] == pytest.approx(0.0)
    assert sintesi["cattura_ribassi"] == pytest.approx(0.0)
    assert sintesi["finestre_vinte_%"] == pytest.approx(50.0)  # loses January, wins February


def test_calmar_is_growth_per_point_of_drawdown():
    idx = pd.date_range("2024-01-01", periods=731, freq="1D")
    equity = np.linspace(100, 200, 731)
    equity[365] = equity[364] * 0.9
    valore = pnl.calmar(equity, idx)
    cagr, _, _ = pnl.annualised(equity, idx)
    assert valore == pytest.approx(cagr / pnl.drawdown(equity))


def test_a_fill_on_the_bar_of_the_opposite_signal_stands():
    """The limit fills inside bar 1, before the close that makes the exit signal: the trade exists.

    Dropping it read the future -- it removed exactly the trades that reverse at once, the losers --
    and made the maker execution beat the gross one on a random walk."""
    df = _candele(lows=[99, 98, 99, 99], highs=[101, 101, 103, 103], closes=[100, 99, 100, 100])
    acquisti, vendite, conti = pnl.maker_fills(df, [(df.index[0], 100.0)], [(df.index[1], 99.0)])
    assert acquisti == [(df.index[1], 100.0)]
    assert vendite == [(df.index[2], 99.0)]
    assert conti["ingressi_caduti"] == 0
