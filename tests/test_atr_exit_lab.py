"""The exits bench: its self-check, and the choices it is not allowed to drift away from.

Everything in `.claude/docs/atr-bands-exits.md` §6 that was fixed *before* the run — the baseline,
the periods, the class threshold — is pinned here, so moving it has to be a deliberate edit instead
of a quiet one. On this project that matters more than usual: the measured lesson is that choosing
parameters on the past transfers worse than not choosing (ρ = −0.69 on the rotation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cryptofarm.trading import exit_conditions as ec
from scripts import atr_exit_lab as lab


def test_selfcheck() -> None:
    lab._selfcheck()


def test_the_baseline_is_the_one_the_user_froze() -> None:
    """KAMA 96 (24 h at 15m), ATR 32 (8 h), multiplier 3, chosen by calendar duration, not fitted."""
    assert lab.BASE == dict(ema_window=96, atr_window=32, atr_multiplier=3.0)
    assert lab.ARGOMENTI["kama_window"] == lab.BASE["ema_window"]
    assert lab.ARGOMENTI["atr_window"] == lab.BASE["atr_window"]
    assert lab.ARGOMENTI["atr_multiplier"] == lab.BASE["atr_multiplier"]
    assert (lab.ARGOMENTI["kama_pow1"], lab.ARGOMENTI["kama_pow2"]) == (2, 30)
    assert lab.ESECUZIONE == "precedente"


def test_the_periods_and_the_class_threshold_are_the_declared_ones() -> None:
    assert lab.PERIODI["scoperta"] == ("2021-01-01", "2024-01-01")
    assert lab.PERIODI["convalida"] == ("2024-01-01", "2026-08-19")
    assert lab.PERIODI["avanti"] == ("2026-08-19", None)
    assert lab.QUANTILE_GRANDI == 0.10  # a large loser is the worst 10%, decided by the user
    assert lab.CONFERMA == "ETHUSDT"  # the untouched asset of §6, read once after the choice


def test_the_grid_is_forty_five_cells_over_eleven_conditions() -> None:
    """45 and not the 40 first written: C2b's range was extended to the levels the winners' MAE
    distribution points at, which is what §3 says must choose it (p5 = -8.7, p1 = -15.4 ATR0)."""
    assert len(ec.CONDIZIONI) == 11
    assert sum(len(c.celle()) for c in ec.CONDIZIONI) == 45
    assert ec.PER_NOME["C2b"].griglia["profondita"][-1] == 24.0
    assert "C10" not in ec.PER_NOME  # partial exits, excluded by the user


def test_the_warm_up_covers_three_kama_windows() -> None:
    assert lab.RISCALDAMENTO == 3 * max(lab.BASE["ema_window"], lab.BASE["atr_window"])


def test_a_taker_exit_is_folded_into_the_price_so_one_fee_engine_pays_it() -> None:
    """The fee differs by leg and `simulate_trading_with_commisions` knows one. The difference goes
    into the exit price, the trick `pnl.maker_fills` already uses for its taker fallback."""
    frame = lab.add_technical_indicator(lab.cammino_senza_deriva(4000, 5), con_psar=False, **lab.BASE)
    libro = lab.libro(frame, primo=lab.RISCALDAMENTO)
    base = lab.operazioni(libro)
    sempre = ec.Condizione("SEMPRE", {}, lambda ctx, gamba: np.ones(len(gamba.barre), dtype=bool))
    fuochi = lab.accensioni(libro, lab.contesto(libro), sempre, {})
    con_uscita = lab.operazioni(libro, fuochi)
    assert len(con_uscita) == len(base)
    # A market exit pays taker where the baseline paid maker, so the recorded price is lower than
    # the open it filled at, by exactly the fee difference.
    j = next(iter(fuochi))
    atteso = fuochi[j].prezzo * (1 - (ec.TAKER_FEE_PERCENT - ec.FEE_PERCENT) / 100)
    assert con_uscita[j]["Sell_Price"] == pytest.approx(atteso)


def test_the_windows_tile_the_period_and_never_end_inside_a_trade() -> None:
    frame = lab.add_technical_indicator(lab.cammino_senza_deriva(30_000, 9), con_psar=False, **lab.BASE)
    libro = lab.libro(frame, primo=lab.RISCALDAMENTO)
    ops = lab.operazioni(libro)
    finestre = lab.finestre_estese(frame.index, ops)
    assert len(finestre) > 2, "the walk must span several quarters, or the rule is untested"
    assert finestre[0][0] == frame.index[0]
    assert finestre[-1][1] == frame.index[-1]
    assert all(a[1] == b[0] for a, b in zip(finestre, finestre[1:]))
    for _, fine in finestre[:-1]:
        assert not any(o["Buy_Time"] <= fine < o["Sell_Time"] for o in ops)


def test_a_window_that_ends_flat_keeps_its_nominal_date() -> None:
    indice = pd.date_range("2021-01-01", periods=400, freq="1D", name="Open time")
    ops = [{"Buy_Time": indice[10], "Sell_Time": indice[20]}]
    finestre = lab.finestre_estese(indice, ops)
    assert finestre[0][1] == pd.Timestamp("2021-04-01"), "no open trade there: the nominal boundary"


def test_a_window_holding_an_open_trade_extends_to_its_exit() -> None:
    indice = pd.date_range("2021-01-01", periods=400, freq="1D", name="Open time")
    ops = [{"Buy_Time": pd.Timestamp("2021-03-20"), "Sell_Time": pd.Timestamp("2021-04-15")}]
    finestre = lab.finestre_estese(indice, ops)
    assert finestre[0][1] == pd.Timestamp("2021-04-15")
    assert finestre[1][0] == pd.Timestamp("2021-04-15"), "the next window starts at that close"


def test_wilson_brackets_the_share_and_widens_as_the_sample_shrinks() -> None:
    basso, alto = lab.wilson(9, 45)
    assert basso < 20 < alto
    assert alto - basso > 20, "at n = 45 the interval is about +-15 points, as §6 says"
    largo = lab.wilson(90, 450)
    assert (largo[1] - largo[0]) < (alto - basso)
    assert np.isnan(lab.wilson(0, 0)[0])
