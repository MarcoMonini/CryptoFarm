"""The candles in memory: load, append, reload on a hole or when stale, empty on a bad check (§3.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fake_okx import QUINDICI, FakeOkx
from okxbot.candele import GRAZIA_MS, ErroreCandele, Serie

INST = "BTC-USD_UM_XPERP-310404"


def mercato(n: int = 2000, inizio: str = "2026-11-01") -> pd.DataFrame:
    rng = np.random.default_rng(1)
    c = 100_000 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame(
        {"Open": o, "High": np.maximum(o, c) * 1.001, "Low": np.minimum(o, c) * 0.999, "Close": c},
        index=pd.date_range(inizio, periods=n, freq="15min"),
    )


def ms(t) -> int:
    return int(pd.Timestamp(t).value // 1_000_000)


@pytest.fixture
def okx() -> FakeOkx:
    df = mercato()
    # The clock 5 minutes into the candle at row 1600: rows up to 1599 are confirmed.
    return FakeOkx({INST: df}, ora_ms=ms(df.index[1600]) + 5 * 60_000)


def test_first_load_takes_1439_confirmed_rows_and_the_forming_one(okx: FakeOkx) -> None:
    s = Serie.quindici(INST)
    assert s.aggiorna(okx, okx.ora_ms)
    assert len(s.confermate) == 1439
    assert s.confermate.index[-1] == okx.mercati[INST].index[1599]
    assert s.in_formazione.name == okx.mercati[INST].index[1600]
    assert sum(1 for c in okx.chiamate if c[0] == "candele") == 5  # pages of 300


def test_a_normal_cycle_asks_two_rows_and_appends_the_new_close(okx: FakeOkx) -> None:
    s = Serie.quindici(INST)
    s.aggiorna(okx, okx.ora_ms)
    okx.chiamate.clear()
    assert not s.aggiorna(okx, okx.ora_ms + 10_000)  # same candle: nothing new
    okx.ora_ms += QUINDICI
    assert s.aggiorna(okx, okx.ora_ms)
    assert s.confermate.index[-1] == okx.mercati[INST].index[1600] and len(s.confermate) == 1439
    assert [c[3] for c in okx.chiamate] == [2, 2]


def test_a_hole_reloads_the_whole_series(okx: FakeOkx) -> None:
    s = Serie.quindici(INST)
    s.aggiorna(okx, okx.ora_ms)
    okx.ora_ms += 3 * QUINDICI  # two closes missed: the two newest rows do not join the memory
    okx.chiamate.clear()
    assert s.aggiorna(okx, okx.ora_ms)
    assert s.confermate.index[-1] == okx.mercati[INST].index[1602]
    assert len(okx.chiamate) == 1 + 5


def test_stale_memory_fails_and_is_emptied(okx: FakeOkx) -> None:
    s = Serie.quindici(INST)
    s.aggiorna(okx, okx.ora_ms)
    with pytest.raises(ErroreCandele, match="expected"):
        s.controlla(okx.ora_ms + 2 * QUINDICI)
    # Inside the grace period the previous candle is still accepted, and the new one is not decided yet.
    chiusura = (okx.ora_ms // QUINDICI + 1) * QUINDICI
    s.controlla(chiusura + GRAZIA_MS - 1)
    assert s.in_attesa(chiusura + GRAZIA_MS - 1)


def test_an_impossible_candle_empties_the_series(okx: FakeOkx) -> None:
    okx.mercati[INST].iloc[1500, okx.mercati[INST].columns.get_loc("Low")] = 1e9
    s = Serie.quindici(INST)
    with pytest.raises(ErroreCandele, match="impossible"):
        s.aggiorna(okx, okx.ora_ms)
    assert s.confermate.empty


def test_too_few_rows_fail() -> None:
    df = mercato(n=500)
    okx = FakeOkx({INST: df}, ora_ms=ms(df.index[-1]) + 60_000)
    with pytest.raises(ErroreCandele, match="at least 1200"):
        Serie.quindici(INST).aggiorna(okx, okx.ora_ms)


def test_the_daily_series_is_1dutc_with_300_rows() -> None:
    giorni = pd.date_range("2025-01-01", periods=400, freq="1D")
    df = pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5}, index=giorni)
    okx = FakeOkx({"BTC-USDT": df}, ora_ms=ms(giorni[350]) + 3_600_000)
    s = Serie.giornaliera()
    s.aggiorna(okx, okx.ora_ms)
    assert len(s.confermate) == 299 and s.confermate.index[-1] == giorni[349]
    assert okx.chiamate[0][2] == "1Dutc"
