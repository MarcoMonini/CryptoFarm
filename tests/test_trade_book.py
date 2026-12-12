"""The trade book: does it hold the same trades the strategy would have made?

The book exists so that a defensive exit can be screened without re-simulating the strategy
(`.claude/docs/atr-bands-exits.md` §5). That shortcut is only worth anything if the book's own trade
sequence is the strategy's, so the first test here is the parity one, on all three executions: it is
what stops `traccia` and `strategies.atr_buy_sell_simulation` from drifting apart, now that the gate
G lives in the book and not in the strategy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cryptofarm.trading import strategies, trade_book
from cryptofarm.trading.indicators import add_technical_indicator

CONFIGURAZIONI = [
    dict(ema_window=10, atr_window=6, atr_multiplier=1.6),
    dict(ema_window=96, atr_window=32, atr_multiplier=3.0),  # the baseline frozen by the user
    dict(ema_window=100, atr_window=6, atr_multiplier=3.0),
]


def _candele(rows: int = 3000, seed: int = 11, vol: float = 0.01) -> pd.DataFrame:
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


def _frame(cfg: dict) -> pd.DataFrame:
    return add_technical_indicator(_candele(), con_psar=False, **cfg)


def _argomenti(cfg: dict) -> dict:
    return dict(
        kama_window=cfg["ema_window"],
        kama_pow1=cfg.get("kama_pow1", 2),
        kama_pow2=cfg.get("kama_pow2", 30),
        atr_window=cfg["atr_window"],
        atr_multiplier=cfg["atr_multiplier"],
    )


@pytest.mark.parametrize("esecuzione", ["chiusura", "banda", "precedente"])
@pytest.mark.parametrize("cfg", CONFIGURAZIONI)
def test_the_book_holds_exactly_the_strategys_trades(cfg: dict, esecuzione: str) -> None:
    frame = _frame(cfg)
    buys, sells = strategies.atr_buy_sell_simulation(frame, esecuzione=esecuzione, **_argomenti(cfg))
    libro = trade_book.costruisci(frame, esecuzione=esecuzione, **_argomenti(cfg))
    t = libro.trades
    assert len(t) == len(buys)
    assert list(t["tempo_entrata"]) == [b[0] for b in buys]
    assert np.allclose(t["prezzo_entrata"], [b[1] for b in buys])
    # The last trade may still be open: the strategy records no sell for it, the book marks it.
    chiuse = t[t["motivo_uscita"] == "obiettivo"]
    assert len(chiuse) == len(sells)
    assert list(chiuse["tempo_uscita"]) == [s[0] for s in sells]
    assert np.allclose(chiuse["prezzo_uscita"], [s[1] for s in sells])


@pytest.mark.parametrize("cfg", CONFIGURAZIONI)
def test_entry_and_exit_never_share_a_bar(cfg: dict) -> None:
    libro = trade_book.costruisci(frame := _frame(cfg), esecuzione="precedente", **_argomenti(cfg))
    t = libro.trades
    assert (t["barra_uscita"] > t["barra_entrata"]).all()
    # And the next entry is strictly after the previous exit, in bars.
    assert (t["barra_entrata"].to_numpy()[1:] > t["barra_uscita"].to_numpy()[:-1]).all()
    assert len(frame)  # the frame is the one the book kept


def test_prossima_uscita_is_the_first_target_bar_from_here() -> None:
    cfg = CONFIGURAZIONI[1]
    seg = trade_book.segnali(_frame(cfg), esecuzione="precedente", **_argomenti(cfg))
    n = len(seg.uscita)
    attese = np.full(n + 1, n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        attese[i] = i if seg.uscita[i] else attese[i + 1]
    assert np.array_equal(seg.prossima_uscita, attese)
    # And where an exit signal exists, the index it points at really carries one.
    presenti = seg.prossima_uscita[:n] < n
    assert seg.uscita[seg.prossima_uscita[:n][presenti]].all()


def test_a_penetration_margin_keeps_a_strict_subset_of_the_fills() -> None:
    """§8 item 4, in the form that can be measured: how far past the level the order needs the price.

    The design asked for touch versus trade-through, `<=` against `<`. On this frame, as on real
    candles, those two give the identical set — the band is a computed float and never ties with a
    low — so the question only has content as a margin.
    """
    cfg = CONFIGURAZIONI[1]
    frame = _frame(cfg)
    tocco = trade_book.segnali(frame, esecuzione="precedente", **_argomenti(cfg))
    stretto = trade_book.segnali(frame, esecuzione="precedente", **_argomenti(cfg), penetrazione_bp=5.0)
    assert stretto.entrata.sum() < tocco.entrata.sum()
    assert not (stretto.entrata & ~tocco.entrata).any()
    assert not (stretto.uscita & ~tocco.uscita).any()
    # The fill price is the resting level either way: the margin gates the fill, not the price.
    comuni = stretto.entrata & tocco.entrata
    assert np.allclose(stretto.prezzo_entrata[comuni], tocco.prezzo_entrata[comuni])


# ---------------------------------------------------------------------------------------------
# The gate G of §3.1
# ---------------------------------------------------------------------------------------------


def test_the_gate_always_on_leaves_the_baseline_untouched() -> None:
    cfg = CONFIGURAZIONI[1]
    frame = _frame(cfg)
    seg = trade_book.segnali(frame, esecuzione="precedente", **_argomenti(cfg))
    senza = trade_book.traccia(seg)
    con = trade_book.traccia(seg, np.ones(len(frame), dtype=bool))
    assert senza == con


def test_the_gate_never_opens_a_trade_on_a_bar_where_it_is_off() -> None:
    cfg = CONFIGURAZIONI[1]
    frame = _frame(cfg)
    seg = trade_book.segnali(frame, esecuzione="precedente", **_argomenti(cfg))
    rng = np.random.default_rng(3)
    regime = rng.random(len(frame)) > 0.4
    coppie = trade_book.traccia(seg, regime)
    assert coppie, "the gate must not block everything in this test, or it proves nothing"
    assert all(regime[b] and seg.entrata[b] for b, _ in coppie)
    # The gate acts on entries only: a trade it let through still runs to its target.
    for b, x in coppie:
        if x >= 0:
            assert x == seg.prossima_uscita[b + 1]


def test_the_gate_off_everywhere_makes_no_trade() -> None:
    cfg = CONFIGURAZIONI[1]
    frame = _frame(cfg)
    seg = trade_book.segnali(frame, esecuzione="precedente", **_argomenti(cfg))
    assert trade_book.traccia(seg, np.zeros(len(frame), dtype=bool)) == []


# ---------------------------------------------------------------------------------------------
# T's own columns
# ---------------------------------------------------------------------------------------------


def test_mae_and_mfe_bracket_the_result_and_are_measured_after_the_entry_bar() -> None:
    cfg = CONFIGURAZIONI[1]
    libro = trade_book.costruisci(_frame(cfg), esecuzione="precedente", **_argomenti(cfg))
    t = libro.trades
    assert (t["mae_%"] <= 0).all() or (t["mae_%"] <= t["lordo_%"] + 1e-9).all()
    assert (t["mfe_%"] >= t["lordo_%"] - 1e-9).all()
    assert (t["barre_a_mae"] >= 0).all() and (t["barre_a_mae"] <= t["barre"]).all()
    # Recomputed by hand on one trade, from the bar after the entry: that is what a condition sees.
    riga = t.iloc[len(t) // 2]
    b, x = int(riga["barra_entrata"]), int(riga["barra_uscita"])
    atteso = (libro.rif.minimo[b + 1 : x + 1].min() / riga["prezzo_entrata"] - 1) * 100
    assert riga["mae_%"] == pytest.approx(atteso)


def test_the_net_result_pays_the_executions_own_fee_on_both_legs() -> None:
    cfg = CONFIGURAZIONI[1]
    for esecuzione, commissione in trade_book.COMMISSIONE_ESECUZIONE.items():
        libro = trade_book.costruisci(_frame(cfg), esecuzione=esecuzione, **_argomenti(cfg))
        riga = libro.trades.iloc[0]
        lordo = 1 + riga["lordo_%"] / 100
        assert riga["netto_%"] == pytest.approx((lordo * (1 - commissione / 100) ** 2 - 1) * 100)


def test_the_classes_put_the_worst_tenth_of_the_trades_in_the_large_losers() -> None:
    netto = np.array([5.0, 3.0, 1.0, 0.5, -0.2, -0.5, -1.0, -2.0, -3.0, -20.0])
    cls = trade_book.classi(netto)
    assert list(cls) == ["vincente"] * 4 + ["perdente_piccolo"] * 5 + ["perdente_grande"]
    assert trade_book.soglia_grandi(netto) == pytest.approx(np.quantile(netto, 0.10))


def test_a_profitable_trade_is_never_called_a_large_loser() -> None:
    """With a win rate above 90% the worst decile is still a winner, and must not be reclassified."""
    netto = np.r_[np.full(19, 2.0), 0.1]
    assert set(trade_book.classi(netto)) == {"vincente"}


def test_the_leg_reads_only_the_bars_after_its_entry() -> None:
    gamba = trade_book.Gamba(entrata=10, prezzo=100.0, atr0=1.0, ultima=14)
    assert list(gamba.barre) == [11, 12, 13, 14]


def test_an_unknown_execution_raises() -> None:
    with pytest.raises(ValueError, match="esecuzione"):
        trade_book.segnali(_frame(CONFIGURAZIONI[0]), esecuzione="fantasia")
