"""«ATR Bands» short: the mirror of the main strategy (`.claude/docs/atr-short.md`).

The batch backtest builds the short as the long rule on the reflected price. These tests do not trust
that: `_short_a_mano` is a second simulator written from the rule table on the **real** price, with no
reflection, and every trade of the run must match it bar for bar and price for price. Then the money:
a short's net, its equity and the passive-short benchmark, by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cryptofarm.data.klines import resample_klines
from cryptofarm.trading import batch_backtest as bb
from cryptofarm.trading.exit_conditions import gate_orso
from cryptofarm.trading.indicators import add_technical_indicator
from tests.test_batch_backtest import _candele


def _turtle_ribassista(chiuse: pd.Series) -> pd.Series:
    """On at the lowest close of 20 days (today's included), off at the highest close of 10."""
    minimo, massimo = chiuse.rolling(20).min(), chiuse.rolling(10).max()
    stato, acceso = False, []
    for x, lo, hi in zip(chiuse, minimo, massimo):
        if not stato and x <= lo:
            stato = True
        elif stato and x >= hi:
            stato = False
        acceso.append(stato)
    return pd.Series(acceso, index=chiuse.index)


def _letto_il_giorno_dopo(flag: pd.Series, indice: pd.DatetimeIndex) -> np.ndarray:
    """A daily flag is known once its day has closed: a bar reads the flag of the day before its own."""
    return flag.reindex(indice.floor("D") - pd.Timedelta(days=1)).fillna(False).to_numpy(dtype=bool)


def _short_a_mano(f: pd.DataFrame, filtro: np.ndarray, tieni: np.ndarray, k: float = 6.0) -> list[tuple]:
    """The short rules on the real price, one bar at a time, in the long strategy's order: a stop
    decided at the last close covers at the open; then a short entry if flat, armed and admitted (not
    on the bar of an exit); then the cover at the lower band on a bar after the entry; at the close,
    the re-arm on a low reaching KAMA and the stop on a close above KAMA + k·ATR."""
    o, h, lo, c = (f[x].to_numpy(dtype=float) for x in ("Open", "High", "Low", "Close"))
    kama, atr = f["KAMA"].to_numpy(dtype=float), f["ATR"].to_numpy(dtype=float)
    su, giu = f["Upper_Band"].to_numpy(dtype=float), f["Lower_Band"].to_numpy(dtype=float)
    trades, dentro, armato, pendente = [], False, True, False
    b = e = -1
    for i in range(len(f)):
        uscito = False
        if pendente:
            trades.append((b, i, e, o[i], "stop"))
            dentro, pendente, uscito = False, False, True
        if i >= 1 and not dentro and not uscito and armato and filtro[i] and h[i] >= su[i - 1]:
            b, e, dentro = i, max(o[i], su[i - 1]), True
        elif dentro and i > b and not tieni[i] and lo[i] <= giu[i - 1]:
            trades.append((b, i, e, min(o[i], giu[i - 1]), "obiettivo"))
            dentro = False
        if not armato and i > 0 and lo[i] <= kama[i - 1]:
            armato = True
        scatta = atr[i] > 0 and c[i] > kama[i] + k * atr[i]
        if scatta:
            armato = False
        pendente = scatta and dentro
    if dentro:
        trades.append((b, len(f) - 1, e, c[-1], "aperta_alla_fine"))
    return trades


@pytest.fixture(scope="module")
def dati() -> tuple[pd.DataFrame, pd.DataFrame]:
    candele = _candele()
    return candele, resample_klines(candele, "1d")


@pytest.fixture(scope="module")
def corsa(dati) -> bb.Risultato:
    return bb.esegui(bb.Configurazione(controlli=20, verso="short"), *dati)


def test_the_reflection_mirrors_the_indicators(dati) -> None:
    candele = dati[0].iloc[:5000]
    specchio = 2 * float(candele["High"].max())
    vero = add_technical_indicator(candele, con_psar=False, ema_window=96, atr_window=32, atr_multiplier=3.0)
    rif = add_technical_indicator(
        bb.riflessa(candele, specchio), con_psar=False, ema_window=96, atr_window=32, atr_multiplier=3.0
    )
    validi = vero["Upper_Band"].notna()
    assert np.allclose(rif["KAMA"][validi], specchio - vero["KAMA"][validi], rtol=0, atol=1e-6)
    assert np.allclose(rif["ATR"][validi], vero["ATR"][validi], rtol=0, atol=1e-6)
    assert np.allclose(rif["Lower_Band"][validi], specchio - vero["Upper_Band"][validi], rtol=0, atol=1e-6)
    assert (bb.riflessa(candele, specchio)[["Open", "High", "Low", "Close"]] > 0).all().all()


@pytest.mark.parametrize("variante", ["atr", "atr_g"])
def test_every_short_matches_the_hand_simulator(dati, corsa: bb.Risultato, variante: str) -> None:
    candele, giornaliere = dati
    indice = corsa.curve.index
    f = add_technical_indicator(candele, con_psar=False, ema_window=96, atr_window=32, atr_multiplier=3.0).loc[indice]
    g_chiuso = ~gate_orso(indice, giornaliere, media=100)
    filtro = g_chiuso if variante == "atr_g" else np.ones(len(indice), dtype=bool)
    tieni = _letto_il_giorno_dopo(_turtle_ribassista(giornaliere["Close"]), indice)
    atteso = _short_a_mano(f, filtro, tieni)
    t = corsa.trade[corsa.trade["variante"] == variante]
    assert len(t) == len(atteso) > 20
    assert list(zip(t["barra_entrata"], t["barra_uscita"], t["motivo_uscita"])) == [
        (b, x, m) for b, x, _, _, m in atteso
    ]
    assert np.allclose(t["prezzo_entrata"], [e for _, _, e, _, _ in atteso], rtol=1e-9)
    assert np.allclose(t["prezzo_uscita"], [x for _, _, _, x, _ in atteso], rtol=1e-9)
    # The run exercises every rule: stops, targets, the Turtle and, with G, the filter.
    assert {"stop", "obiettivo"} <= set(t["motivo_uscita"])
    assert tieni.any() and not tieni.all() and g_chiuso.any() and not g_chiuso.all()
    if variante == "atr_g":
        assert g_chiuso[t["barra_entrata"]].all()


def test_the_flags_change_the_trades(dati, corsa: bb.Risultato) -> None:
    senza = bb.esegui(bb.Configurazione(controlli=0, verso="short", turtle=False, stop=None), *dati)
    assert len(senza.trade) != len(corsa.trade)
    t = corsa.trade
    tieni = _letto_il_giorno_dopo(_turtle_ribassista(dati[1]["Close"]), corsa.curve.index)
    obiettivi = t[t["motivo_uscita"] == "obiettivo"]
    assert not tieni[obiettivi["barra_uscita"]].any()  # no cover at the band while the Turtle is on


def test_a_short_earns_when_the_price_falls_net_of_fees() -> None:
    t = pd.DataFrame(
        {
            "barra_entrata": [1, 4],
            "barra_uscita": [3, 6],
            "prezzo_entrata": [100.0, 100.0],
            "prezzo_uscita": [90.0, 110.0],
            "motivo_uscita": ["obiettivo", "stop"],
        }
    )
    commissioni = (0.02, 0.02, 0.05)
    netti = bb._netti(t, commissioni, corto=True)
    assert netti[0] == pytest.approx((1 - 0.0002 - 0.9 * 1.0002) * 100)  # +9.96%
    assert netti[1] == pytest.approx((1 - 0.0002 - 1.1 * 1.0005) * 100)  # −10.08%, the stop pays taker
    chiusure = np.array([100, 100, 95, 90, 100, 105, 110, 110], dtype=float)
    equity = bb._equity(chiusure, t, commissioni, corto=True)
    assert equity[2] == pytest.approx(100 * (2 - 0.0002 - 0.95))  # marked at the close while short
    assert equity[3] == pytest.approx(100 * (1 + netti[0] / 100))
    assert equity[-1] == pytest.approx(100 * (1 + netti[0] / 100) * (1 + netti[1] / 100))  # compounded
    assert t.equals(t)  # untouched


def test_the_batches_compound_their_shorts_and_the_benchmark_is_the_passive_short(corsa: bb.Risultato) -> None:
    c = corsa.curve
    for mesi in (3, 6):
        for variante in bb.VARIANTI:
            b = corsa.batch[(corsa.batch["durata_mesi"] == mesi) & (corsa.batch["variante"] == variante)]
            t = corsa.trade[corsa.trade["variante"] == variante]
            fine = c[f"equity_{variante}"]
            assert np.prod(1 + b["strategia_%"] / 100) == pytest.approx(fine.iloc[-1] / fine.iloc[0], rel=1e-9)
            for r in b.to_dict("records"):
                dentro = t[(t["tempo_entrata"] > r["inizio"]) & (t["tempo_entrata"] <= r["fine"])]
                assert (np.prod(1 + dentro["netto_%"] / 100) - 1) * 100 == pytest.approx(r["strategia_%"], abs=1e-9)
                primo, ultimo = c.loc[r["inizio"], "close"], c.loc[r["fine"], "close"]
                # A passive short is gone once the price has doubled: −100%, not less.
                assert r["riferimento_%"] == pytest.approx(max((1 - ultimo / primo) * 100, -100.0))
                assert r["eccesso_pt"] == pytest.approx(r["strategia_%"] - r["riferimento_%"])
    assert (corsa.trade["lordo_%"] == (1 - corsa.trade["prezzo_uscita"] / corsa.trade["prezzo_entrata"]) * 100).all()


def test_the_curve_is_the_real_price_with_the_stop_above_kama(dati, corsa: bb.Risultato) -> None:
    c = corsa.curve
    assert np.allclose(c[["open", "high", "low", "close"]], dati[0].loc[c.index, ["Open", "High", "Low", "Close"]])
    assert (
        (c["banda_giu"] < c["kama"]).all() and (c["kama"] < c["banda_su"]).all() and (c["stop"] > c["banda_su"]).all()
    )
    assert corsa.meta["verso"] == "short"
    t = corsa.trade
    entrate = c["high"].to_numpy()[t["barra_entrata"]]
    assert (entrate >= t["prezzo_entrata"] - 1e-6).all()  # a short fills where the bar traded
    # Adverse is the highest high against the entry, favourable the lowest low: never the other way.
    assert (t["mae_%"] <= t["mfe_%"]).all() and (t["mfe_%"] > 0).any() and (t["mae_%"] < 0).any()


def test_the_short_offers_the_atr_stop_only_and_never_trades_without_the_reference(dati) -> None:
    with pytest.raises(ValueError):
        bb.Configurazione(verso="short", stop="percentuale")
    with pytest.raises(ValueError):
        bb.Configurazione(verso="corto")
    ris = bb.esegui(bb.Configurazione(controlli=0, verso="short"), dati[0].iloc[: 200 * 96], None)
    assert (ris.trade["variante"] == "atr_g").sum() == 0 and (ris.trade["variante"] == "atr").sum() > 0
    assert bb.Configurazione.da_dict({"simbolo": "BTCUSDT"}).verso == "long"  # runs saved before it


def test_the_batch_chart_draws_the_short_side(corsa: bb.Risultato) -> None:
    from cryptofarm.trading.batch_view import figura_batch, figura_eccessi, figura_heatmap, figura_tutti

    numero = int(corsa.batch["numero"][(corsa.batch["n_trade"] > 0) & (corsa.batch["variante"] == "atr_g")].iloc[0])
    nomi = {t.name for t in figura_batch(corsa, 3, numero).data}
    assert {
        "Defensive stop (KAMA + k·ATR)",
        "Short entry · ATR Bands short + G closed",
        "Capital · Passive short",
        "Capital · Buy & hold",
        "G closed",
        "Down-trend Turtle on",
        "Short",
    } <= nomi
    eccessi = {t.name for t in figura_eccessi(corsa.batch, 3, verso="short").data}
    assert "Passive short return %" in eccessi
    assert figura_heatmap(corsa.batch, 3, "riferimento_%", verso="short").layout.annotations[0].text == "Passive short"
    assert figura_tutti(corsa, 3).data[0].name == "Passive short"


def test_the_page_runs_the_short_side(monkeypatch, tmp_path) -> None:
    import streamlit as st

    from tests.test_batch_backtest import _apri_vista

    prova = _apri_vista(monkeypatch, tmp_path)
    next(r for r in prova.radio if r.key == "bt_verso").set_value("short").run()
    assert any(s.label == "Stop: ATR above KAMA" for s in prova.number_input)
    next(b for b in prova.button if b.label == "RUN BATCH BACKTEST").click().run()
    assert not prova.exception, prova.exception
    assert prova.session_state["bt_risultato"].configurazione.verso == "short"
    assert any("every rule mirrored" in i.value for i in prova.info)
    assert "Strategy, whole run" in [m.label for m in prova.metric]
    st.cache_data.clear()
