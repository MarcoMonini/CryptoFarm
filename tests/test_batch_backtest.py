"""The batch backtest: the windows, the run, saving, the command line and the page view.

What is pinned, because each is a rule agreed with the user and easy to break without noticing:

- a batch holding an open trade is **extended until the trade closes**, for either variant, and the
  next batch starts there; buy & hold is measured on the same dates;
- the batches **chain**: compounding them gives back the whole curve, for every batch length;
- the run starts when **every** indicator exists, the gate's daily mean included, so the two
  variants start on the same bar and no batch is "won" by an indicator that cannot speak yet;
- G blocks entries only, and the `atr` rows say which of its trades G kept out of;
- a flat batch while holding loses is **won**.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from cryptofarm import paths
from cryptofarm.data.klines import resample_klines
from cryptofarm.trading import batch_backtest as bb
from cryptofarm.trading import config, strategies
from cryptofarm.trading.pnl import batch_estesi, etichetta_batch

# --- the windows --------------------------------------------------------------------------------


def _indice(inizio: str = "2018-01-01", giorni: int = 400, freq: str = "1h") -> pd.DatetimeIndex:
    return pd.date_range(inizio, periods=giorni * 24, freq=freq, name="Open time")


def test_flat_batches_close_on_the_calendar_quarters() -> None:
    indice = _indice()
    batch = batch_estesi(indice, 3, [])
    assert [b["etichetta"] for b in batch][:5] == ["2018-Q1", "2018-Q2", "2018-Q3", "2018-Q4", "2019-Q1"]
    assert not any(b["esteso"] for b in batch)
    # the nominal end is the last bar opening before the boundary: its close is the boundary price
    assert indice[batch[0]["fine"]] == pd.Timestamp("2018-03-31 23:00")
    assert all(a["fine"] == b["inizio"] for a, b in zip(batch, batch[1:]))
    assert batch[0]["inizio"] == 0 and batch[-1]["fine"] == len(indice) - 1


def test_six_months_are_halves() -> None:
    batch = batch_estesi(_indice(), 6, [])
    assert [b["etichetta"] for b in batch][:3] == ["2018-H1", "2018-H2", "2019-H1"]
    assert [b["periodo"] for b in batch][:2] == [1, 2]


def test_a_trade_open_at_the_boundary_extends_the_batch_until_it_closes() -> None:
    indice = _indice()
    confine = int(indice.searchsorted(pd.Timestamp("2018-04-01"))) - 1
    trade = [(confine - 10, confine + 50)]
    batch = batch_estesi(indice, 3, trade)
    assert batch[0]["esteso"] and batch[0]["fine"] == confine + 50
    assert batch[1]["inizio"] == confine + 50 and batch[1]["etichetta"] == "2018-Q2"
    assert not batch[1]["esteso"]


def test_the_variants_share_their_batches_and_extensions_chain() -> None:
    """One variant exits where the other is still in: the batch ends when both are flat."""
    indice = _indice()
    confine = int(indice.searchsorted(pd.Timestamp("2018-04-01"))) - 1
    a = [(confine - 5, confine + 20)]
    b = [(confine + 20, confine + 70)]  # enters on the bar the other exits
    batch = batch_estesi(indice, 3, [a, b])
    assert batch[0]["fine"] == confine + 70


def test_a_trade_still_open_at_the_end_ends_the_last_batch_at_the_last_bar() -> None:
    indice = _indice()
    confine = int(indice.searchsorted(pd.Timestamp("2018-10-01"))) - 1
    batch = batch_estesi(indice, 3, [(confine - 3, -1)])
    assert batch[-1]["fine"] == len(indice) - 1 and batch[-1]["esteso"]
    assert batch[-1]["etichetta"] == "2018-Q3"


def test_a_long_trade_swallows_whole_batches() -> None:
    indice = _indice()
    q2 = int(indice.searchsorted(pd.Timestamp("2018-04-01"))) - 1
    q3 = int(indice.searchsorted(pd.Timestamp("2018-07-01"))) - 1
    batch = batch_estesi(indice, 3, [(q2 - 1, q3 + 5)])
    assert [b["etichetta"] for b in batch][:2] == ["2018-Q1", "2018-Q3"]
    assert batch[0]["fine"] == q3 + 5


def test_labels() -> None:
    assert etichetta_batch(pd.Timestamp("2021-05-03"), 3) == ("2021-Q2", 2021, 2)
    assert etichetta_batch(pd.Timestamp("2021-08-03"), 6) == ("2021-H2", 2021, 2)
    assert etichetta_batch(pd.Timestamp("2021-08-03"), 12) == ("2021", 2021, 1)
    assert etichetta_batch(pd.Timestamp("2021-08-03"), 2) == ("2021-07", 2021, 4)


# --- the run ------------------------------------------------------------------------------------


def _candele(inizio: str = "2017-08-17", giorni: int = 640, freq: str = "15min", seme: int = 5) -> pd.DataFrame:
    passi_per_giorno = int(pd.Timedelta(days=1) / pd.Timedelta(freq))
    n = giorni * passi_per_giorno
    rng = np.random.default_rng(seme)
    deriva = 0.0006 * np.sin(np.arange(n) / (passi_per_giorno * 60))  # bull and bear stretches
    chiusure = 5_000 * np.exp(
        np.cumsum(rng.normal(0, 0.006, n) * np.sqrt(96 / passi_per_giorno) + deriva / passi_per_giorno * 96)
    )
    apertura = np.r_[5_000.0, chiusure[:-1]]
    escursione = np.abs(rng.normal(0, 0.003, n)) * chiusure
    return pd.DataFrame(
        {
            "Open": apertura,
            "High": np.maximum(apertura, chiusure) + escursione,
            "Low": np.minimum(apertura, chiusure) - escursione,
            "Close": chiusure,
            "Volume": 1.0,
        },
        index=pd.date_range(inizio, periods=n, freq=freq, name="Open time"),
    )


@pytest.fixture(scope="module")
def corsa() -> bb.Risultato:
    candele = _candele()
    return bb.esegui(bb.Configurazione(controlli=20), candele, resample_klines(candele, "1d"))


def test_the_batches_chain_to_the_whole_curve(corsa: bb.Risultato) -> None:
    c = corsa.curve
    totale = c["equity_atr"].iloc[-1] / c["equity_atr"].iloc[0]
    tenuta = c["close"].iloc[-1] / c["close"].iloc[0]
    for mesi in (3, 6):
        for variante in bb.VARIANTI:
            parte = corsa.batch[(corsa.batch["durata_mesi"] == mesi) & (corsa.batch["variante"] == variante)]
            assert (parte["fine"].iloc[:-1].to_numpy() == parte["inizio"].iloc[1:].to_numpy()).all()
            composto = np.prod(1 + parte["strategia_%"] / 100)
            fine = c[f"equity_{variante}"]
            assert composto == pytest.approx(fine.iloc[-1] / fine.iloc[0], rel=1e-9)
            assert np.prod(1 + parte["buy_hold_%"] / 100) == pytest.approx(tenuta, rel=1e-9)
    assert totale > 0


def test_both_variants_are_flat_at_every_boundary(corsa: bb.Risultato) -> None:
    indice = corsa.curve.index
    for mesi in (3, 6):
        confini = corsa.batch[(corsa.batch["durata_mesi"] == mesi) & (corsa.batch["variante"] == "atr")]["fine"].iloc[
            :-1
        ]
        barre = indice.get_indexer(pd.DatetimeIndex(confini))
        for variante in bb.VARIANTI:
            t = corsa.trade[corsa.trade["variante"] == variante]
            for e in barre:
                assert not ((t["barra_entrata"] <= e) & (t["barra_uscita"] > e)).any()


def test_the_variants_share_the_batch_dates(corsa: bb.Risultato) -> None:
    b = corsa.batch
    for mesi in (3, 6):
        a = b[(b["durata_mesi"] == mesi) & (b["variante"] == "atr")]
        g = b[(b["durata_mesi"] == mesi) & (b["variante"] == "atr_g")]
        assert list(a["inizio"]) == list(g["inizio"]) and list(a["fine"]) == list(g["fine"])
        assert np.allclose(a["buy_hold_%"].to_numpy(), g["buy_hold_%"].to_numpy())


def test_the_run_starts_when_the_gate_mean_exists_and_nothing_trades_before(corsa: bb.Risultato) -> None:
    giornaliere = resample_klines(_candele(), "1d")
    primo_giorno = giornaliere.index[99] + pd.Timedelta(days=1)  # the 100th close exists at its bar's end
    inizio = pd.Timestamp(corsa.meta["run_da"])
    assert inizio < primo_giorno <= inizio + pd.Timedelta(hours=1)
    assert (corsa.trade["tempo_entrata"] > inizio).all()


def test_g_only_enters_with_the_gate_open_and_the_base_rows_count_what_it_blocks(corsa: bb.Risultato) -> None:
    t = corsa.trade
    assert t[t["variante"] == "atr_g"]["gate_all_entrata"].astype(bool).all()
    base = t[t["variante"] == "atr"]
    bloccati = base[~base["gate_all_entrata"].astype(bool)]
    assert len(bloccati) > 0
    for mesi in (3, 6):
        righe = corsa.batch[(corsa.batch["durata_mesi"] == mesi) & (corsa.batch["variante"] == "atr")]
        assert righe["bloccati_da_g"].sum() == len(bloccati)
    s = corsa.sintesi.set_index(["durata_mesi", "variante"])
    atteso = (np.prod(1 + bloccati["netto_%"] / 100) - 1) * 100
    assert s.loc[(3, "atr"), "bloccati_netto_%"] == pytest.approx(atteso)


def test_a_flat_batch_while_holding_loses_is_won(corsa: bb.Risultato) -> None:
    piatti = corsa.batch[(corsa.batch["strategia_%"] == 0) & (corsa.batch["buy_hold_%"] < 0)]
    assert len(piatti), "the synthetic market should give G at least one flat falling batch"
    assert piatti["vinto"].all()


def test_trade_net_matches_the_curve_inside_one_batch(corsa: bb.Risultato) -> None:
    """Flat at both ends, so a batch's return is exactly the product of its trades' net."""
    b = corsa.batch[(corsa.batch["durata_mesi"] == 3) & (corsa.batch["variante"] == "atr")]
    t = corsa.trade[corsa.trade["variante"] == "atr"]
    for r in b.to_dict("records"):
        dentro = t[(t["tempo_entrata"] > r["inizio"]) & (t["tempo_entrata"] <= r["fine"])]
        assert (np.prod(1 + dentro["netto_%"] / 100) - 1) * 100 == pytest.approx(r["strategia_%"], abs=1e-9)


def test_the_execution_fee_and_the_open_trade_fee() -> None:
    assert bb.Configurazione().commissioni == (0.02, 0.02, 0.05)
    assert bb.Configurazione(esecuzione="chiusura").commissioni == (0.05, 0.05, 0.05)
    assert bb.Configurazione(commissione=0.1).commissioni == (0.1, 0.1, 0.1)
    with pytest.raises(ValueError):
        bb.Configurazione(durate=(5,))
    with pytest.raises(ValueError):
        bb.Configurazione(esecuzione="mercato")


def test_without_the_daily_reference_g_never_trades() -> None:
    ris = bb.esegui(bb.Configurazione(controlli=0), _candele(giorni=200), None)
    assert not ris.meta["gate_disponibile"]
    assert (ris.trade["variante"] == "atr_g").sum() == 0
    assert (ris.trade["variante"] == "atr").sum() > 0


def test_a_later_start_uses_the_earlier_candles_as_warm_up() -> None:
    candele = _candele()
    ris = bb.esegui(
        bb.Configurazione(inizio="2018-07-01", fine="2018-12-31", controlli=0), candele, resample_klines(candele, "1d")
    )
    assert pd.Timestamp(ris.meta["run_da"]) == pd.Timestamp("2018-06-30 23:45")
    assert pd.Timestamp(ris.meta["run_a"]) == pd.Timestamp("2018-12-31 23:45")
    assert list(ris.batch[(ris.batch["durata_mesi"] == 3) & (ris.batch["variante"] == "atr")]["etichetta"]) == [
        "2018-Q3",
        "2018-Q4",
    ]


def test_save_and_read_back(tmp_path, corsa: bb.Risultato) -> None:
    cartella = bb.salva(corsa, tmp_path / "run")
    assert {p.name for p in cartella.iterdir()} == {
        bb.FILE_META,
        bb.FILE_BATCH,
        bb.FILE_TRADE,
        bb.FILE_SINTESI,
        bb.FILE_CURVE,
        bb.FILE_REPORT,
    }
    letto = bb.carica(cartella)
    assert letto.configurazione == corsa.configurazione
    pd.testing.assert_frame_equal(letto.sintesi, corsa.sintesi, check_dtype=False)
    pd.testing.assert_frame_equal(letto.batch, corsa.batch, check_dtype=False)
    pd.testing.assert_frame_equal(letto.curve, corsa.curve, check_freq=False)
    assert "## Batches of 3 months" in (cartella / bb.FILE_REPORT).read_text()
    assert bb.elenca_run(tmp_path) == [cartella]


def test_the_summary_reads_every_trade_and_every_batch(corsa: bb.Risultato) -> None:
    s = corsa.sintesi.set_index(["durata_mesi", "variante"])
    for (mesi, variante), r in s.iterrows():
        t = corsa.trade[corsa.trade["variante"] == variante]
        b = corsa.batch[(corsa.batch["durata_mesi"] == mesi) & (corsa.batch["variante"] == variante)]
        assert r["win_rate_%"] == pytest.approx((t["netto_%"] > 0).mean() * 100)
        assert r["lordo_medio_%"] == pytest.approx(t["lordo_%"].mean())
        assert r["lordo_mediano_%"] == pytest.approx(t["lordo_%"].median())
        assert (r["win_rate_batch_min_%"], r["win_rate_batch_max_%"]) == (b["win_rate_%"].min(), b["win_rate_%"].max())
    colonne = bb.tabella_sintesi(corsa.sintesi.drop(columns=["lordo_medio_%"])).columns  # a run saved before
    assert "mean gross per trade %" in colonne


def test_the_curve_carries_the_candles_and_the_levels(corsa: bb.Risultato) -> None:
    c = corsa.curve
    candele = _candele().loc[c.index]
    assert np.allclose(c[["open", "high", "low", "close"]], candele[["Open", "High", "Low", "Close"]])
    assert (c["banda_giu"] < c["kama"]).all() and (c["kama"] < c["banda_su"]).all()
    atr = (c["banda_su"] - c["kama"]) / corsa.configurazione.atr_multiplier
    assert np.allclose(c["stop"], c["kama"] - corsa.configurazione.stop_atr * atr)
    assert c["turtle"].dtype == bool and c["turtle"].any() and not c["turtle"].all()


def test_the_batch_chart_draws_candles_levels_and_why_each_trade_closed(corsa: bb.Risultato) -> None:
    from cryptofarm.trading.batch_view import figura_batch, trade_del_batch

    numero = int(corsa.batch["numero"][corsa.batch["n_trade"] > 0].iloc[0])
    nomi = {traccia.name for traccia in figura_batch(corsa, 3, numero).data}
    assert {"Defensive stop (KAMA − k·ATR)", "Entry · ATR Bands + G", "G open", "Turtle on"} <= nomi
    assert "Capital · ATR Bands" not in nomi
    assert "Capital · ATR Bands" in {t.name for t in figura_batch(corsa, 3, numero, ("atr", "atr_g")).data}
    assert any(t.type == "candlestick" for t in figura_batch(corsa, 3, numero).data)
    t = trade_del_batch(corsa, 3, numero, "atr")
    riga = corsa.batch[(corsa.batch["durata_mesi"] == 3) & (corsa.batch["numero"] == numero)].iloc[0]
    assert len(t) == riga["n_trade"]
    vecchia = bb.Risultato(
        **{
            **corsa.__dict__,
            "curve": corsa.curve[["close", "equity_atr", "equity_atr_g", "gate", "pos_atr", "pos_atr_g"]],
        }
    )
    assert "Close" in {t.name for t in figura_batch(vecchia, 3, numero).data}  # a run saved before the candles


def test_atr_bands_defaults_to_the_previous_bar_band() -> None:
    import inspect

    assert config.ATR_BANDS_EXECUTION == "precedente"
    assert inspect.signature(strategies.atr_buy_sell_simulation).parameters["esecuzione"].default == "precedente"
    assert bb.Configurazione().esecuzione == "precedente"


# --- the store, the command line and the page ---------------------------------------------------


def _store(cartella, giorni: int = 330) -> None:
    candele = _candele(giorni=giorni, freq="5min", seme=11)
    cartella.mkdir(parents=True, exist_ok=True)
    candele.to_parquet(cartella / "BTCUSDT-5m.parquet")


def test_the_command_line_runs_on_the_store_and_saves(tmp_path) -> None:
    from scripts import atr_batch_backtest as cli

    store, uscita = tmp_path / "store", tmp_path / "out"
    _store(store)
    codice = cli.main(["--store-dir", str(store), "--output", str(uscita), "--interval", "1h", "--controls", "5"])
    assert codice == 0
    (run,) = list(uscita.iterdir())
    letto = bb.carica(run)
    assert letto.configurazione.intervallo == "1h" and set(letto.sintesi["durata_mesi"]) == {3, 6}
    assert cli.main(["--store-dir", str(store), "--symbol", "NONEUSDT", "--no-save"]) == 1


def test_the_command_line_selfcheck(capsys) -> None:
    from scripts import atr_batch_backtest as cli

    assert cli.main(["--selfcheck"]) == 0
    assert "selfcheck ok" in capsys.readouterr().out


PAGINA = "src/cryptofarm/trading/simulator.py"


def _apri_vista(monkeypatch, tmp_path) -> AppTest:
    store = tmp_path / "store"
    _store(store)
    monkeypatch.setattr(paths, "MARKET_DATA_DIR", store)
    monkeypatch.setattr(bb, "cartella_risultati", lambda: tmp_path / "runs")
    st.cache_data.clear()
    prova = AppTest.from_file(PAGINA, default_timeout=180)
    prova.run()
    next(box for box in prova.selectbox if box.label == "Strategy").set_value(config.ATR_BANDS_STRATEGY).run()
    next(t for t in prova.toggle if t.key == "atr_batch_backtest").set_value(True).run()
    return prova


def test_the_page_opens_the_batch_view_from_atr_bands_and_runs(monkeypatch, tmp_path) -> None:
    prova = _apri_vista(monkeypatch, tmp_path)
    assert not prova.exception, prova.exception
    assert any("RUN BATCH BACKTEST" in info.value for info in prova.info)
    da = next(d for d in prova.date_input if d.label == "From")
    assert da.value == pd.Timestamp("2017-08-17").date()  # the whole store by default
    next(b for b in prova.button if b.label == "RUN BATCH BACKTEST").click().run()
    assert not prova.exception, prova.exception
    etichette = [m.label for m in prova.metric]
    attese = {"Strategy, whole run", "Trade win rate", "Mean gross per trade", "Median gross per trade"}
    assert attese | {"Batch win rate · 3 months", "3-month batches won", "6-month batches won"} <= set(etichette)
    assert etichette.count("Strategy, whole run") == 1  # only «ATR Bands + G» until the switch is on
    next(t for t in prova.toggle if t.key == "bt_senza_g").set_value(True).run()
    assert not prova.exception, prova.exception
    assert [m.label for m in prova.metric].count("Strategy, whole run") == 2
    # heatmaps (3 and 6), excess bars (3 and 6), whole run, one batch, G (3 and 6)
    assert len(prova.get("plotly_chart")) >= 8
    next(b for b in prova.button if b.label == "Save this run").click().run()
    assert not prova.exception, prova.exception
    assert len(bb.elenca_run(tmp_path / "runs")) == 1
    next(r for r in prova.radio if r.label == "Source").set_value("Saved run").run()
    assert not prova.exception, prova.exception
    assert len(prova.get("plotly_chart")) >= 8
    st.cache_data.clear()


def test_the_batch_view_says_when_the_store_is_empty(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(paths, "MARKET_DATA_DIR", tmp_path / "vuoto")
    st.cache_data.clear()
    prova = AppTest.from_file(PAGINA, default_timeout=120)
    prova.run()
    next(box for box in prova.selectbox if box.label == "Strategy").set_value(config.ATR_BANDS_STRATEGY).run()
    next(t for t in prova.toggle if t.key == "atr_batch_backtest").set_value(True).run()
    assert not prova.exception, prova.exception
    assert any("klines --update" in w.value for w in prova.warning)


def test_the_atr_parameters_are_editable_and_reach_the_run(monkeypatch, tmp_path) -> None:
    prova = _apri_vista(monkeypatch, tmp_path)
    campi = {n.label: n for n in prova.number_input}
    campi["KAMA window (bars)"].set_value(48)
    campi["ATR window (bars)"].set_value(16)
    campi["ATR multiplier"].set_value(2.0).run()
    assert any("KAMA 48 bars = 12 h" in c.value for c in prova.caption)
    next(b for b in prova.button if b.label == "RUN BATCH BACKTEST").click().run()
    assert not prova.exception, prova.exception
    cfg = prova.session_state["bt_risultato"].configurazione
    assert (cfg.kama_window, cfg.atr_window, cfg.atr_multiplier) == (48, 16, 2.0)
    next(b for b in prova.button if b.label == "Reset to the baseline").click().run()
    base = bb.Configurazione()
    campi = {n.label: n.value for n in prova.number_input}
    assert (campi["KAMA window (bars)"], campi["ATR window (bars)"], campi["ATR multiplier"]) == (
        base.kama_window,
        base.atr_window,
        base.atr_multiplier,
    )
    assert any("has changed since this run" in c.value for c in prova.caption)
    st.cache_data.clear()


def test_durata_in_calendario_reads_bars_as_calendar() -> None:
    from cryptofarm.trading.batch_view import durata_in_calendario

    assert durata_in_calendario(96, "15m") == "24 h"
    assert durata_in_calendario(96, "1h") == "4 days"
    assert durata_in_calendario(10, "5m") == "50 min"


def test_the_control_ignores_a_hold_on_the_windows_start_bar() -> None:
    """A batch starting on the previous trade's exit bar carries a 1 there that earns nothing in the window."""
    rng = np.random.default_rng(4)
    chiusure = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))
    posizione = np.zeros(500)
    posizione[200:260] = 1.0
    con_bordo = posizione.copy()
    con_bordo[0] = 1.0
    assert bb.percentile_quando(chiusure, con_bordo, 200, 0) == bb.percentile_quando(chiusure, posizione, 200, 0)
