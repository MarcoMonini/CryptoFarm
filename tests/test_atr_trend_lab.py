"""The trend-capture lab's engine and the batch backtest's `libro` hook (`.claude/docs/atr-trend-capture.md`).

The lab measures every rule through one bar engine, `scripts.atr_trend_lab.percorso`, plugged into
`batch_backtest.esegui(libro=...)`. Both are only worth their numbers if, with every switch off, the
engine is the library's trade book and the hook changes nothing: the first two tests hold that. The
hand-built frames pin the two new rules: the stop resting at the last closed bar's level, and the
pullback to KAMA while a trend flag is on.
"""

from __future__ import annotations

import numpy as np

from cryptofarm.data.klines import resample_klines
from cryptofarm.trading import batch_backtest as bb
from cryptofarm.trading import trade_book as tb
from cryptofarm.trading.exit_conditions import gate_orso
from cryptofarm.trading.indicators import add_technical_indicator
from scripts.atr_trend_lab import Regola, percorso, selfcheck
from tests.test_atr_stop import CROLLO, _a_mano
from tests.test_batch_backtest import _candele


def test_the_hook_with_the_library_book_changes_nothing() -> None:
    candele = _candele(giorni=300)
    giornaliere = resample_klines(candele, "1d")
    cfg = bb.Configurazione(controlli=0, turtle=False)

    def libro(frame, seg, regime):
        return percorso(frame, seg, regime, Regola(stop_k=cfg.stop_atr))

    base = bb.esegui(cfg, candele, giornaliere)
    agganciato = bb.esegui(cfg, candele, giornaliere, libro=libro)
    colonne = ["variante", "durata_mesi", "strategia_composta_%", "dd_max_%", "n_trade"]
    assert base.sintesi[colonne].equals(agganciato.sintesi[colonne])


def test_the_engine_is_the_library_with_the_gate() -> None:
    candele = _candele(giorni=300)
    f = add_technical_indicator(candele, con_psar=False, ema_window=96, atr_window=32, atr_multiplier=3.0)
    seg = tb.segnali(f, esecuzione="precedente", kama_window=96, atr_window=32, atr_multiplier=3.0)
    regime = gate_orso(f.index, resample_klines(candele, "1d"), media=100)
    assert regime.any() and not regime.all()
    selfcheck(f, seg, regime)


def _seg(frame):
    return tb.segnali(frame, esecuzione="precedente", kama_window=96, atr_window=32, atr_multiplier=3.0)


def test_the_level_stop_fills_inside_the_bar_and_disarms() -> None:
    """Level 94 throughout. Bar 2's low reaches it: sold at 94 on bar 2, not at bar 3's open of 93."""
    frame = _a_mano(CROLLO)
    t = percorso(frame, _seg(frame), None, Regola(stop_modo="livello"))
    assert list(zip(t["barra_entrata"], t["barra_uscita"], t["motivo_uscita"])) == [(1, 2, "stop"), (6, 7, "obiettivo")]
    assert t["prezzo_uscita"].tolist() == [94.0, 103.0]
    lento = percorso(frame, _seg(frame), None, Regola(stop_modo="livello", slip=0.01))
    assert lento["prezzo_uscita"].iloc[0] == 94.0 * 0.99


def test_a_gap_under_the_level_sells_at_the_open() -> None:
    barre = list(CROLLO[:2]) + [(92, 93, 91, 92.5)] + list(CROLLO[3:])
    frame = _a_mano(barre)
    t = percorso(frame, _seg(frame), None, Regola(stop_modo="livello"))
    assert (t["barra_uscita"].iloc[0], t["prezzo_uscita"].iloc[0]) == (2, 92.0)


SALITA = [
    (100, 100.5, 99.5, 100),  # 0
    (99, 99, 96.5, 97),  # 1 entry at the band, 97
    (97, 103.5, 97, 103),  # 2 sold at the upper band, 103
    (102, 102, 99.5, 101),  # 3 the low reaches KAMA (100) but not the band (97)
    (101, 103.5, 101, 103),  # 4 the upper band again
]


def test_the_pullback_buys_kama_only_while_the_flag_is_on() -> None:
    frame = _a_mano(SALITA)
    seg = _seg(frame)
    acceso = np.ones(len(SALITA), dtype=bool)
    senza = percorso(frame, seg, None, Regola(flag="x", pullback=True), flag=~acceso)
    con = percorso(frame, seg, None, Regola(flag="x", pullback=True), flag=acceso)
    assert senza["barra_entrata"].tolist() == [1]
    # Bar 1 opens at 99, under KAMA: the KAMA limit fills at the open, before the band at 97.
    assert list(zip(con["barra_entrata"], con["prezzo_entrata"], con["barra_uscita"])) == [(1, 99.0, 2), (3, 100.0, 4)]


def test_the_ride_holds_past_the_band_while_the_flag_is_on() -> None:
    frame = _a_mano(SALITA)
    acceso = np.r_[True, True, True, True, False]
    t = percorso(frame, _seg(frame), None, Regola(flag="x", ride=True), flag=acceso)
    assert list(zip(t["barra_entrata"], t["barra_uscita"], t["motivo_uscita"])) == [(1, 4, "obiettivo")]
