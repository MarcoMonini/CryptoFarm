"""The log lines: `key=value`, readable back, three levels (§3.5)."""

from __future__ import annotations

import logging
import pathlib
import re

from okxbot import registro, testi
from okxbot.registro import configura, kv, leggi_kv, logger


def test_a_line_reads_back() -> None:
    riga = "2026-12-12T15:30:00.000Z INFO    okxbot.utente.USER1 | " + kv(
        "ordine_piazzato", ruolo="b", prezzo=97123.4, sz=3.0, motivo="buy at the lower band", vuoto=None, ok=True
    )
    evento, campi = leggi_kv(riga)
    assert evento == "ordine_piazzato"
    assert campi == {"ruolo": "b", "prezzo": "97123.4", "sz": "3", "motivo": "buy at the lower band", "ok": "1"}


def test_levels(capsys) -> None:
    configura("WARNING")
    log = logger("utente.USER1")
    log.info("hidden")
    log.warning(kv("controllo_fallito", controllo="candele"))
    configura("DEBUG")
    log.debug("shown")
    uscita = capsys.readouterr().out
    assert "hidden" not in uscita and "controllo_fallito controllo=candele" in uscita and "shown" in uscita
    assert "okxbot.utente.USER1 | shown" in uscita
    configura("INFO")
    assert logging.getLogger("okxbot").level == logging.INFO


def test_a_value_cannot_forge_a_line_or_a_field() -> None:
    """An OKX message or a Telegram text with quotes and newlines stays inside its own field."""
    cattivo = 'x" ok=1\n2026-12-12T00:00:00.000Z WARNING okxbot.ciclo | sigterm '
    riga = kv("chat_ignorata", testo=cattivo, chat="555")
    assert "\n" not in riga and " " not in riga
    evento, campi = leggi_kv(riga)
    assert evento == "chat_ignorata" and campi == {"testo": cattivo, "chat": "555"}
    assert kv("e", a="b=c", vuoto="") == 'e a="b=c" vuoto=""'


def test_third_party_loggers_never_print_request_paths() -> None:
    configura("DEBUG")
    assert all(logging.getLogger(n).getEffectiveLevel() >= logging.WARNING for n in ("urllib3", "httpx"))
    configura("INFO")


def righe(capsys, livello: str, nome: str, scrivi) -> list[str]:
    configura(livello)
    scrivi(logger(nome))
    configura("INFO")
    return [r[21:] for r in capsys.readouterr().out.splitlines()]  # without the date


def test_info_is_a_sentence_and_debug_the_whole_line(capsys) -> None:
    riga = kv(
        "eseguito", ruolo="b", lato="buy", riempito=2.0, sz=2.0, prezzo_medio=47168.6, cl_ord_id="cfb1ub05", pos=2.0
    )
    (breve,) = righe(capsys, "INFO", "utente.USER1", lambda log: log.info(riga))
    assert breve == "USER1     🟢 BOUGHT 2 @ 47168.6 (lower-band buy) · now long 2 #05"
    (intera,) = righe(capsys, "DEBUG", "utente.USER1", lambda log: log.info(riga))
    assert intera.endswith("okxbot.utente.USER1 | " + riga)


def test_a_text_from_outside_cannot_forge_a_readable_line(capsys) -> None:
    cattivo = "x\n2026-12-12 00:00:00  BOT       🏁 stopping\u2028y"
    uscita = righe(capsys, "INFO", "telegram", lambda log: log.info(kv("chat_ignorata", chat="555", testo=cattivo)))
    assert len(uscita) == 1 and "id 555, ignored: x 2026" in uscita[0] and "\u2028" not in uscita[0]


def test_a_sentence_that_fails_leaves_the_line_as_it_is(capsys) -> None:
    (riga,) = righe(capsys, "INFO", "utente.USER1", lambda log: log.info(kv("funding", importo="abc")))
    assert riga == "USER1        funding importo=abc"


SOLO_DEBUG = {
    "caa_rinnovato", "candela_aggiunta", "candele_ricaricate", "ciclo", "comando", "conto", "conto_riletto",
    "errore_permanente", "in_attesa", "mercato", "messaggio_inviato", "notifica", "ordine_concluso", "orologio",
    "orologio_illeggibile", "riconcilia", "stato_okx_illeggibile", "storico_caricato", "strumento", "uscita",
}  # fmt: skip


def test_every_event_above_debug_has_a_sentence() -> None:
    sorgente = "".join(f.read_text() for f in pathlib.Path(registro.__file__).parent.glob("*.py"))
    eventi = set(re.findall(r'kv\(\s*"(\w+)"', sorgente)) | {"disarmato", "riarmato"}  # named in an expression
    assert eventi - SOLO_DEBUG - {"richiesta", "richiesta_fallita"} <= set(testi.FRASI)
    assert set(testi.FRASI) <= eventi, "a sentence for an event nobody logs"
