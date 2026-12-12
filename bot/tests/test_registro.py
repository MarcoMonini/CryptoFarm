"""The log lines: `key=value`, readable back, three levels (§3.5)."""

from __future__ import annotations

import logging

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
    assert "okxbot.utente.USER1 |" in uscita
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
