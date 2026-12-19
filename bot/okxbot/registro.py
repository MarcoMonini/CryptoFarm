"""The bot's log: three levels, one line per event (§3.5).

The code logs every event as `key=value` (`kv`). At DEBUG the line is printed whole, and `leggi_kv` reads it
back; at INFO and WARNING it is printed as the short sentence `testi.py` has for it, with the source in one
word (`BOT`, `BTC`, `USER1`, `TELEGRAM`), an icon only on what matters, and no milliseconds.

`LOG_LEVEL` picks how much it says:

- **WARNING** — only what needs a person: a failed check, a refused user, an asset down, a rejected
  order, a permanent error, a value that fell back to its default, the action cap, an exception, Telegram
  refusing or not answering;
- **INFO** (default) — what the bot does, once per event: the start-up summary; per 15m close one line
  per asset (close, bands, stop level, G, Turtle) and one per user (position, what it wants, equity);
  every order placed, moved, cancelled or that would be (dry run); every fill; every switch of G, the
  Turtle or the arm; the daily check and the funding payments. A trade can be rebuilt from INFO alone;
- **DEBUG** — every cycle in full, every field of every event: each request with its timing, the candles
  read, the contract's specification, the account snapshot, each check passed, the desired orders against
  the resting ones even when nothing changes, each Telegram message sent.

Loggers are named by what they speak for: `okxbot.ciclo`, `okxbot.asset.<instId>`,
`okxbot.utente.USER<n>`, `okxbot.okx`, `okxbot.telegram`. Render keeps stdout.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time

from okxbot import testi

LIVELLI = ("DEBUG", "INFO", "WARNING")


class _FormatoUtc(logging.Formatter):
    converter = time.gmtime

    def formatTime(self, record, datefmt=None):  # noqa: N802 - logging's own name
        return time.strftime("%Y-%m-%dT%H:%M:%S", self.converter(record.created)) + f".{int(record.msecs):03d}Z"


class _FormatoLeggibile(logging.Formatter):
    """INFO and WARNING: `2026-12-19 16:42:38  USER1     ✅ BOUGHT 2 @ 47168.6 (lower-band buy) · now long 2 #09`."""

    converter = time.gmtime

    def formatMessage(self, record) -> str:  # noqa: N802 - logging's own name
        testo = record.message
        try:
            testo = testi.frase(*leggi_kv(testo)) or testo
        except Exception:  # noqa: BLE001 - a wording mistake must not lose the line: it goes out as key=value
            pass
        fonte = _fonte(record.name)
        testo = testo.removeprefix(f"{fonte}: ")
        # The values were escaped in key=value; in a sentence, a newline from outside would forge a line.
        testo = "".join(c if c.isprintable() else " " for c in testo)
        if record.levelno >= logging.WARNING:
            testo = f"{'⚠️' if record.levelno == logging.WARNING else '❌'} {record.levelname} {testo}"
        elif testo[:1].isascii():
            testo = f"   {testo}"
        return f"{record.asctime}  {fonte:<8}  {testo}"


def _fonte(nome: str) -> str:
    _, tipo, resto = (nome.split(".", 2) + ["", ""])[:3]
    if tipo in ("asset", "utente"):
        return testi.base(resto)
    return {"ciclo": "BOT", "avvio": "BOT", "eventi": "BOT", "prova": "TEST"}.get(tipo, tipo.upper())


def configura(livello: str = "INFO") -> None:
    """One stdout handler on the `okxbot` logger. Safe to call twice."""
    radice = logging.getLogger("okxbot")
    radice.setLevel(livello if livello in LIVELLI else "INFO")
    radice.propagate = False
    for h in list(radice.handlers):
        radice.removeHandler(h)
    gestore = logging.StreamHandler(sys.stdout)
    if livello == "DEBUG":
        gestore.setFormatter(_FormatoUtc("%(asctime)s %(levelname)-7s %(name)s | %(message)s"))
    else:
        gestore.setFormatter(_FormatoLeggibile("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    radice.addHandler(gestore)
    # Third-party loggers stay at WARNING whatever the root says: urllib3 logs each request's path at DEBUG,
    # and Telegram's path carries the bot token. (python-okx's loguru sink is removed in `okx.py`.)
    for nome in ("urllib3", "httpx", "httpcore", "hpack"):
        logging.getLogger(nome).setLevel(logging.WARNING)


def logger(nome: str) -> logging.Logger:
    return logging.getLogger(f"okxbot.{nome}")


def _valore(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.10g}"
    s = str(v)
    if s and s.isprintable() and not any(c in s for c in ' "\\='):
        return s
    # Quoted and escaped: a quote or a newline inside a value (an OKX message, a Telegram text) must not be
    # able to close the field or forge a line of its own.
    return json.dumps(s, ensure_ascii=False).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def kv(evento: str, **campi) -> str:
    """`evento key=value ...`, fields with a None value left out."""
    return " ".join([evento, *(f"{k}={_valore(v)}" for k, v in campi.items() if v is not None)])


_DECODIFICA = json.JSONDecoder()


def leggi_kv(riga: str) -> tuple[str, dict[str, str]]:
    """The inverse of `kv` on the message part of a line: what the daily replay and the tests read back."""
    # A whole line starts with "time level logger | "; a bare message may carry " | " inside a quoted value.
    prima, sep, dopo = riga.partition(" | ")
    messaggio = dopo if sep and not any(c in prima for c in '"=') else riga
    evento, _, resto = messaggio.partition(" ")
    campi: dict[str, str] = {}
    i = 0
    while i < len(resto):
        if resto[i] == " ":
            i += 1
            continue
        chiave_fine = resto.index("=", i)
        chiave = resto[i:chiave_fine]
        j = chiave_fine + 1
        if j < len(resto) and resto[j] == '"':
            campi[chiave], i = _DECODIFICA.raw_decode(resto, j)
        else:
            fine = resto.find(" ", j)
            fine = len(resto) if fine < 0 else fine
            campi[chiave] = resto[j:fine]
            i = fine
    return evento, campi
