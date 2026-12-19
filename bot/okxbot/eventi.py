"""The two seams between the core and an optional notifier such as Telegram (§3.9).

- **events out**: the core calls `notifica(utente, testo)` on a fill, a stop, an alignment to a manual
  order, a rejection, a failed check, an exception. `utente` is `USER<n>`, or None for everyone. Without
  Telegram it is `nessuna_notifica`, which only logs at DEBUG: every event already has its own log line.
- **requests in**: the owner's pause and flatten live on the bot (`Bot.pausa`, `Bot.azzera`,
  `Bot.riprendi`); the core reads them at every cycle. Without Telegram nobody sets them.

The core never imports the Telegram module; `__main__` wires it in when its two variables are set.

`Allarmi` is the rule against bursts: a problem repeated every cycle is logged and sent once, then again
only when its text changes or when it clears.
"""

from __future__ import annotations

from collections.abc import Callable

from okxbot import testi
from okxbot.registro import kv, logger

Notifica = Callable[[str | None, str], None]

_log = logger("eventi")


def nessuna_notifica(utente: str | None, testo: str) -> None:
    _log.debug(kv("notifica", utente=utente, testo=testo))


class Allarmi:
    def __init__(self, notifica: Notifica):
        self.notifica = notifica
        self.attivi: dict[str, str] = {}

    def segnala(self, chiave: str, testo: str, utente: str | None = None, log=None) -> None:
        if self.attivi.get(chiave) == testo:
            return
        self.attivi[chiave] = testo
        (log or _log).warning(kv("problema", chiave=chiave, testo=testo))
        self.notifica(utente, testi.problema(testo))

    def risolvi(self, chiave: str, utente: str | None = None, log=None) -> None:
        testo = self.attivi.pop(chiave, None)
        if testo is None:
            return
        (log or _log).info(kv("risolto", chiave=chiave, era=testo))
        self.notifica(utente, testi.risolto(testo))
