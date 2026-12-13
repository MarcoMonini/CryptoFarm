"""`python -m okxbot`: read the environment, wire Telegram in if it is configured, run until SIGTERM.

Render stops a worker with SIGTERM and kills it 30 s later: the signal only raises a flag, the cycle in
progress finishes without sending anything more, and the loop exits. Resting orders stay on the book;
Cancel All After takes the buys off two minutes later if no new instance renews it (§3.4).

Locally the variables can sit in a `.env` file in the working directory (gitignored, and kept out of the
image by `.dockerignore`). The real environment wins over it, so on Render, where there is no file,
nothing changes.
"""

from __future__ import annotations

import os
import signal

from okxbot import config, registro
from okxbot.ciclo import Bot
from okxbot.registro import kv


def leggi_file_env(percorso: str = ".env") -> dict[str, str]:
    """`KEY=VALUE` lines read literally, not by a shell: a `$`, `#` or space in a passphrase stays as it
    is. Lines starting with `#` are comments; one pair of matching quotes around a value is removed."""
    try:
        with open(percorso, encoding="utf-8") as f:
            righe = f.read().splitlines()
    except FileNotFoundError:
        return {}
    valori = {}
    for riga in righe:
        riga = riga.strip()
        if not riga or riga.startswith("#") or "=" not in riga:
            continue
        chiave, valore = riga.split("=", 1)
        chiave, valore = chiave.removeprefix("export ").strip(), valore.strip()
        if len(valore) >= 2 and valore[0] == valore[-1] and valore[0] in "\"'":
            valore = valore[1:-1]
        valori[chiave] = valore
    return valori


def costruisci(env) -> Bot:
    cfg = config.leggi(env)
    registro.configura(cfg.livello_log)
    bot = Bot(cfg)
    if cfg.telegram_token and cfg.telegram_chat_id:
        from okxbot.telegram import Telegram  # only here: the core never imports it (§3.9)

        Telegram(cfg, bot).collega()
    return bot


def main() -> None:
    da_file = leggi_file_env()
    bot = costruisci({**da_file, **os.environ})
    if da_file:
        registro.logger("avvio").info(kv("file_env", file=os.path.abspath(".env"), variabili=len(da_file)))
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: bot.ferma())
    bot.esegui()


if __name__ == "__main__":
    main()
