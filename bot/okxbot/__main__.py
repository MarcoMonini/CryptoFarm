"""`python -m okxbot`: read the environment, wire Telegram in if it is configured, run until SIGTERM.

Render stops a worker with SIGTERM and kills it 30 s later: the signal only raises a flag, the cycle in
progress finishes without sending anything more, and the loop exits. Resting orders stay on the book;
Cancel All After takes the buys off two minutes later if no new instance renews it (§3.4).
"""

from __future__ import annotations

import os
import signal

from okxbot import config, registro
from okxbot.ciclo import Bot


def costruisci(env) -> Bot:
    cfg = config.leggi(env)
    registro.configura(cfg.livello_log)
    bot = Bot(cfg)
    if cfg.telegram_token and cfg.telegram_chat_id:
        from okxbot.telegram import Telegram  # only here: the core never imports it (§3.9)

        Telegram(cfg, bot).collega()
    return bot


def main() -> None:
    bot = costruisci(os.environ)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: bot.ferma())
    bot.esegui()


if __name__ == "__main__":
    main()
