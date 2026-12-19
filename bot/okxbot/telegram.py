"""Telegram, optional: notifications out and four commands in, through the core's two seams (§3.9).

Wired in by `__main__` only when `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` are both set. One bot token
serves every chat: `TELEGRAM_CHAT_ID` receives and commands every user, a `USER<n>_TELEGRAM_CHAT_ID`
only its own. Any other chat is ignored and logged.

Commands are read once per cycle with `getUpdates` (timeout 0); every call has a timeout of a few
seconds and a failure is logged once, never raised: Telegram never stops trading. Nothing logged here
carries the token (it is in the URL, so request errors are logged by their type only).

Security, since these commands can pause and flatten (never withdraw):
- a chat is authorised by its id. **A group's id authorises every member of the group**: give
  `TELEGRAM_CHAT_ID` a private chat unless that is wanted;
- **a command older than `ETA_MAX_S` is not obeyed**: at start `getUpdates` returns what was sent while the
  bot was down, and a `/flat confirm` or a `/resume` from hours ago must not act now;
- any chat can write to the bot: an unknown one is logged at INFO the first time, then at DEBUG, so a stranger
  cannot flood the log; it gets no answer;
- nothing in a message is interpreted as markup (no `parse_mode`): the bold titles are explicit entities.

| command | effect |
|---|---|
| `/status [USERn]` | the users' state; reads only |
| `/pause [USERn]` | no new buys; an open position stays managed |
| `/resume [USERn]` | back to normal, a user stopped by an error included |
| `/flat [USERn] confirm` | cancel the bot's orders, close at market, pause; without `confirm` it only describes |
"""

from __future__ import annotations

import time

import requests

from okxbot import testi
from okxbot.registro import kv, logger

API = "https://api.telegram.org/bot{token}/{metodo}"
TIMEOUT_S = 3
LUNGHEZZA_MAX = 4000  # Telegram refuses a message over 4,096 characters
ETA_MAX_S = 120  # a command older than this is not obeyed
CHAT_RICORDATE = 1000

_log = logger("telegram")


class Telegram:
    def __init__(self, cfg, bot, sessione=None, ora=time.time):
        self.token = cfg.telegram_token
        self.chat_tutti = str(cfg.telegram_chat_id)
        self.chat_utenti: dict[str, list[str]] = {}
        for u in cfg.utenti:
            if u.telegram_chat_id:
                self.chat_utenti.setdefault(str(u.telegram_chat_id), []).append(u.nome)
        self.tutti = [u.nome for u in cfg.utenti]
        self.bot = bot
        self.sessione = sessione or requests.Session()
        self.offset: int | None = None
        self._giu = False
        self._rifiuto: str | None = None  # the last refusal said: one repeated every cycle is said once
        self.ora = ora
        self._estranee: set[str] = set()

    def collega(self) -> None:
        self.bot.notifica = self.notifica
        self.bot.prima_del_ciclo = self.leggi
        _log.info(kv("telegram_collegato", chat_utenti=len(self.chat_utenti)))

    # ------------------------------------------------------------------ the API

    def _chiama(self, metodo: str, **dati):
        try:
            r = self.sessione.post(API.format(token=self.token, metodo=metodo), json=dati, timeout=TIMEOUT_S)
            risposta = r.json()
        except (requests.RequestException, ValueError) as e:
            if not self._giu:
                _log.warning(kv("telegram_irraggiungibile", metodo=metodo, errore=type(e).__name__))
                self._giu = True
            return None
        if self._giu:
            _log.info(kv("telegram_tornato"))
            self._giu = False
        if not risposta.get("ok"):
            motivo = f"{metodo}: {risposta.get('description')}"
            scrivi = _log.debug if motivo == self._rifiuto else _log.warning
            scrivi(kv("telegram_rifiuto", metodo=metodo, descrizione=risposta.get("description")))
            self._rifiuto = motivo
            return None
        return risposta.get("result")

    def _scrivi(self, chat: str, testo: str) -> None:
        testo = testo[:LUNGHEZZA_MAX]
        if self._chiama("sendMessage", chat_id=chat, text=testo, entities=titoli(testo)) is not None:
            _log.debug(kv("messaggio_inviato", testo=testo[:160]))

    # ------------------------------------------------------------------ events out

    def notifica(self, utente: str | None, testo: str) -> None:
        """To the owner's chat always; to a user's own chat when it is about that user, or about everyone."""
        chat = {self.chat_tutti}
        chat |= {c for c, nomi in self.chat_utenti.items() if utente is None or utente in nomi}
        for c in sorted(chat):
            self._scrivi(c, testo)

    # ------------------------------------------------------------------ requests in

    def leggi(self) -> None:
        aggiornamenti = self._chiama("getUpdates", offset=self.offset, timeout=0, allowed_updates=["message"])
        for a in aggiornamenti or []:
            self.offset = int(a["update_id"]) + 1
            messaggio = a.get("message") or {}
            chat, testo = str((messaggio.get("chat") or {}).get("id", "")), (messaggio.get("text") or "").strip()
            if chat == self.chat_tutti:
                permessi = self.tutti
            elif chat in self.chat_utenti:
                permessi = self.chat_utenti[chat]
            else:
                (_log.debug if chat in self._estranee else _log.info)(kv("chat_ignorata", chat=chat, testo=testo[:40]))
                if len(self._estranee) >= CHAT_RICORDATE:
                    self._estranee.clear()
                self._estranee.add(chat)
                continue
            if not testo.startswith("/"):
                continue
            eta = self.ora() - float(messaggio.get("date") or 0)
            if not eta <= ETA_MAX_S:
                _log.info(kv("comando_scaduto", chat=chat, testo=testo[:40], eta_s=int(eta)))
                self._scrivi(chat, f"⌛ Not obeyed: too old\n{testo[:40]} was sent {int(eta)} s ago. Send it again")
                continue
            self._scrivi(chat, self.comando(testo, permessi))

    def comando(self, testo: str, permessi: list[str]) -> str:
        parole = testo.split()
        nome = parole[0].split("@")[0].lower()
        argomenti = [p.upper() for p in parole[1:]]
        utenti = [p for p in argomenti if p.startswith("USER")]
        if any(u not in permessi for u in utenti):
            return f"⛔ Not allowed\nThis chat commands only {', '.join(permessi) or 'no user'}"
        bersagli = utenti or permessi
        _log.debug(kv("comando", comando=nome, utenti=",".join(bersagli), conferma="CONFIRM" in argomenti))
        if not bersagli:
            return "no user"
        if nome == "/status":
            return self.bot.stato_testo(bersagli)
        if nome == "/pause":
            for u in bersagli:
                self.bot.pausa(u)
            return f"⏸️ Paused: {', '.join(bersagli)}\nNo new buys; an open position stays managed\n/resume to go back"
        if nome == "/resume":
            for u in bersagli:
                self.bot.riprendi(u)
            return f"▶️ Resumed: {', '.join(bersagli)}\nBack to normal from the next check"
        if nome == "/flat":
            if "CONFIRM" not in argomenti:
                return testi.conferma_azzera(", ".join(bersagli), " ".join(["/flat", *utenti, "confirm"]))
            for u in bersagli:
                self.bot.azzera(u)
            return f"🏁 Closing at market: {', '.join(bersagli)}\nA message follows when it is flat and paused"
        return testi.AIUTO


def titoli(testo: str) -> list[dict]:
    """Bold on the first line of every block (blocks are split by a blank line). Telegram counts UTF-16 units."""
    entita, inizio = [], 0
    for blocco in testo.split("\n\n"):
        if lunga := _utf16(blocco.split("\n", 1)[0]):  # Telegram refuses an empty entity
            entita.append({"type": "bold", "offset": inizio, "length": lunga})
        inizio += _utf16(blocco) + 2
    return entita


def _utf16(s: str) -> int:
    return len(s.encode("utf-16-le")) // 2
