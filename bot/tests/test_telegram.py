"""Telegram is optional and never stops trading (§3.9); the entry point wires it in or leaves it out."""

from __future__ import annotations

import os
import pathlib
import signal
import subprocess
import sys
import time

import requests
from okxbot import __main__ as principale
from okxbot.config import Config, Utente
from okxbot.eventi import nessuna_notifica
from okxbot.telegram import Telegram, titoli

INST = "BTC-USD_UM_XPERP-310404"
PACCHETTO = pathlib.Path(principale.__file__).parent


class Sessione:
    def __init__(self, aggiornamenti=(), errore=None):
        self.aggiornamenti, self.errore, self.inviati = list(aggiornamenti), errore, []

    def post(self, url, json, timeout):
        assert timeout <= 5
        if self.errore:
            raise self.errore
        metodo = url.rsplit("/", 1)[1]
        if metodo == "sendMessage":
            self.inviati.append((json["chat_id"], json["text"]))
            risultato = {}
        else:
            risultato, self.aggiornamenti = self.aggiornamenti, []
        return type("R", (), {"json": lambda self: {"ok": True, "result": risultato}})()


class BotFinto:
    def __init__(self):
        self.chiamate = []

    def stato_testo(self, nomi):
        return f"status of {','.join(nomi)}"

    def pausa(self, u):
        self.chiamate.append(("pausa", u))

    def riprendi(self, u):
        self.chiamate.append(("riprendi", u))

    def azzera(self, u):
        self.chiamate.append(("azzera", u))


ORA = 1_800_000_000.0


def telegram(sessione):
    us = (
        Utente(n=1, slot="ASSET1", inst_id=INST, max_notional=1, telegram_chat_id="111"),
        Utente(n=2, slot="ASSET1", inst_id=INST, max_notional=1),
    )
    cfg = Config(asset={"ASSET1": INST}, utenti=us, telegram_token="T0K", telegram_chat_id="999")
    return Telegram(cfg, BotFinto(), sessione, ora=lambda: ORA)


def messaggio(update_id, chat, testo, eta_s=1):
    return {"update_id": update_id, "message": {"chat": {"id": chat}, "text": testo, "date": int(ORA - eta_s)}}


def test_only_the_configured_chats_command_and_a_user_chat_only_its_user(caplog) -> None:
    s = Sessione([messaggio(1, 555, "/flat confirm"), messaggio(2, 111, "/pause USER2"), messaggio(3, 111, "/pause")])
    t = telegram(s)
    t.leggi()
    assert t.bot.chiamate == [("pausa", "USER1")] and t.offset == 4
    assert [c for c, _ in s.inviati] == ["111", "111"] and "only USER1" in s.inviati[0][1]


def test_flat_without_confirm_only_describes() -> None:
    s = Sessione([messaggio(1, 999, "/flat USER2"), messaggio(2, 999, "/flat USER2 confirm")])
    t = telegram(s)
    t.leggi()
    assert "Close everything for USER2?" in s.inviati[0][1] and "/flat USER2 confirm" in s.inviati[0][1]
    assert t.bot.chiamate == [("azzera", "USER2")]


def test_notifications_reach_the_owner_and_the_users_own_chat() -> None:
    s = Sessione()
    t = telegram(s)
    t.notifica("USER2", "a")
    t.notifica("USER1", "b")
    t.notifica(None, "c")
    assert s.inviati == [("999", "a"), ("111", "b"), ("999", "b"), ("111", "c"), ("999", "c")]


def test_an_outage_is_logged_once_and_never_raised(caplog) -> None:
    s = Sessione(errore=requests.ConnectionError("https://api.telegram.org/botT0K/getUpdates refused"))
    t = telegram(s)
    for _ in range(3):
        t.leggi()
        t.notifica(None, "x")
    righe = [r.getMessage() for r in caplog.records if "telegram_irraggiungibile" in r.getMessage()]
    assert len(righe) == 1 and "T0K" not in caplog.text


def test_without_the_two_variables_the_module_is_not_wired(monkeypatch) -> None:
    bot = principale.costruisci({})
    assert bot.notifica is nessuna_notifica
    bot = principale.costruisci({"TELEGRAM_BOT_TOKEN": "x", "TELEGRAM_CHAT_ID": "1"})
    assert bot.notifica.__self__.__class__ is Telegram


def test_the_core_never_imports_the_module() -> None:
    for f in PACCHETTO.glob("*.py"):
        if f.name not in ("__main__.py", "telegram.py"):
            assert "telegram import" not in f.read_text() and "import telegram" not in f.read_text(), f.name


def test_python_m_okxbot_without_network_fails_cleanly_and_stops_on_sigterm(tmp_path) -> None:
    # The variables come from a .env in the working directory, and the real environment wins over it.
    # Not bot/: that is where a developer's real .env lives.
    (tmp_path / ".env").write_text("OKX_BASE_URL=https://eea.okx.com\nCYCLE_SECONDS=1\n")
    env = {"PATH": os.environ.get("PATH", ""), "OKX_BASE_URL": "http://127.0.0.1:9", "LOG_LEVEL": "DEBUG"}
    p = subprocess.Popen(
        [sys.executable, "-m", "okxbot"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=tmp_path,
    )
    time.sleep(4)
    p.send_signal(signal.SIGTERM)
    uscita, _ = p.communicate(timeout=10)
    assert p.returncode == 0, uscita
    assert "Traceback" not in uscita
    assert "avvio" in uscita and "sigterm" in uscita and "uscita" in uscita
    assert "file_env" in uscita and "ciclo_s=1" in uscita and "url=http://127.0.0.1:9" in uscita
    assert uscita.count("giornaliera") <= 2, "a problem repeated every cycle is said once"


def test_a_command_sent_while_the_bot_was_down_is_not_obeyed() -> None:
    s = Sessione([messaggio(1, 999, "/flat confirm", eta_s=3600), messaggio(2, 999, "/resume", eta_s=121)])
    t = telegram(s)
    t.leggi()
    assert t.bot.chiamate == []
    assert all("Not obeyed" in testo for _, testo in s.inviati) and len(s.inviati) == 2


def test_a_stranger_is_logged_once_at_info_and_never_answered(caplog) -> None:
    caplog.set_level("DEBUG", logger="okxbot")
    s = Sessione([messaggio(i, 555, "/flat confirm") for i in range(1, 6)])
    t = telegram(s)
    t.leggi()
    righe = [r for r in caplog.records if "chat_ignorata" in r.getMessage()]
    assert [r.levelname for r in righe] == ["INFO", "DEBUG", "DEBUG", "DEBUG", "DEBUG"]
    assert s.inviati == [] and t.bot.chiamate == []


def test_the_env_file_is_read_literally(tmp_path) -> None:
    f = tmp_path / ".env"
    f.write_text(
        "# a comment\n\nUSER1_OKX_PASSPHRASE=a$b #c d=e\nexport LOG_LEVEL='DEBUG'\n"
        'TELEGRAM_CHAT_ID="-100"\nnot a pair\nCYCLE_SECONDS=\n'
    )
    assert principale.leggi_file_env(str(f)) == {
        "USER1_OKX_PASSPHRASE": "a$b #c d=e",
        "LOG_LEVEL": "DEBUG",
        "TELEGRAM_CHAT_ID": "-100",
        "CYCLE_SECONDS": "",
    }
    assert principale.leggi_file_env(str(tmp_path / "missing")) == {}


def test_the_first_line_of_every_block_is_bold_and_nothing_else_is_markup() -> None:
    """Telegram counts UTF-16 units, where most emoji take two."""
    testo = "📊 USER1 · BTC\nPosition: flat\n\n⚠️ Open problems\n*not* <b>markup</b>"
    utf16 = testo.encode("utf-16-le")
    grassetti = [utf16[2 * e["offset"] : 2 * (e["offset"] + e["length"])].decode("utf-16-le") for e in titoli(testo)]
    assert grassetti == ["📊 USER1 · BTC", "⚠️ Open problems"]


def test_a_refusal_repeated_every_cycle_is_said_once(caplog) -> None:
    class Rifiuta(Sessione):
        def post(self, url, json, timeout):
            return type("R", (), {"json": lambda self: {"ok": False, "description": "Unauthorized"}})()

    t = telegram(Rifiuta())
    for _ in range(3):
        t.leggi()
    assert [r.levelname for r in caplog.records if "telegram_rifiuto" in r.getMessage()].count("WARNING") == 1
