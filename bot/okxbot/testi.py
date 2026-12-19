"""Every sentence a person reads: the log's INFO lines and the Telegram messages, in one place.

**The log.** The code logs events as `key=value` (`registro.kv`). At DEBUG the line is printed as it is, with
every field; at INFO and WARNING `frase` turns it into a short sentence. An icon means "look at this": a trade,
a problem, a filter that switched, a start or a stop. The routine lines have none, so the eye skips them. Order
lines end with `#05`, the counter that ends the order's `clOrdId`, so the lines of one order can be followed.

**Telegram.** A message is a title and one fact per line; a blank line starts a new block. `telegram.py` sets
the first line of each block in bold with explicit entities: the text itself is never parsed as markup.

This module imports nothing from the package.
"""

from __future__ import annotations

import math

RUOLI = {
    "b": "lower-band buy",
    "t": "take profit",
    "s": "stop",
    "c": "short cover",
    "f": "flatten",
}
ICONE = {"b": "🟢", "t": "💰", "s": "🛑", "c": "🔄", "f": "🏁", "x": "🧪"}  # one per order's role; by hand: ✋

# ---------------------------------------------------------------------------------------------- the log


class _Campi(dict):
    """The fields of a log line. A missing one reads "?": a sentence must never raise."""

    def __missing__(self, chiave: str) -> str:
        return "?"


def _ruolo(c: _Campi) -> str:
    return RUOLI.get(c["ruolo"], "by hand" if c["ruolo"] == "manual" else c["ruolo"])


def _cl(c: _Campi) -> str:
    return f" #{c['cl_ord_id'][-2:]}" if "cl_ord_id" in c else ""


def _errore(c: _Campi) -> str:
    return f"no answer, {c['messaggio']}" if c["codice"] == "rete" else f"{c['messaggio'].strip()} ({c['codice']})"


def _breve(x: str) -> str:
    try:
        return f"{float(x):.6g}"
    except ValueError:
        return x


def _filtro(x: str, si: str = "on", no: str = "off") -> str:
    return {"1": si, "0": no}.get(x, "unreadable")


def _posizione_log(x: str) -> str:
    return "flat" if x == "0" else f"short {x[1:]}" if x.startswith("-") else f"long {x}"


def _avvio(c: _Campi) -> str:
    modo = "REAL ORDERS" if c["trading"] == "1" else "DRY RUN, no order is sent"
    attesa = f" · first order after {c['attesa_s']} s" if c["trading"] == "1" else ""
    return f"🚀 started · {modo} · {c['asset']} · {c['utenti']} · every {c['ciclo_s']} s{attesa} · times are UTC"


def _barra(c: _Campi) -> str:
    riga = (
        f"close {_breve(c['c'])} · bands {_breve(c['inferiore'])} - {_breve(c['superiore'])} · stop {_breve(c['stop'])}"
        f" · G {_filtro(c['g'], 'open', 'closed')} · Turtle {_filtro(c['turtle'])}"
    )
    if c["armato"] == "0":
        riga += " · disarmed"
    return f"🛑 {riga} · CLOSED UNDER THE STOP" if c["stop_scatta"] == "1" else riga


def _utente_barra(c: _Campi) -> str:
    prezzi = [f"{float(v.split('@')[1]):.10g}" for v in c["voluti"].split(";") if "@" in v and not v.endswith("@mkt")]
    riga = c["stato"] + (f" ({', '.join(prezzi)})" if prezzi else "")
    if c["pausa"] == "1" and "paused" not in riga:
        riga += " · paused"
    try:
        return f"{riga} · equity {float(c['equity']):.2f} {c['valuta']}"
    except ValueError:
        return riga


def _piazzato(c: _Campi) -> str:
    cosa = f"{_ruolo(c)} {c['sz']}" + (f" @ {c['prezzo']}" if "prezzo" in c else " at market")
    if c["tipo"] == "post_only" and c["stato"] == "canceled" and c["riempito"] == "0":
        return f"{cosa} crossed the price: OKX cancelled it, again next cycle{_cl(c)}"
    return f"{cosa} {'placed' if c['stato'] == 'live' else c['stato']}{_cl(c)}"


def _modificato(c: _Campi) -> str:
    da = f"{c['da_sz']} @ {c['da_prezzo']}" if c["da_sz"] != c["a_sz"] else c["da_prezzo"]
    a = f"{c['a_sz']} @ {c['a_prezzo']}" if c["da_sz"] != c["a_sz"] else c["a_prezzo"]
    stato = "" if c["stato"] == "live" else f": {c['stato']}"
    return f"{_ruolo(c)} moved {da} -> {a}{stato}{_cl(c)}"


def _annullato(c: _Campi) -> str:
    parte = f", {c['riempito']} filled" if c["riempito"] not in ("0", "?") else ""
    stato = "cancelled" if c["stato"] == "canceled" else f"cancel sent, {c['stato']}"
    return f"{_ruolo(c)} {c['sz']} @ {c['prezzo']} {stato}{parte}: {c['motivo']}{_cl(c)}"


def _eseguito(c: _Campi) -> str:
    verbo = "BOUGHT" if c["lato"] == "buy" else "SOLD"
    parte = f" of {c['sz']}" if c["riempito"] != c["sz"] else ""
    ora = _posizione_log(c["pos"])
    fatto = f"{verbo} {c['riempito']}{parte} @ {c['prezzo_medio']}"
    return f"{ICONE.get(c['ruolo'], '✋')} {fatto} ({_ruolo(c)}) · now {ora}{_cl(c)}"


def _simulato(c: _Campi) -> str:
    prezzo = f" @ {c['prezzo']}" if "prezzo" in c else " at market"
    verbo = {"piazza": "place", "modifica": "move to", "annulla": "cancel"}.get(c["operazione"], c["operazione"])
    return f"would {verbo} {_ruolo(c)} {c['sz']}{prezzo} ({c['perche_non_inviato']})"


def _filtro_cambiato(c: _Campi) -> str:
    acceso, giorno = c["acceso"] == "1", c["giorno"][:10]
    if c["filtro"] == "G":
        cosa = "🟢 G is OPEN: buys allowed" if acceso else "🔴 G is CLOSED: no new buys"
    else:
        cosa = "🐢 Turtle is ON: no take profit" if acceso else "🐢 Turtle is OFF: take profit at the upper band"
    return f"{cosa} (BTC's close of {giorno})"


def _replay(c: _Campi) -> str:
    n, d = c["barre_confrontate"], c["differenze"]
    esito = f"all {n} bars as the backtest" if d == "0" else f"{d} of {n} bars differ from the backtest"
    return f"📋 daily check {c['giorno']}: {esito}"


def _replay_utente(c: _Campi) -> str:
    mano = f", {c['manuali']} by hand" if c["manuali"] != "0" else ""
    return (
        f"📋 {c['giorno']}: filled {c['acquisti_eseguiti']} buys and {c['vendite_eseguite']} sells{mano}; "
        f"the backtest made {c['ingressi_replay']} and {c['uscite_replay']}"
    )


def _passo(c: _Campi) -> str:
    icona = {"ok": "✅ ", "skipped": "⏭️ "}.get(c["esito"], "FAILED ")
    return f"{icona}step {c['n']}/14 {c['titolo']}: {c['dettaglio']}"


FRASI = {
    # start and stop
    "file_env": lambda c: f".env read: {c['variabili']} variables",
    "avvio": _avvio,
    "utente_pronto": lambda c: (
        f"ready · {c['asset']} · {c['wallet']}% of the wallet, max {c['max_notional']} {c['margine']} · {c['leva']}x"
    ),
    "valore_ripiegato": lambda c: f"{c['variabile']}={c['letto']} is not valid: {c['usato']} is used",
    "utente_escluso": lambda c: f"{c['utente']} cannot run: {c['motivo']}",
    "nessun_utente": lambda c: c["nota"],
    "sigterm": lambda c: "🏁 stopping: no further order; those on the book stay",
    # the market
    "barra": _barra,
    "candele_buco": lambda c: f"a hole in the {c['bar']} candles after {c['ultima']}: all read again",
    "filtro_cambiato": _filtro_cambiato,
    "disarmato": lambda c: (
        f"🔒 disarmed: close {_breve(c['chiusura'])} under the stop {_breve(c['stop'])}, no buy until KAMA is touched"
    ),
    "riarmato": lambda c: "🔓 armed again: KAMA touched, buys allowed",
    # one user
    "utente_barra": _utente_barra,
    "eseguito": _eseguito,
    "posizione": lambda c: f"position {c['da']} -> {c['a']}",
    "allineato_al_portafoglio": lambda c: f"✋ position {c['da']} -> {c['a']} changed by hand: the bot manages it",
    "azzerato": lambda c: "🏁 flat and paused until /resume",
    "pausa": lambda c: f"⏸️ {c['utente']} paused: no new buys",
    "ripreso": lambda c: f"▶️ {c['utente']} resumed",
    "ripreso_da_fermo": lambda c: f"▶️ {c['utente']} trades again; it had stopped: {c['era']}",
    "azzeramento_richiesto": lambda c: f"🏁 {c['utente']}: close everything and pause",
    "funding": lambda c: f"💸 funding {float(c['importo']):+.4f} {c['valuta']}",
    "funding_illeggibile": lambda c: f"funding not readable ({c['codice']})",
    # orders
    "ordine_piazzato": _piazzato,
    "ordine_modificato": _modificato,
    "ordine_annullato": _annullato,
    "ordine_simulato": _simulato,
    "ordine_rifiutato": lambda c: f"OKX refused the {_ruolo(c)}: {_errore(c)}",
    "errore_transitorio": lambda c: f"{_ruolo(c)} not sent, again next cycle: {_errore(c)}",
    "risposta_persa": lambda c: f"OKX's answer was lost, but the order exists: {c['stato']}{_cl(c)}",
    "rilettura_fallita": lambda c: f"order not read back: {_errore(c)}{_cl(c)}",
    "caa_fallito": lambda c: f"Cancel All After not renewed: {_errore(c)}",
    # problems
    "problema": lambda c: c["testo"],
    "risolto": lambda c: f"✅ resolved: {c['era']}",
    "eccezione": lambda c: f"exception in {c['dove'] if 'dove' in c else 'a cycle'}: {c['errore']}",
    "richieste_fallite": lambda c: f"commands not read: {c['errore']}",
    # once a day
    "replay_giornaliero": _replay,
    "replay_differenze": lambda c: f"first bar {c['prima_barra']}: live {c['vivo']}, backtest {c['replay']}",
    "replay_fallito": lambda c: f"daily check of {c['asset']} failed: {c['errore']}",
    "replay_utente": _replay_utente,
    # Telegram
    "telegram_collegato": lambda c: "connected",
    "telegram_irraggiungibile": lambda c: f"not reachable ({c['errore']}): messages are lost until it is back",
    "telegram_tornato": lambda c: "✅ reachable again",
    "telegram_rifiuto": lambda c: f"Telegram refused {c['metodo']}: {c['descrizione']}",
    "chat_ignorata": lambda c: f"message from an unknown chat, id {c['chat']}, ignored: {c['testo']}",
    "comando_scaduto": lambda c: f"{c['testo']} not obeyed: sent {c['eta_s']} s ago",
    "notifica_fallita": lambda c: f"message not sent ({c['errore']})",
    # okxbot.prova
    "prova_avvio": lambda c: (
        f"🧪 order test · {c['asset']} · {'REAL ORDERS' if c['trading'] == '1' else 'reads only'} · times are UTC"
    ),
    "passo": _passo,
    "lettura_riprovata": lambda c: f"read again in 5 s: {c['messaggio']} ({c['codice']})",
    "solo_lettura": lambda c: "TRADING_ENABLED is off: only step 0 ran, steps 1-14 send real orders",
    "pulizia": lambda c: (
        f"clean-up: {_posizione_log(c['pos'])}, {c['ordini_propri']} bot orders left, equity {_breve(c['equity'])}"
    ),
    "pulizia_fallita": lambda c: f"the clean-up failed, CHECK THE ACCOUNT ON OKX: {c['errore']}",
    "riepilogo": lambda c: "🏁 order test passed" if c["ok"] == "1" else "🏁 order test FAILED",
}


def frase(evento: str, campi: dict[str, str]) -> str | None:
    """The sentence for a log event, None when it has none (the line is then printed as it is)."""
    f = FRASI.get(evento)
    return f(_Campi(campi)) if f else None


# ----------------------------------------------------------------------------------------- Telegram


def _num(x: float | None, cifre: int = 10) -> str:
    return "?" if x is None or not math.isfinite(x) else f"{x:,.{cifre}g}"


def base(inst_id: str) -> str:
    """The coin of an instrument: BTC for `BTC-USD_UM_XPERP-310404`."""
    return inst_id.split("-")[0]


def contratti(n: float) -> str:
    return f"{_num(abs(n))} contract{'' if abs(n) == 1 else 's'}"


def posizione(pos: float | None, s=None) -> str:
    """`long 0.0002 BTC (2 contracts)`; without the instrument `s`, the contracts alone."""
    if pos is None:
        return "not read yet"
    if not pos:
        return "flat"
    quanto = contratti(pos) if s is None else f"{_num(abs(pos) * s.ct_val)} {base(s.inst_id)} ({contratti(pos)})"
    return f"{'long' if pos > 0 else 'short'} {quanto}"


def problema(testo: str) -> str:
    return f"⚠️ Problem\n{testo}"


def risolto(testo: str) -> str:
    return f"✅ Resolved\n{testo}"


def avviato(trading: bool, utenti: list[str]) -> str:
    modo = "real orders" if trading else "dry run, no order is sent"
    return "\n".join([f"🚀 Bot started: {modo}", *utenti, "/status shows how it stands"])


_TITOLI = {
    "b": "Bought at the lower band",
    "t": "Take profit",
    "s": "Stop",
    "c": "Short closed",
    "f": "Closed on request",
    "x": "Test short opened",
}


def eseguito(nome: str, o, ruolo: str | None, pos: float, s, valuta: str) -> str:
    """One completed order: what, how much, at what price, and the position it leaves."""
    verbo = "Bought" if o.lato == "buy" else "Sold"
    moneta = o.riempito * s.ct_val
    quanti = contratti(o.riempito) if o.riempito >= o.sz else f"{_num(o.riempito)} of {contratti(o.sz)}"
    righe = [
        f"{ICONE.get(ruolo, '✋')} {_TITOLI.get(ruolo, f'{verbo} by hand')} · {nome}",
        f"{verbo} {_num(moneta)} {base(s.inst_id)} at {_num(o.prezzo_medio)}",
        f"Value: {moneta * o.prezzo_medio:,.2f} {valuta} ({quanti})",
        f"Position now: {posizione(pos, s)}",
    ]
    if ruolo is None and pos:
        righe.append("The bot manages it from here")
    return "\n".join(righe)


def mercato_incompleto(nome: str, ruolo: str, fatto: float, chiesto: float, stato: str) -> str:
    return (
        f"🛑 {RUOLI.get(ruolo, ruolo).capitalize()} not complete · {nome}\n"
        f"{_num(fatto)} of {_num(chiesto)} contracts filled at market ({stato})\nThe bot sends the rest"
    )


def cambiata_a_mano(nome: str, inst_id: str, da: float, a: float) -> str:
    return f"✋ {base(inst_id)} position changed by hand · {nome}\nFrom {posizione(da)} to {posizione(a)}" + (
        "\nThe bot manages it from here" if a else ""
    )


def filtro(nome: str, acceso: bool, giorno: str) -> str:
    if nome == "G":
        titolo = "🟢 G is open: buys allowed" if acceso else "🔴 G is closed: no new buys"
        dettaglio = f"BTC closed {'over' if acceso else 'under'} its 100-day mean on {giorno}"
        return f"{titolo}\n{dettaglio}" + ("" if acceso else "\nAn open position stays managed")
    titolo = "🐢 Turtle is on: no take profit" if acceso else "🐢 Turtle is off: take profit is back"
    return f"{titolo}\nBTC's daily trend {'started' if acceso else 'ended'} with the close of {giorno}"


def azzerato(nome: str) -> str:
    return f"🏁 {nome} is flat and paused\n/resume to trade again"


def stato_utente(
    nome: str, inst_id: str, s, pos, perche: str, ordini: list[str], m, armato, ora: str, pausa, fermo
) -> str:
    """One user's block in `/status`; `m` is the asset's market, None while it cannot be read."""
    righe = [f"📊 {nome} · {base(inst_id)}"]
    if fermo:
        righe.append(f"⛔ STOPPED: {fermo}")
    if pausa:
        righe.append("⏸️ Paused: no new buys")
    righe += [
        f"Position: {posizione(pos, s)}",
        f"State: {perche or 'not read yet'}",
        f"Orders: {', '.join(ordini) or 'none'}",
    ]
    if m is None:
        righe.append("⚠️ The market cannot be read")
    else:
        g = {True: "🟢 open", False: "🔴 closed"}.get(m.g, "⚠️ unreadable")
        t = {True: "on", False: "off"}.get(m.turtle, "unreadable")
        righe += [
            f"Price: {_num(m.ultimo_prezzo)}",
            f"Bands: {_num(m.barra.inferiore, 6)} - {_num(m.barra.superiore, 6)}",
            f"Stop level: {_num(m.barra.livello_stop, 6)}"
            + ("" if armato else " (disarmed: no buy until KAMA is touched)"),
            f"G: {g} · Turtle: {t}",
        ]
    return "\n".join([*righe, f"Last check: {ora}"])


AIUTO = (
    "🤖 Commands\n/status: how it stands\n/pause: no new buys\n/resume: back to normal\n"
    "/flat confirm: close everything and pause\n\nAdd USER1 to a command to address one user"
)


def conferma_azzera(bersagli: str, comando: str) -> str:
    return (
        f"❓ Close everything for {bersagli}?\nThe bot's orders are cancelled, the whole position is closed at market, "
        f"then it pauses\nTo do it, send: {comando}"
    )
