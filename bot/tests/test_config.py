"""The configuration read from the environment (§3.6, §3.8)."""

from __future__ import annotations

from okxbot.config import URL_EEA, Ripiego, leggi

BASE = {
    "ASSET1": "BTC-USD_UM_XPERP-310404",
    "ASSET2": "ETH-USD_UM_XPERP-310404",
    "ASSET3": "SOL-USD_UM_XPERP-310404",
}


def utente(n: int, slot: str = "ASSET1", **extra) -> dict:
    p = f"USER{n}_"
    return {
        p + "OKX_API_KEY": f"k{n}",
        p + "OKX_SECRET_KEY": f"s{n}",
        p + "OKX_PASSPHRASE": f"f{n}",
        p + "ASSET": slot,
        p + "MAX_NOTIONAL": "500",
        **{p + k: v for k, v in extra.items()},
    }


def test_users_are_found_by_scanning_and_gaps_are_kept() -> None:
    cfg = leggi({**BASE, **utente(1), **utente(3, "ASSET2")})
    assert [u.nome for u in cfg.utenti] == ["USER1", "USER3"]
    assert cfg.utenti[1].inst_id == "ETH-USD_UM_XPERP-310404"
    # ASSET3 is set but nobody links to it: it is not loaded.
    assert cfg.asset == {"ASSET1": BASE["ASSET1"], "ASSET2": BASE["ASSET2"]}


def test_defaults_and_safe_switches() -> None:
    cfg = leggi({**BASE, **utente(1)})
    u = cfg.utenti[0]
    assert (u.wallet, u.leva, u.max_notional) == (100.0, 1, 500.0)
    assert not cfg.trading_abilitato  # off unless asked for
    assert (cfg.ciclo_secondi, cfg.livello_log, cfg.url_base) == (10, "INFO", URL_EEA)
    assert cfg.ripieghi == ()


def test_invalid_values_fall_back_and_are_reported() -> None:
    env = {**BASE, **utente(1, WALLET="5O", LEVERAGE="0"), "CYCLE_SECONDS": "500", "LOG_LEVEL": "loud"}
    cfg = leggi(env)
    assert cfg.utenti[0].wallet == 100.0 and cfg.utenti[0].leva == 1 and cfg.ciclo_secondi == 10
    assert set(cfg.ripieghi) == {
        Ripiego("USER1_WALLET", "5O", "100"),
        Ripiego("USER1_LEVERAGE", "0", "1"),
        Ripiego("CYCLE_SECONDS", "500", "10"),
        Ripiego("LOG_LEVEL", "loud", "INFO"),
    }


def test_valid_values_are_taken() -> None:
    env = {**BASE, **utente(2, WALLET="50", LEVERAGE="3"), "CYCLE_SECONDS": "30", "TRADING_ENABLED": "1"}
    cfg = leggi(env)
    assert (cfg.utenti[0].wallet, cfg.utenti[0].leva, cfg.ciclo_secondi) == (50.0, 3, 30)
    assert cfg.trading_abilitato


def test_unusable_users_are_excluded_with_a_reason() -> None:
    env = {
        **BASE,
        **utente(1, MAX_NOTIONAL="abc"),
        **utente(2, slot="ASSET9"),
        **{k: v for k, v in utente(4).items() if not k.endswith("PASSPHRASE")},
        "ASSET2": "",
        **utente(5, slot="ASSET2"),
    }
    cfg = leggi(env)
    assert cfg.utenti == ()
    assert [n for n, _ in cfg.esclusi] == ["USER1", "USER2", "USER4", "USER5"]


def test_no_secret_in_repr() -> None:
    cfg = leggi({**BASE, **utente(7), "TELEGRAM_BOT_TOKEN": "tok-secret", "TELEGRAM_CHAT_ID": "1"})
    testo = repr(cfg)
    assert "k7" not in testo and "s7" not in testo and "f7" not in testo and "tok-secret" not in testo


def test_an_infinite_cap_is_no_cap_and_is_refused() -> None:
    for cattivo in ("inf", "Infinity", "nan", "-5", "1e400"):
        cfg = leggi({**BASE, **utente(1, MAX_NOTIONAL=cattivo)})
        assert cfg.utenti == () and cfg.esclusi[0][0] == "USER1", cattivo


def test_a_user_number_that_would_not_fit_a_client_order_id_is_ignored() -> None:
    cfg = leggi({**BASE, **utente(9999), **utente(12345)})
    assert [u.nome for u in cfg.utenti] == ["USER9999"]


def test_the_okx_host_must_be_okx_over_https() -> None:
    for buono in ("https://eea.okx.com", "https://www.okx.com/", "https://my.okx.com", "http://127.0.0.1:9"):
        assert leggi({"OKX_BASE_URL": buono}).url_base == buono.rstrip("/"), buono
    for cattivo in (
        "http://eea.okx.com",  # cleartext: the passphrase would travel unencrypted
        "https://eea.okx.com.attacker.net",
        "https://okx.com@attacker.net",
        "https://attacker.net/eea.okx.com",
        "https://eea.okx.com/api",
        "ftp://eea.okx.com",
    ):
        cfg = leggi({"OKX_BASE_URL": cattivo})
        assert cfg.url_base == URL_EEA and cfg.ripieghi[0].variabile == "OKX_BASE_URL", cattivo
