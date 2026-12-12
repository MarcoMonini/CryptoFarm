"""The image installs `requirements.lock` with --no-deps: its direct pins must be pyproject.toml's."""

from __future__ import annotations

import pathlib
import re
import tomllib

RADICE = pathlib.Path(__file__).resolve().parents[1]


def _nome(x: str) -> str:
    return re.sub(r"[-_.]+", "-", x).lower()


def test_the_lock_carries_every_direct_pin_of_pyproject() -> None:
    progetto = tomllib.loads((RADICE / "pyproject.toml").read_text())["project"]["dependencies"]
    diretti = dict(_nome(d).split("==") for d in progetto)
    righe = [r for r in (RADICE / "requirements.lock").read_text().splitlines() if r and not r.startswith("#")]
    bloccati = dict(_nome(r).split("==") for r in righe)
    assert all("==" in d for d in progetto), "pyproject pins every direct dependency exactly"
    assert {k: bloccati.get(k) for k in diretti} == diretti
    assert not {"streamlit", "pyarrow", "scipy", "plotly"} & set(bloccati), "none of the page's weight"
