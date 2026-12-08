"""Tests du pilote de Toby (``caissAI.bin.toby``) sur un moteur UCI simulé."""

from typing import Any

import chess
import chess.engine
import pytest

from caissAI.bin.toby import (
    ENGINE_TIMEOUT_SECONDS,
    TobyEngine,
    launch_command,
    read_distribution,
    time_control_from_header,
)
from tests.conftest import FakeTobyUci, make_fake_toby

# Sortie réelle de Toby 2.0 (`Display` = `Nibbler`), position 1.e4 e5, Elo 1199 /
# 1099 : bloc provisoire, puis bloc final. Colonnes après `P` omises.
TOBY_2_PROVISOIRE = [
    "f1b5  (10  ) N:     138 (+ 0) (P:  0.14%)",
    "c2c3  (9   ) N:     157 (+ 0) (P:  0.16%)",
    "f2f4  (8   ) N:     305 (+ 0) (P:  0.31%)",
    "d1f3  (7   ) N:     316 (+ 0) (P:  0.32%)",
    "d2d3  (6   ) N:     862 (+ 0) (P:  0.86%)",
    "d2d4  (5   ) N:    2679 (+ 0) (P:  2.68%)",
    "d1h5  (4   ) N:    2714 (+ 0) (P:  2.71%)",
    "b1c3  (3   ) N:    7203 (+ 0) (P:  7.20%)",
    "f1c4  (2   ) N:   14103 (+ 0) (P: 14.10%)",
    "g1f3  (1   ) N:   70827 (+ 0) (P: 70.83%)",
    "node  (  1) N:  100000 (+ 0) (P:  0.00%)",
    "toby others 0.0069 19",
    "Toby (provisional): Nf3 70.8% Bc4 14.1% Nc3 7.2% Qh5 2.7% d4 2.7% d3 0.9%",
]
TOBY_2_FINAL = [
    "f2f4  (8   ) N:     287 (+ 0) (P:  0.31%)",
    "d1f3  (7   ) N:     291 (+ 0) (P:  0.32%)",
    "d2d3  (6   ) N:     835 (+ 0) (P:  0.86%)",
    "d1h5  (5   ) N:    2540 (+ 0) (P:  2.71%)",
    "d2d4  (4   ) N:    2593 (+ 0) (P:  2.68%)",
    "b1c3  (3   ) N:    7047 (+ 0) (P:  7.20%)",
    "f1c4  (2   ) N:   13767 (+ 0) (P: 14.10%)",
    "g1f3  (1   ) N:   71718 (+ 0) (P: 70.83%)",
    "node  (  1) N:  100000 (+ 0) (P:  0.00%)",
    "toby others 0.0092 21",
    "Toby: Nf3 71.7% Bc4 13.8% Nc3 7.0% d4 2.6% Qh5 2.5% d3 0.8%",
]


def test_toby_lecture_probabilites() -> None:
    # Le bloc provisoire est ignoré : seul le dernier bloc compte.
    assert read_distribution([*TOBY_2_PROVISOIRE, *TOBY_2_FINAL]) == {
        "g1f3": 0.71718,
        "f1c4": 0.13767,
        "b1c3": 0.07047,
        "d2d4": 0.02593,
        "d1h5": 0.0254,
        "d2d3": 0.00835,
        "d1f3": 0.00291,
        "f2f4": 0.00287,
    }
    toby, _ = make_fake_toby({"e2e4": 0.42, "d2d4": 0.31})
    assert toby.move_probs(chess.Board(), 1500, 1500) == {"e2e4": 0.42, "d2d4": 0.31}


def test_toby_coup_absent_proba_nulle() -> None:
    toby, _ = make_fake_toby({"e2e4": 0.9, "d2d4": 0.1})
    probs = toby.move_probs(chess.Board(), 1500, 1500)
    assert "a2a3" not in probs
    assert probs.get("a2a3", 0.0) == 0.0
    assert read_distribution([]) == {}


def test_toby_elo_par_camp() -> None:
    toby, fake = make_fake_toby()
    toby.move_probs(chess.Board(), 1800, 1400)
    black_to_move = chess.Board()
    black_to_move.push_uci("e2e4")
    toby.move_probs(black_to_move, 1400, 1800)
    # Dans les deux cas : les Blancs 1800, les Noirs 1400.
    for _, options in fake.calls:
        assert (options["White Rating"], options["Black Rating"]) == (1800, 1400)


def test_toby_cadence_depuis_pgn() -> None:
    toby, fake = make_fake_toby(time_control="Rapid")
    toby.move_probs(chess.Board(), 1500, 1500)
    toby.move_probs(chess.Board(), 1500, 1500, "180+2")
    toby.move_probs(chess.Board(), 1500, 1500, "-")
    assert [options["Time Control"] for _, options in fake.calls] == [
        "Rapid",
        "Blitz",
        "Rapid",
    ]
    assert time_control_from_header("5400+30") == "Classical"


def test_toby_options_au_lancement() -> None:
    _, fake = make_fake_toby(rating_source="Lichess Blitz")
    assert fake.set_options["Rating Source"] == "Lichess Blitz"
    assert fake.set_options["Display"] == "Nibbler"


def test_launch_delai_de_chargement(monkeypatch: pytest.MonkeyPatch) -> None:
    # Toby charge son réseau en une dizaine de secondes : le délai par défaut de
    # python-chess (10 s) est trop court.
    seen: dict[str, Any] = {}

    def fake_popen(command: list[str], **kwargs: Any) -> FakeTobyUci:
        seen.update(kwargs)
        return FakeTobyUci()

    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", fake_popen)
    TobyEngine.launch("/bin/sh")
    assert seen["timeout"] == ENGINE_TIMEOUT_SECONDS > 10


def test_launch_command_introuvable() -> None:
    with pytest.raises(FileNotFoundError):
        launch_command("/inexistant/toby")
