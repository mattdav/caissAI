"""Tests du pilote de Toby (``caissAI.bin.toby``) sur un moteur UCI simulé."""

import chess
import pytest

from caissAI.bin.toby import (
    launch_command,
    read_distribution,
    time_control_from_header,
)
from tests.conftest import make_fake_toby, toby_lines


def test_toby_lecture_probabilites() -> None:
    # Le bloc provisoire est ignoré : seul le dernier bloc compte.
    lines = toby_lines({"e2e4": 0.42, "d2d4": 0.31, "g1f3": 0.0123})
    assert read_distribution(lines) == {"e2e4": 0.42, "d2d4": 0.31, "g1f3": 0.0123}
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


def test_launch_command_introuvable() -> None:
    with pytest.raises(FileNotFoundError):
        launch_command("/inexistant/toby")
