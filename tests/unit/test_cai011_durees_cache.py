"""Tests de CAI-011 : durées journalisées, Toby paresseux, cache des moteurs."""

import io
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import chess
import chess.engine
import chess.pgn
import pandas as pd
import pytest
from chess.engine import Cp, PovScore
from openai import OpenAI

from caissAI.bin import game_analyzer, llm_comments, nags
from caissAI.bin.engine_cache import EngineCache, open_engine_cache
from caissAI.bin.game_analyzer import evaluate_candidates, process_game
from caissAI.bin.toby import TobyEngine
from tests.conftest import FakeTobyUci, make_fake_toby
from tests.unit.test_moments import _PGN_316

_ELO = 1500
_CONFIG = Path(game_analyzer.__file__).parent.parent / "config"


def _stockfish() -> MagicMock:
    """Stockfish simulé : évaluation fonction de la position, analyses comptées."""

    def analyse(
        board: chess.Board,
        limit: Any,
        multipv: int | None = None,
        root_moves: list[chess.Move] | None = None,
    ) -> Any:
        moves = [m for m in board.legal_moves if root_moves is None or m in root_moves]

        def info(move: chess.Move, rank: int) -> dict[str, Any]:
            cp = (sum(map(ord, board.fen())) * 7 + rank * 90) % 300 - 150
            return {"score": PovScore(Cp(cp), board.turn), "pv": [move], "depth": 12}

        lines = [info(m, i) for i, m in enumerate(moves)]
        return lines[0] if multipv is None else lines[:multipv]

    engine = MagicMock(spec=chess.engine.SimpleEngine)
    engine.analyse.side_effect = analyse
    engine.id = {"name": "Stockfish test"}
    return engine


def _game() -> chess.pgn.Game:
    game = chess.pgn.read_game(io.StringIO(_PGN_316))
    assert game is not None
    return game


def _play(
    toby: TobyEngine,
    stockfish: MagicMock,
    cache: EngineCache | None = None,
    **kwargs: Any,
) -> chess.pgn.Game:
    client = OpenAI(api_key="test")
    with (
        patch.object(chess.engine.SimpleEngine, "popen_uci", return_value=stockfish),
        patch.object(
            client.responses,
            "create",
            return_value=SimpleNamespace(output_text="Résumé."),
        ),
    ):
        return process_game(
            _game(),
            _CONFIG,
            Path("stockfish"),
            toby,
            1,
            client,
            **{"comment": False, "engine_cache": cache, **kwargs},
        )


def test_durees_par_etape_journalisees(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    _play(make_fake_toby()[0], _stockfish(), comment=True, moments_out=[])
    lines = [r.getMessage() for r in caplog.records if "étape" in r.getMessage()]
    for step in (
        "ouverture",
        "get_move_probs",
        "evaluate_game",
        "evaluate_candidates",
        "build_moments",
        "appel LLM",
    ):
        assert any(f"étape {step} : " in line and " s (" in line for line in lines)
    assert any("Toby" in line and "Stockfish" in line for line in lines)
    assert any("synthèse" in r.getMessage() for r in caplog.records)


def test_tokens_llm_journalises(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    usage = SimpleNamespace(
        input_tokens=1200,
        input_tokens_details=SimpleNamespace(cached_tokens=1024),
        output_tokens=300,
        output_tokens_details=SimpleNamespace(reasoning_tokens=64),
    )
    client = OpenAI(api_key="test")
    with patch.object(
        client.responses,
        "create",
        return_value=SimpleNamespace(output_text="{}", usage=usage),
    ):
        llm_comments.request_comments(client, {}, "Blanc - Noir")
    messages = [r.getMessage() for r in caplog.records if "Tokens" in r.getMessage()]
    assert messages == [
        "Tokens OpenAI Blanc - Noir : entrée 1200 (dont 1024 en cache), "
        "sortie 300 (dont 64 de raisonnement)"
    ]


def _trap_row(played_probs: dict[str, float]) -> dict[str, Any]:
    """Les Noirs jouent e5 au lieu du meilleur d5 (voir `test_nags`)."""
    game = chess.pgn.Game()
    game.headers["WhiteElo"] = game.headers["BlackElo"] = str(_ELO)
    node = game.add_variation(chess.Move.from_uci("e2e4")).add_variation(
        chess.Move.from_uci("e7e5")
    )
    return {
        "node": node,
        "played_move": chess.Move.from_uci("e7e5"),
        "is_forced": False,
        "player_elo": _ELO,
        "opponent_elo": _ELO,
        "best_move_variation": [chess.Move.from_uci("d7d5")],
        "quick_best_move_before": chess.Move.from_uci("d7d5"),
        "next_move_probs": played_probs,
        "before_move_score": PovScore(Cp(0), chess.BLACK),
        "played_move_eval.score": PovScore(Cp(0), chess.BLACK),
    }


def _first_reply_engine() -> MagicMock:
    """Seule la première réponse légale est bonne ; les autres perdent 200 cp."""
    engine = _stockfish()

    def analyse(
        board: chess.Board,
        limit: Any,
        multipv: int | None = None,
        root_moves: list[chess.Move] | None = None,
    ) -> Any:
        legal = list(board.legal_moves)
        moves = [m for m in legal if root_moves is None or m in root_moves]
        if multipv == 1:
            moves = legal[:1]
        return [
            {
                "pv": [m],
                "score": PovScore(Cp(0 if m == legal[0] else -200), board.turn),
            }
            for m in moves[:multipv]
        ]

    engine.analyse.side_effect = analyse
    return engine


def test_toby_meilleur_coup_si_seuils_passes() -> None:
    after = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    first = next(iter(after.legal_moves)).uci()
    others = [m.uci() for m in after.legal_moves if m.uci() != first]
    traps = {first: 0.1, **{m: 0.9 / len(others) for m in others}}  # P_err = 0.9
    calm = {first: 0.95, others[0]: 0.05}  # P_err = 0.05 : le `!?` échoue
    for probs, expected_calls in ((calm, 0), (traps, 1)):
        toby, fake = make_fake_toby({"d2d4": 1.0})
        with patch.object(
            chess.engine.SimpleEngine, "popen_uci", return_value=_first_reply_engine()
        ):
            df = evaluate_candidates(
                pd.DataFrame([_trap_row(probs)]), Path("stockfish"), toby, 1
            )
        assert len(fake.calls) == expected_calls
        assert isinstance(df.iloc[0]["trap"], nags.Trap) == bool(expected_calls)


def test_cache_moteurs_relance_sans_appel(tmp_path: Path) -> None:
    cache = EngineCache(tmp_path / "engines")
    toby, fake = make_fake_toby()
    toby.cache = cache
    stockfish = _stockfish()
    first = _play(toby, stockfish, cache)
    toby_calls, stockfish_calls = len(fake.calls), stockfish.analyse.call_count
    assert toby_calls > 0
    assert stockfish_calls > 0

    again = _play(toby, stockfish, cache)

    assert len(fake.calls) == toby_calls
    assert stockfish.analyse.call_count == stockfish_calls
    assert str(again) == str(first)


def test_cache_moteurs_cle_classements(tmp_path: Path) -> None:
    cache = EngineCache(tmp_path / "engines")
    fake = FakeTobyUci({"e2e4": 1.0})
    toby = TobyEngine(fake, cache=cache)
    board = chess.Board()
    toby.move_probs(board, 1500, 1500)
    toby.move_probs(board, 1500, 1500)
    assert len(fake.calls) == 1
    toby.move_probs(board, 1600, 1500)  # autres classements : défaut de cache
    assert len(fake.calls) == 2
    toby.move_probs(board, 1500, 1500, "180+2")  # autre cadence : défaut de cache
    assert len(fake.calls) == 3
    other_source = TobyEngine(fake, rating_source="Lichess Blitz", cache=cache)
    other_source.move_probs(board, 1500, 1500)  # autre source : défaut de cache
    assert len(fake.calls) == 4


def test_cache_moteurs_desactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAISSAI_DATA_DIR", str(tmp_path / "data"))
    assert open_engine_cache(disabled=True) is None
    cache = open_engine_cache(disabled=False)
    assert cache is not None
    toby, fake = make_fake_toby()
    stockfish = _stockfish()

    _play(toby, stockfish, None)
    calls = len(fake.calls)
    _play(toby, stockfish, None)

    assert len(fake.calls) == 2 * calls  # rien n'est relu
    assert not (tmp_path / "data").exists()  # rien n'est écrit


def test_cache_moteurs_ecriture_atomique(tmp_path: Path) -> None:
    cache = EngineCache(tmp_path)
    cache.store("toby", {"a": 1}, {"e2e4": 1.0})
    assert cache.lookup("toby", {"a": 1}) == (True, {"e2e4": 1.0})
    (path,) = tmp_path.rglob("*.json")
    path.write_text('{"cle": "tronqu', encoding="utf-8")  # fichier tronqué
    assert cache.lookup("toby", {"a": 1}) == (False, None)
    assert not list(tmp_path.rglob("*.tmp"))


def test_reply_es_limite_aux_reponses_toby() -> None:
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    legal = [m.uci() for m in board.legal_moves]
    assert len(legal) > 20
    probs = {"g1f3": 0.7, "f1c4": 0.2, "d2d3": 0.1}
    engine = _stockfish()
    analysed: list[list[str]] = []
    base = engine.analyse.side_effect

    def analyse(
        board: chess.Board, limit: Any, multipv: int | None = None, **kwargs: Any
    ) -> Any:
        result = base(board, limit, multipv, **kwargs)
        analysed.append([i["pv"][0].uci() for i in result])
        return result

    engine.analyse.side_effect = analyse

    replies = nags.reply_es(board, engine, _ELO, probs)

    best = analysed[0]
    assert len(best) == 1  # meilleure réponse de Stockfish : multipv=1
    assert sorted(analysed[1]) == sorted(probs)  # puis `searchmoves` = Toby
    assert set(replies) == {*probs, *best}
    assert engine.analyse.call_count == 2
