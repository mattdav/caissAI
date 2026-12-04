"""Tests des questions du joueur : lecture, sélection, lignes, PGN conservé, cache."""

import io
import json
import logging
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import chess.pgn
import pytest

from caissAI.bin import llm_comments, moments
from caissAI.bin.questions import PLAYER_LINES_MAX, read_questions
from tests.unit.test_llm_comments import _annotate, _dossiers, _Llm
from tests.unit.test_moments import _PGN_316, _run

_HEADERS = """[Event "Test"]
[White "Blanc"]
[Black "Noir"]
[WhiteElo "1500"]
[BlackElo "1500"]
[Result "*"]
"""

# Partie 315 : 7.h3 est joué pour éviter 7.c3 Fg4 (demi-coup 13).
_QUESTION_H3 = (
    "Q: j'ai joué 7.h3 pour éviter 7.c3 Fg4, pourquoi Fg4 n'était-il pas "
    "une vraie menace ici ?"
)
_PGN_315 = (
    _HEADERS
    + "\n1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 4.Ba4 Nf6 5.O-O Be7 6.Re1 d6 "
    + f"7.h3 {{{_QUESTION_H3}}} (7.c3 Bg4) 7...O-O 8.c3 Na5 9.Bc2 c5 10.d4 Qc7 "
    + "11.Nbd2 cxd4 12.cxd4 Nc6 13.Nb3 a5 14.Be3 a4 15.Nbd2 Bd7 *\n"
)


@pytest.fixture(autouse=True)
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Cache et données dans le dossier temporaire du test."""
    path = tmp_path / "data"
    monkeypatch.setenv("CAISSAI_DATA_DIR", str(path))
    return path


def _ask(pgn: str, plies: list[int], text: str = "Q: pourquoi ?") -> str:
    """`pgn` avec la question `text` après chacun des demi-coups `plies`."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None
    for node in game.mainline():
        if node.ply() in plies:
            node.comment = text
    return str(game)


def _plies(llm: _Llm) -> list[int]:
    """Demi-coups des dossiers envoyés dans l'unique requête."""
    assert len(llm.bodies) == 1
    return [d["demi_coup"] for d in _dossiers(llm.bodies[0])]


def test_question_lue(caplog: pytest.LogCaptureFixture) -> None:
    pgn = "1. e4 {  Q: pourquoi e4 ?} e5 (1... c5 {Q: ignorée}) 2. Nf3 {Nf3} *"
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None
    with caplog.at_level(logging.WARNING):
        questions = read_questions(game)
    assert [(q.ply, q.texte) for q in questions] == [(1, "pourquoi e4 ?")]
    assert "1...c5" in caplog.text


def test_question_toujours_commentee(tmp_path: Path) -> None:
    pgn = _ask(_PGN_316, [19])
    with patch.object(moments, "is_tactical", return_value=True):
        _run(tmp_path, "out.pgn", tmp_path / "m.json", pgn)
    data = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    dossiers = data["parties"][0]["moments"]
    assert [d["demi_coup"] for d in dossiers] == [19]
    assert dossiers[0]["signaux"] == ["question"]
    assert dossiers[0]["question"]["texte"] == "pourquoi ?"


def test_questions_hors_quota(tmp_path: Path) -> None:
    llm = _Llm()
    _annotate(tmp_path, llm, pgn=_ask(_PGN_316, [19, 22, 25]), deep_comments=2)
    assert _plies(llm) == [19, 22, 25]


def test_questions_completees(tmp_path: Path) -> None:
    llm = _Llm()
    _annotate(tmp_path, llm, pgn=_ask(_PGN_316, [19]), deep_comments=4)
    plies = _plies(llm)
    assert len(plies) == 4
    assert 19 in plies


def test_questions_sans_quota_ni_appel(tmp_path: Path) -> None:
    llm = _Llm()
    _annotate(tmp_path, llm, pgn=_ask(_PGN_316, [19]), deep_comments=0)
    assert _plies(llm) == [19]
    llm = _Llm()
    out = _annotate(
        tmp_path, llm, pgn=_ask(_PGN_316, [19]), comment=False, deep_comments=4
    )
    assert llm.bodies == []
    game = chess.pgn.read_game(io.StringIO(out))
    assert game is not None
    node = next(n for n in game.mainline() if n.ply() == 19)
    assert node.comment.startswith("Q: pourquoi ?")


def test_ligne_du_joueur_au_dossier(tmp_path: Path) -> None:
    def cite(i: int, item: dict[str, Any]) -> dict[str, Any]:
        if item["ply"] == 13:
            item["commentaire"] = "Après 7.c3 Fg4, le coup 7.h3 gagne un temps."
        return item

    llm = _Llm(cite)
    out = _annotate(tmp_path, llm, pgn=_PGN_315, deep_comments=0)
    dossiers = _dossiers(llm.bodies[0])
    assert [d["demi_coup"] for d in dossiers] == [13]
    question = dossiers[0]["question"]
    assert question["texte"] == _QUESTION_H3.removeprefix("Q: ")
    (ligne,) = question["lignes_du_joueur"]
    assert ligne["depart"] == "7."
    assert ligne["coups"] == ["c3", "Fg4"]
    assert ligne["stockfish"]["lignes"]
    assert chess.Board(ligne["fen_finale"]).turn == chess.WHITE
    game = chess.pgn.read_game(io.StringIO(out))
    assert game is not None
    node = next(n for n in game.mainline() if n.ply() == 13)
    assert node.comment.startswith(_QUESTION_H3)
    assert "7.c3 Fg4" in node.comment.split(" — ", 1)[1]


def test_ligne_hors_dossier_rejetee(tmp_path: Path) -> None:
    def invente(i: int, item: dict[str, Any]) -> dict[str, Any]:
        if item["ply"] == 13:
            item["commentaire"] = "Après 7.c3 Fe6, rien."
        return item

    out = _annotate(tmp_path, _Llm(invente), pgn=_PGN_315, deep_comments=0)
    game = chess.pgn.read_game(io.StringIO(out))
    assert game is not None
    node = next(n for n in game.mainline() if n.ply() == 13)
    assert node.comment.startswith(_QUESTION_H3)
    assert "Réponse rejetée par la vérification" in node.comment
    assert "rien" not in node.comment


def test_lignes_du_joueur_plafonnees(caplog: pytest.LogCaptureFixture) -> None:
    variantes = " ".join(f"({m})" for m in ("1. d4", "1. c4", "1. Nf3", "1. g3"))
    game = chess.pgn.read_game(io.StringIO(f"1. e4 {{Q: pourquoi ?}} {variantes} *"))
    assert game is not None
    with caplog.at_level(logging.WARNING):
        (question,) = read_questions(game)
    assert len(question.lignes) == PLAYER_LINES_MAX
    assert [line.moves[0].uci() for line in question.lignes] == [
        "d2d4",
        "c2c4",
        "g1f3",
    ]
    assert "1.e4" in caplog.text


def test_pgn_du_joueur_conserve(tmp_path: Path) -> None:
    game = chess.pgn.read_game(io.StringIO(_PGN_316))
    assert game is not None
    nodes = {n.ply(): n for n in game.mainline()}
    nodes[19].comment = "ma remarque"
    nodes[19].nags = {chess.pgn.NAG_GOOD_MOVE}
    parent = nodes[19].parent
    assert parent is not None
    parent.add_line([chess.Move.from_uci("d1d2")], comment="ma variante")
    nodes[28].comment = "fin"
    out = _run(tmp_path, "out.pgn", None, str(game))
    result = chess.pgn.read_game(io.StringIO(out.read_text(encoding="utf-8")))
    assert result is not None
    kept = {n.ply(): n for n in result.mainline()}
    assert kept[19].comment.startswith("ma remarque")
    assert kept[19].nags == {chess.pgn.NAG_GOOD_MOVE}
    assert kept[19].parent is not None
    (variation,) = kept[19].parent.variations[1:]
    assert variation.move == chess.Move.from_uci("d1d2")
    assert variation.comment == "ma variante"
    assert kept[28].comment.startswith("fin — Espérance de gain")
    assert result.headers["Annotator"] == "CaïssAI"


def test_cache_question(tmp_path: Path) -> None:
    une = _ask(_PGN_316, [19], "Q: pourquoi ?")
    autre = _ask(_PGN_316, [19], "Q: et si Fe6 ?")
    assert llm_comments.cache_key(une, 4, None, "m") != llm_comments.cache_key(
        autre, 4, None, "m"
    )
    llm = _Llm()
    _annotate(tmp_path, llm, pgn=une)
    _annotate(tmp_path, llm, pgn=une)
    assert len(llm.bodies) == 1
    _annotate(tmp_path, llm, pgn=autre)
    assert len(llm.bodies) == 2


def test_sortie_caissai_ignoree(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pgn = _PGN_316.replace('[Result "*"]', '[Result "*"]\n[Annotator "CaïssAI"]')
    with caplog.at_level(logging.WARNING):
        out = _run(tmp_path, "out.pgn", None, pgn)
    assert not out.exists()
    assert "sortie de caissAI" in caplog.text


def test_question_rejetee_relancee(
    tmp_path: Path, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    calls = {"n": 0}

    def invente_une_fois(i: int, item: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            item["commentaire"] = "Après 7.c3 Fe6, rien."
        return item

    llm = _Llm(invente_une_fois)
    out = _annotate(tmp_path, llm, pgn=_PGN_315, deep_comments=0)
    assert len(llm.bodies) == 2
    assert [d["demi_coup"] for d in _dossiers(llm.bodies[1])] == [13]
    assert "rejeté par la vérification : ligne absente" in llm.bodies[1]["input"]
    game = chess.pgn.read_game(io.StringIO(out))
    assert game is not None
    node = next(n for n in game.mainline() if n.ply() == 13)
    assert node.comment.startswith(_QUESTION_H3)
    assert "Que change ce coup ?" in node.comment
    assert "Réponse rejetée" not in node.comment

    shutil.rmtree(data_dir / "cache")
    llm = _Llm(lambda i, item: {**item, "commentaire": "Après 7.c3 Fe6, rien."})
    with caplog.at_level(logging.WARNING):
        out = _annotate(tmp_path, llm, "deux.pgn", pgn=_PGN_315, deep_comments=0)
    assert len(llm.bodies) == 2  # un seul nouvel essai
    game = chess.pgn.read_game(io.StringIO(out))
    assert game is not None
    node = next(n for n in game.mainline() if n.ply() == 13)
    assert node.comment.startswith(_QUESTION_H3)
    assert "Réponse rejetée par la vérification : ligne absente" in node.comment
    assert "sans réponse" in caplog.text
