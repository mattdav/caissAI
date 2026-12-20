"""Tests du banc d'évaluation des NAGs (CAI-012), sur des parties synthétiques."""

import io
import json
from pathlib import Path
from typing import Any

import chess
import chess.pgn
from chess.pgn import Game

from caissAI.banc.__main__ import Analyser, run_bench
from caissAI.banc.comparaison import author_nags, compare_moves, tally
from caissAI.bin.utils import get_folder_path

# Ruy Lopez : la théorie s'arrête au 10e coup des noirs (demi-coup 20).
OPENING = (
    "1. e4{c1} e5 2. Nf3 Nc6 3. Bb5{c3} a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 "
    "8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 11. Nbd2 Bb7 12. Bc2 Re8 13. a4 Bf8 "
    "14. Nf1 g6 15. Ng3 *"
)
THEORY = 20


def _game(movetext: str, headers: str = "") -> Game:
    game = chess.pgn.read_game(io.StringIO(f"{headers}\n{movetext}"))
    assert game is not None
    return game


def _fact(node: chess.pgn.GameNode, nag: int | None = None) -> dict[str, Any]:
    """Fait de `process_game(facts_out=...)` sans critères évalués."""
    return {
        "node": node,
        "is_forced": False,
        "played_move_proba": 0.05,
        "nag_dict": {
            "nag": [] if nag is None else [nag],
            "es_after_move": 0.6,
            "es_after_before_delta": 0.0,
            "es_after_two_moves_before_delta": 0.0,
        },
        "brilliance": None,
        "trap": None,
        "best_move_variation": [chess.Move.from_uci("e2e4")],
    }


def _analyser(nags: dict[int, int] | None = None) -> Analyser:
    """Analyse simulée : un fait par coup, avec les NAGs de caissAI donnés."""

    def analyse(game: Game) -> list[dict[str, Any]]:
        return [_fact(node, (nags or {}).get(node.ply())) for node in game.mainline()]

    return analyse


def test_banc_nags_ligne_principale() -> None:
    game = _game("1. e4 $3 (1. d4 $1) e5 (1... c5 $5) 2. Nf3 $6 *")
    assert author_nags(game) == {1: 3, 3: 6}


def test_banc_theorie_exclue() -> None:
    movetext = OPENING.replace("3. Bb5{c3}", "3. Bb5 $3").replace(
        "15. Ng3", "15. Ng3 $1"
    )
    game = _game(movetext)
    author = author_nags(game)
    assert author == {5: 3, 29: 1}
    facts = [_fact(node) for node in game.mainline()]
    records = compare_moves("g", author, facts, THEORY)
    assert [r["demi_coup"] for r in records] == list(range(THEORY + 1, 30))
    counts = tally(records)
    assert counts["!!"]["annotes"] == 0
    assert counts["!"] == {"annotes": 1, "trouves": 0, "manques": 1, "inventes": 0}


def test_banc_tableau_accord() -> None:
    pairs = [
        (3, 3),  # `!!` trouvé
        (3, None),  # `!!` manqué
        (1, 5),  # `!` manqué (autre NAG) ; le `!?` de caissAI n'est pas inventé
        (None, 4),  # `??` inventé
        (4, 2),  # `??` manqué (autre NAG)
        (None, None),  # coup sans NAG
        (None, 3),  # `!!` inventé
    ]
    records = [{"auteur": a, "caissai": c} for a, c in pairs]
    counts = tally(records)
    assert counts["!!"] == {"annotes": 2, "trouves": 1, "manques": 1, "inventes": 1}
    assert counts["!"] == {"annotes": 1, "trouves": 0, "manques": 1, "inventes": 0}
    assert counts["!?"] == {"annotes": 0, "trouves": 0, "manques": 0, "inventes": 0}
    assert counts["??"] == {"annotes": 1, "trouves": 0, "manques": 1, "inventes": 1}
    assert counts["?"] == {"annotes": 0, "trouves": 0, "manques": 0, "inventes": 0}
    assert counts["?!"] == {"annotes": 0, "trouves": 0, "manques": 0, "inventes": 0}


def _reference(tmp_path: Path, movetext: str, headers: str) -> Path:
    reference = tmp_path / "reference.pgn"
    reference.write_text(f"{headers}\n\n{movetext}\n", encoding="utf-8")
    return reference


def test_banc_elo_par_defaut(tmp_path: Path) -> None:
    seen: list[dict[str, str]] = []
    analyse = _analyser()

    def spy(game: Game) -> list[dict[str, Any]]:
        seen.append(dict(game.headers))
        return analyse(game)

    reference = _reference(
        tmp_path, OPENING, '[White "A"]\n[Black "B"]\n[WhiteElo "2700"]'
    )
    sortie = tmp_path / "sortie"
    run_bench(reference, sortie, 2400, get_folder_path("config"), spy)
    assert seen[0]["WhiteElo"] == "2700"
    assert seen[0]["BlackElo"] == "2400"
    report = json.loads((sortie / "accord.json").read_text(encoding="utf-8"))
    assert report["parties_elo_defaut"] == [
        {"partie": "reference-0001", "en_tetes": ["BlackElo"]}
    ]
    assert "reference-0001 : BlackElo" in (sortie / "accord.md").read_text(
        encoding="utf-8"
    )


def test_banc_sans_commentaire_auteur(tmp_path: Path) -> None:
    movetext = OPENING.replace("11. Nbd2", "11. Nbd2 $3 {SECRET de l'auteur}")
    reference = _reference(tmp_path, movetext, '[White "A"]\n[Black "B"]')
    sortie = tmp_path / "sortie"
    run_bench(reference, sortie, 2500, get_folder_path("config"), _analyser())
    gaps = (sortie / "ecarts.md").read_text(encoding="utf-8")
    assert "11.Nbd2" in gaps
    assert "SECRET" not in gaps
    assert "{" not in gaps
    assert "SECRET" not in (sortie / "parties" / "reference-0001.jsonl").read_text(
        encoding="utf-8"
    )
