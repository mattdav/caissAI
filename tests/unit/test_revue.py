"""Tests de la revue en aveugle des commentaires (CAI-013), sur des parties synthétiques."""

import io
import json
import re
from pathlib import Path

import chess.pgn
import pytest
from chess.pgn import Game

from caissAI.banc.revue import (
    CRITERES,
    build_review,
    common_moments,
    main,
    read_sheet,
    score_review,
)

# Ruy Lopez : la théorie s'arrête au demi-coup 20.
MOVES = (
    "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 "
    "8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 11. Nbd2 Bb7 12. Bc2 Re8 13. a4 Bf8 "
    "14. Nf1 g6 15. Ng3 Bg7 16. Be3 *"
)
THEORY = 20
HEADERS = (
    '[Event "T"]\n[White "Blanc"]\n[Black "Noir"]\n[Date "2026.01.01"]\n[Round "1"]\n'
)
ANNOTATEUR = "Zorglub"


def _game(movetext: str, extra: str = "") -> Game:
    game = chess.pgn.read_game(io.StringIO(f"{HEADERS}{extra}\n{movetext}"))
    assert game is not None
    return game


def _reference() -> str:
    """Annotateur : 3 coups en théorie, puis 21 (NAG), 23, 25 (moteur), 27 (seul), variante."""
    movetext = MOVES.replace("3. Bb5", "3. Bb5 {Théorie.}")
    movetext = movetext.replace(
        "11. Nbd2", "11. Nbd2 $1 {Le cavalier se replie, plan: Cf1-g3!?}"
    )
    movetext = movetext.replace("12. Bc2", "12. Bc2 {Le fou tient la diagonale.}")
    movetext = movetext.replace("13. a4", "13. a4 {Selon Stockfish, bon.}")
    movetext = movetext.replace("14. Nf1", "14. Nf1 (14. Nb3 {Variante commentée.}) *")
    return movetext.replace("*  *", "*").replace("Be3 *", "Be3 {Dernier.} *")


def _caissai(prefix_reference: bool = False) -> str:
    movetext = MOVES.replace("3. Bb5", "3. Bb5 {Théorie caissAI.}")
    movetext = movetext.replace("11. Nbd2", "11. Nbd2 $6 {Idée : libérer c3.}")
    prior = "Le fou tient la diagonale. — " if prefix_reference else ""
    movetext = movetext.replace("12. Bc2", f"12. Bc2 {{{prior}Il vise h7.}}")
    movetext = movetext.replace("13. a4", "13. a4 {Commentaire du joueur.}")
    return movetext.replace("14. Nf1", "14. Nf1 (14. Nb3 {Autre.})")


def _write(path: Path, *games: str) -> Path:
    path.write_text("\n\n".join(games) + "\n", encoding="utf-8")
    return path


def _files(tmp_path: Path, prefix: bool = False) -> tuple[Path, Path]:
    ref = _write(
        tmp_path / "ref.pgn", f'{HEADERS}[Annotator "{ANNOTATEUR}"]\n\n{_reference()}'
    )
    mine = _write(
        tmp_path / "caissai.pgn",
        f'{HEADERS}[Annotator "CaïssAI"]\n\n{_caissai(prefix)}',
    )
    return ref, mine


def test_revue_moments_communs_hors_theorie() -> None:
    ref = _game(_reference(), f'[Annotator "{ANNOTATEUR}"]')
    mine = _game(_caissai())
    moments = common_moments("p-1", ref, mine, THEORY)
    # 3.Bb5 en théorie, 13.a4 cite un moteur, 14...Nb3 est une variante, 16.Be3 sans commentaire.
    assert [m["demi_coup"] for m in moments] == [21, 23]
    assert moments[0]["nag"] and not moments[1]["nag"]
    assert moments[0]["coup"] == "11.Nbd2"
    assert moments[0]["caissai"] == "Idée : libérer c3."
    assert moments[0]["annotateur"] == "Le cavalier se replie, plan: Cf1-g3"


def test_revue_anonyme(tmp_path: Path) -> None:
    ref, mine = _files(tmp_path)
    build_review(ref, mine, tmp_path / "out", 12, 7)
    sheet = (tmp_path / "out" / "feuille.md").read_text(encoding="utf-8")
    assert "Le fou tient la diagonale." in sheet and "Il vise h7." in sheet
    assert not re.search(r"caiss|zorglub|stockfish|toby|moteur|\$\d|!|\?", sheet, re.I)


def test_revue_ordre_tire_et_cle(tmp_path: Path) -> None:
    ref, mine = _files(tmp_path, prefix=True)
    orders = []
    for name in ("un", "deux"):
        assert build_review(ref, mine, tmp_path / name, 12, 3) == 2
        orders.append((tmp_path / name / "cle.json").read_text(encoding="utf-8"))
    assert orders[0] == orders[1]
    key = json.loads(orders[0])
    assert key["graine"] == 3
    sheet = (tmp_path / "un" / "feuille.md").read_text(encoding="utf-8")
    text = {"annotateur": "Le fou tient", "caissai": "Il vise h7"}
    for entry in key["moments"]:
        assert {entry["A"], entry["B"]} == {"annotateur", "caissai"}
        if entry["demi_coup"] != 23:
            continue
        block = sheet.split(f"## Moment {entry['moment']}")[1].split("## Moment")[0]
        a_text = block.split("### Commentaire A")[1].split("### Commentaire B")[0]
        assert text[entry["A"]] in a_text
        assert text[entry["B"]] not in a_text
    assert build_review(ref, mine, tmp_path / "limite", 1, 3) == 1


def _filled(sheet: str, notes: dict[str, list[int]]) -> str:
    """Remplit la feuille : `notes` donne, par `<moment><côté>`, les notes dans l'ordre."""
    out, moment, side, index = [], "", "", 0
    for line in sheet.splitlines():
        if line.startswith("## Moment "):
            moment = line.split()[-1]
        elif line.startswith("### Commentaire "):
            side, index = line.split()[-1], 0
        elif line.startswith("- ") and any(
            line.startswith(f"- {c} :") for c in CRITERES
        ):
            line += str(notes[moment + side][index])
            index += 1
        out.append(line)
    return "\n".join(out)


def test_revue_scores(tmp_path: Path) -> None:
    ref, mine = _files(tmp_path)
    folder = tmp_path / "out"
    build_review(ref, mine, folder, 12, 5)
    key = json.loads((folder / "cle.json").read_text(encoding="utf-8"))
    notes: dict[str, list[int]] = {}
    for entry in key["moments"]:
        for side in "AB":
            human = entry[side] == "annotateur"
            notes[f"{entry['moment']}{side}"] = (
                [2, 2, 2, 2, 2] if human else [1, 1, 1, 0, 2]
            )
    sheet = (folder / "feuille.md").read_text(encoding="utf-8")
    (folder / "feuille.md").write_text(_filled(sheet, notes), encoding="utf-8")
    scores = score_review(folder)
    assert scores["moments"] == 2
    assert scores["moyennes"]["annotateur"]["Total"] == 10
    assert scores["moyennes"]["caissai"]["Total"] == 5
    assert scores["moyennes"]["caissai"]["Leçon"] == 0
    assert scores["caissai_au_moins_aussi_bon"] == 0
    assert "| Total | 10.00 | 5.00 |" in (folder / "scores.md").read_text(
        encoding="utf-8"
    )


def test_revue_note_invalide_et_feuille_vide(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalide"):
        read_sheet("## Moment 1\n### Commentaire A\n- Idée : 3\n")
    ref, mine = _files(tmp_path)
    folder = tmp_path / "out"
    main(
        [
            "--reference",
            str(ref),
            "--caissai",
            str(mine),
            "--sortie",
            str(folder),
            "--graine",
            "1",
        ]
    )
    main(["--scores", str(folder)])
    assert "Moments comptés : 0" in (folder / "scores.md").read_text(encoding="utf-8")
