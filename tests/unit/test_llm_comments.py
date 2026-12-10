"""Tests des commentaires qualitatifs : un appel par partie, vérifié, en cache."""

import io
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import chess.engine
import chess.pgn
import pytest
from openai import OpenAI

from caissAI.bin import annotator, game_analyzer, llm_comments
from tests.conftest import make_fake_toby
from tests.unit.test_moments import (
    _PGN_316,
    _fake_engine,
    _fake_evaluate,
    _fake_move_probs,
)

_MARKER = "Dossiers de faits des moments à commenter :\n"
_GOLDEN = Path(__file__).parent / "golden_316_main.pgn"
_Edit = Callable[[int, dict[str, Any]], dict[str, Any]]


def _dossiers(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Dossiers (notation française) lus dans l'entrée de la requête."""
    loaded: list[dict[str, Any]] = json.loads(body["input"].split(_MARKER)[1])
    return loaded


def _answer(body: dict[str, Any], edit: _Edit | None = None) -> str:
    """Réponse valide : une ligne et une évaluation du dossier, par moment."""
    moments = []
    for i, dossier in enumerate(_dossiers(body)):
        best = dossier["stockfish"]["lignes"][0]
        cp = best["eval"]["cp"] / 100
        item = {
            "ply": dossier["demi_coup"],
            "commentaire": (
                f"Que change ce coup ? Le moteur joue {dossier['coup']}{best['pv'][0]} "
                f"({cp:+.2f})".replace(".", ",")
            ),
            "idee_cle": "garder la structure",
            "theme": "structure",
        }
        moments.append(edit(i, item) if edit else item)
    return json.dumps({"moments": moments, "resume": "Trois phrases."})


class _Llm:
    """Client OpenAI simulé : compte les appels, répond avec `_answer`."""

    def __init__(self, edit: _Edit | None = None, raw: str | None = None) -> None:
        self.client = OpenAI(api_key="test")
        self.bodies: list[dict[str, Any]] = []
        self.edit = edit
        self.raw = raw

    def create(self, **body: Any) -> Any:
        self.bodies.append(body)
        if "text" not in body:  # résumé historique (`summarise_game`)
            return SimpleNamespace(output_text="Résumé.")
        return SimpleNamespace(output_text=self.raw or _answer(body, self.edit))


def _annotate(
    tmp_path: Path,
    llm: _Llm,
    name: str = "out.pgn",
    pgn: str = _PGN_316,
    **kwargs: Any,
) -> str:
    source = tmp_path / "source.pgn"
    source.write_text(pgn, encoding="utf-8")
    output = tmp_path / name
    with (
        patch.object(game_analyzer, "get_move_probs", _fake_move_probs),
        patch.object(game_analyzer, "evaluate_game", _fake_evaluate),
        patch.object(
            chess.engine.SimpleEngine, "popen_uci", return_value=_fake_engine()
        ),
        patch.object(llm.client.responses, "create", side_effect=llm.create),
    ):
        annotator.comment_games_from_file(
            pgn_path=source,
            output_path=output,
            config_path=Path(game_analyzer.__file__).parent.parent / "config",
            engine_path=Path("stockfish"),
            toby=make_fake_toby()[0],
            n_workers=1,
            openai_client=llm.client,
            openai_model="gpt-4.1",
            **{"comment": True, "deep_comments": 4, **kwargs},
        )
    return output.read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Cache et données dans le dossier temporaire du test."""
    path = tmp_path / "data"
    monkeypatch.setenv("CAISSAI_DATA_DIR", str(path))
    return path


def _comments(pgn: str) -> dict[int, str]:
    """Commentaire de chaque coup de la ligne principale, par demi-coup."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None
    return {node.ply(): node.comment for node in game.mainline()}


def test_un_seul_appel_par_partie(tmp_path: Path) -> None:
    llm = _Llm()
    pgn = _annotate(tmp_path, llm)
    assert len(llm.bodies) == 1
    assert len(_dossiers(llm.bodies[0])) == 4
    assert llm.bodies[0]["text"]["format"]["strict"] is True
    assert pgn.count("Que change ce coup ?") == 4
    assert "Trois phrases." in pgn


def _moment_a_variante(pgn: str, dossiers: list[dict[str, Any]]) -> Any:
    """Premier moment dont le meilleur coup diffère du coup joué, avec son nœud."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None
    nodes = {node.ply(): node for node in game.mainline()}
    for dossier in dossiers:
        if dossier["stockfish"]["lignes"][0]["coup"] != dossier["coup_joue"]:
            return dossier, nodes[dossier["demi_coup"]]
    raise AssertionError("aucun moment avec un meilleur coup différent")


def test_commentaire_sur_coup_joue(tmp_path: Path) -> None:
    llm = _Llm()
    pgn = _annotate(tmp_path, llm)
    dossier, node = _moment_a_variante(pgn, _dossiers(llm.bodies[0]))
    assert "Que change ce coup ?" in node.comment
    assert node.parent is not None
    for variation in node.parent.variations[1:]:
        assert variation.starting_comment == ""


def test_une_seule_variante(tmp_path: Path) -> None:
    llm = _Llm()
    pgn = _annotate(tmp_path, llm)
    dossier, node = _moment_a_variante(pgn, _dossiers(llm.bodies[0]))
    assert node.parent is not None
    assert len(node.parent.variations) == 2
    first = dossier["stockfish"]["lignes"][0]["pv"][0]
    board = node.parent.board()
    assert (
        board.san(node.parent.variations[1].move).translate(llm_comments._TO_FRENCH)
        == first
    )


def test_consigne_neutre(tmp_path: Path) -> None:
    config = Path(game_analyzer.__file__).parent.parent / "config"
    game = chess.pgn.Game()
    body = llm_comments.build_request(game, [], "gpt-4.1", config)
    reference = (config / llm_comments.REFERENCE_FILE).read_text(encoding="utf-8")
    for text in (body["instructions"], reference):
        assert not re.search(r"\b(tu|ton|ta|tes)\b", text, re.IGNORECASE)
    assert "placement" not in body["instructions"]


def test_cache_par_modele() -> None:
    a = llm_comments.cache_key("1. e4 *", 4, None, "gpt-4.1")
    assert a == llm_comments.cache_key("1. e4 *", 4, None, "gpt-4.1")
    assert a != llm_comments.cache_key("1. e4 *", 4, None, "gpt-5")


def _rejet(tmp_path: Path, ajout: str) -> tuple[str, int]:
    """Annote avec `ajout` dans le premier commentaire ; rend le PGN et son ply."""
    seen: list[int] = []

    def edit(i: int, item: dict[str, Any]) -> dict[str, Any]:
        if i == 0:
            seen.append(item["ply"])
            item["commentaire"] += ajout
        return item

    return _annotate(tmp_path, _Llm(edit), "rejet.pgn"), seen[0]


def _chiffre(tmp_path: Path, ply: int) -> str:
    """Commentaire chiffré de `ply`, sans commentaires qualitatifs."""
    return _comments(_annotate(tmp_path, _Llm(), "base.pgn", deep_comments=0))[ply]


def test_ligne_inventee_rejetee(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pgn, ply = _rejet(tmp_path, " Après 12.Dh5 Cf6 13.Dxf7 tout s'effondre.")
    assert "Dh5" not in pgn
    assert pgn.count("Que change ce coup ?") == 3
    assert _comments(pgn)[ply] == _chiffre(tmp_path, ply)
    assert "rejeté" in caplog.text


def test_evaluation_inventee_rejetee(tmp_path: Path) -> None:
    pgn, ply = _rejet(tmp_path, " Le moteur donne +7,77.")
    assert "+7,77" not in pgn
    assert pgn.count("Que change ce coup ?") == 3
    assert _comments(pgn)[ply] == _chiffre(tmp_path, ply)


def test_cache_sans_appel(tmp_path: Path, data_dir: Path) -> None:
    llm = _Llm()
    premiere = _annotate(tmp_path, llm, "un.pgn")
    assert len(llm.bodies) == 1
    assert len(list((data_dir / "cache").glob("*.json"))) == 1
    seconde = _annotate(tmp_path, llm, "deux.pgn")
    assert len(llm.bodies) == 1
    assert seconde == premiere


def test_deep_comments_zero_identique(tmp_path: Path) -> None:
    llm = _Llm()
    pgn = _annotate(tmp_path, llm, deep_comments=0)
    assert pgn.rstrip() == _GOLDEN.read_text(encoding="utf-8").rstrip()
    assert len(llm.bodies) == 1  # le résumé historique : un appel, sans dossiers
    assert "Dossiers de faits" not in llm.bodies[0].get("input", "")


def test_no_comment_sans_appel(tmp_path: Path) -> None:
    llm = _Llm()
    _annotate(tmp_path, llm, comment=False)
    assert llm.bodies == []


def test_batch_requete(tmp_path: Path) -> None:
    llm = _Llm()
    sent: dict[str, Any] = {}

    def files_create(file: tuple[str, bytes], purpose: str) -> Any:
        sent["lines"] = [json.loads(x) for x in file[1].decode().splitlines()]
        sent["purpose"] = purpose
        return SimpleNamespace(id="file-in")

    def results(_: str) -> Any:
        lines = [
            {
                "custom_id": line["custom_id"],
                "response": {
                    "status_code": 200,
                    "body": {
                        "output": [
                            {
                                "type": "message",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": _answer(line["body"]),
                                    }
                                ],
                            }
                        ]
                    },
                },
            }
            for line in sent["lines"]
        ]
        return SimpleNamespace(text="\n".join(json.dumps(x) for x in lines))

    batch = SimpleNamespace(id="batch-1", status="completed", output_file_id="file-out")
    with (
        patch.object(llm.client.files, "create", side_effect=files_create),
        patch.object(llm.client.files, "content", side_effect=results),
        patch.object(llm.client.batches, "create", return_value=batch) as create,
    ):
        pgn = _annotate(tmp_path, llm, pgn=_PGN_316 + "\n" + _PGN_316, batch=True)
    assert llm.bodies == []  # aucun appel immédiat
    assert sent["purpose"] == "batch"
    assert len(sent["lines"]) == 2
    assert len({line["custom_id"] for line in sent["lines"]}) == 2
    for line in sent["lines"]:
        assert line["method"] == "POST"
        assert line["url"] == "/v1/responses"
        assert line["body"]["model"] == "gpt-4.1"
        assert "instructions" in line["body"]
    create.assert_called_once_with(
        input_file_id="file-in", endpoint="/v1/responses", completion_window="24h"
    )
    assert pgn.count("Trois phrases.") == 2


def test_resolve_deep_comments(monkeypatch: pytest.MonkeyPatch) -> None:
    assert llm_comments.resolve_deep_comments() == 4
    monkeypatch.setenv("CAISSAI_DEEP_COMMENTS", "2")
    assert llm_comments.resolve_deep_comments() == 2
    assert llm_comments.resolve_deep_comments(0) == 0
    monkeypatch.setenv("CAISSAI_DEEP_COMMENTS", "x")
    with pytest.raises(ValueError):
        llm_comments.resolve_deep_comments()


def test_reponse_inexploitable_sans_cache(tmp_path: Path, data_dir: Path) -> None:
    pgn = _annotate(tmp_path, _Llm(raw="pas du JSON"))
    assert pgn == _annotate(tmp_path, _Llm(), "libre.pgn", comment=False)
    assert not list((data_dir / "cache").glob("*.json"))


def _cite_suite(dossier: dict[str, Any]) -> str:
    """Les trois premiers demi-coups réellement joués, numérotés, en français."""
    first, second, third = dossier["suite_de_la_partie"][:3]
    number = (dossier["demi_coup"] + 1) // 2
    if dossier["demi_coup"] % 2:
        return f"{number}.{first} {second} {number + 1}.{third}"
    return f"{number}…{first} {number + 1}.{second} {third}"


def test_suite_de_la_partie_citable(tmp_path: Path) -> None:
    cites: list[str] = []
    llm = _Llm()

    def cite(i: int, item: dict[str, Any]) -> dict[str, Any]:
        if i == 0:
            dossier = _dossiers(llm.bodies[-1])[0]
            cites.append(_cite_suite(dossier))
            item["commentaire"] += f" La partie a suivi {cites[0]}."
        return item

    llm.edit = cite
    pgn = _annotate(tmp_path, llm, "suite.pgn")
    dossier = _dossiers(llm.bodies[0])[0]
    assert len(dossier["suite_de_la_partie"]) == 8
    assert cites[0] in pgn
    assert pgn.count("Que change ce coup ?") == 4  # aucun rejet
    assert "suite_de_la_partie" in llm.bodies[0]["instructions"]


def test_idee_cle_longue_non_bloquante(tmp_path: Path, data_dir: Path) -> None:
    def longue(i: int, item: dict[str, Any]) -> dict[str, Any]:
        item["idee_cle"] = " ".join(["mot"] * 20)
        item["theme"] = "inconnu"
        return item

    pgn = _annotate(tmp_path, _Llm(longue), "longue.pgn")
    assert pgn.count("Que change ce coup ?") == 4
    (cache,) = (data_dir / "cache").glob("*.json")
    for item in json.loads(cache.read_text(encoding="utf-8"))["moments"]:
        assert "idee_cle" not in item
        assert "theme" not in item


def test_cache_sans_rejet(tmp_path: Path, data_dir: Path) -> None:
    def rejette(i: int, item: dict[str, Any]) -> dict[str, Any]:
        if i == 0:
            item["commentaire"] += " Après 12.Dh5 Cf6 13.Dxf7 tout s'effondre."
        return item

    llm = _Llm(rejette)
    _annotate(tmp_path, llm, "un.pgn")
    assert len(llm.bodies) == 1
    assert not list((data_dir / "cache").glob("*.json"))  # le trou n'est pas figé
    llm.edit = None
    pgn = _annotate(tmp_path, llm, "deux.pgn")
    assert len(llm.bodies) == 2  # le moment est redemandé, pas servi par le cache
    assert pgn.count("Que change ce coup ?") == 4
    assert len(list((data_dir / "cache").glob("*.json"))) == 1


def _citation(dossier: dict[str, Any], plies: int) -> str:
    """Premiers `plies` demi-coups réellement joués du moment, numérotés."""
    board = chess.Board(dossier["fen"])
    sans = dossier["suite_de_la_partie"][:plies]
    parts = []
    for i, san in enumerate(sans):
        offset = i + (board.turn == chess.BLACK)
        number = board.fullmove_number + offset // 2
        black = offset % 2 == 1
        if i == 0 and black:
            parts.append(f"{number}…{san}")
        elif black:
            parts.append(san)
        else:
            parts.append(f"{number}.{san}")
    return " ".join(parts)


def test_consigne_argument_d_abord() -> None:
    style = llm_comments._STYLE
    assert "L'argument d'abord" in style
    assert "Au plus deux lignes citées" in style
    assert "six demi-coups au plus" in style
    assert "Ne jamais parler du moteur" in style
    assert llm_comments.LINES_MAX == 2
    assert llm_comments.LINE_PLIES_MAX == 6


def _cite(tmp_path: Path, data_dir: Path, plies: list[int]) -> tuple[str, str]:
    """Annote avec un commentaire citant une ligne par élément de `plies`.

    Returns:
        Le PGN produit et le commentaire cité du moment du demi-coup 13.
    """
    probe = _Llm()
    _annotate(tmp_path, probe, "probe.pgn")
    dossier = next(d for d in _dossiers(probe.bodies[0]) if d["demi_coup"] == 13)
    shutil.rmtree(data_dir / "cache")  # la sonde a mis la réponse en cache
    cites = " puis ".join(f"`{_citation(dossier, n)}`" for n in plies)
    commentaire = f"Le Fc5 gêne : {cites}."

    def edit(i: int, item: dict[str, Any]) -> dict[str, Any]:
        if item["ply"] == 13:
            item["commentaire"] = commentaire
        return item

    return _annotate(tmp_path, _Llm(edit), "cite.pgn"), commentaire


def test_trop_de_lignes_avertit(
    tmp_path: Path, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pgn, commentaire = _cite(tmp_path, data_dir, [2, 2, 2])
    assert commentaire in pgn
    assert "trop de lignes citées" in caplog.text
    assert "citation trop longue" not in caplog.text


def test_ligne_longue_avertit(
    tmp_path: Path, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pgn, commentaire = _cite(tmp_path, data_dir, [8])
    assert commentaire in pgn
    assert "citation trop longue" in caplog.text
    assert "trop de lignes citées" not in caplog.text


def test_prompt_version_incrementee() -> None:
    assert llm_comments.PROMPT_VERSION != "4"
