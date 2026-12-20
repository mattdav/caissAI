"""Comparaison des NAGs de coup de caissAI à ceux d'un annotateur (CAI-012).

Fonctions pures : parties et faits en entrée, enregistrements JSON en sortie.
Seule la ligne principale compte, et seuls les coups joués après la sortie de
théorie ; aucun commentaire de l'annotateur n'est lu ni gardé.
"""

from pathlib import Path
from typing import Any

import chess.pgn
from beartype import beartype
from chess.pgn import Game, GameNode

from caissAI.bin.game_analyzer import classify_opening
from caissAI.bin.nags import (
    Brilliance,
    Trap,
    brilliant_criteria,
    speculative_criteria,
)
from caissAI.bin.utils import copy_game

#: NAGs de coup (`$1` à `$6`) comparés, du plus positif au plus négatif.
SYMBOLES: dict[int, str] = {
    chess.pgn.NAG_BRILLIANT_MOVE: "!!",
    chess.pgn.NAG_GOOD_MOVE: "!",
    chess.pgn.NAG_SPECULATIVE_MOVE: "!?",
    chess.pgn.NAG_DUBIOUS_MOVE: "?!",
    chess.pgn.NAG_MISTAKE: "?",
    chess.pgn.NAG_BLUNDER: "??",
}
#: NAGs positifs, listés dans `ecarts.md`.
POSITIFS: tuple[int, ...] = (
    chess.pgn.NAG_BRILLIANT_MOVE,
    chess.pgn.NAG_GOOD_MOVE,
    chess.pgn.NAG_SPECULATIVE_MOVE,
)
_ELO_HEADERS = ("WhiteElo", "BlackElo")


@beartype
def move_nag(nags: set[int] | list[int]) -> int | None:
    """NAG de coup (`$1` à `$6`) d'un ensemble de NAGs, ignorant les autres.

    Args:
        nags: NAGs portés par un coup.

    Returns:
        Le plus petit NAG de coup, ou None s'il n'y en a pas.

    Examples:
        >>> move_nag({14, 3})
        3
        >>> move_nag([8, 10]) is None
        True
    """
    found = sorted(nag for nag in nags if nag in SYMBOLES)
    return found[0] if found else None


@beartype
def author_nags(game: Game) -> dict[int, int]:
    """NAGs de coup posés par l'annotateur sur la ligne principale.

    Args:
        game: Partie de référence, variantes comprises (elles sont ignorées).

    Returns:
        `{demi-coup: NAG}` ; le demi-coup 1 est le premier coup des blancs.
    """
    found: dict[int, int] = {}
    node: GameNode = game
    while node.variations:
        node = node.variations[0]
        nag = move_nag(node.nags)
        if nag is not None:
            found[node.ply()] = nag
    return found


@beartype
def theory_ply(game: Game, config_path: Path) -> int:
    """Dernier demi-coup de théorie, selon la détection d'ouverture de caissAI.

    La partie n'est pas modifiée. Les coups d'un demi-coup supérieur sont ceux
    que `process_game` analyse.

    Args:
        game: Partie de référence.
        config_path: Dossier `config/` de caissAI (base ECO).

    Returns:
        Demi-coup de la dernière position de théorie (0 : aucune).
    """
    return classify_opening(copy_game(game), config_path / "lichess_eco.parquet").ply()


@beartype
def apply_default_elo(game: Game, elo_default: int) -> list[str]:
    """Pose `elo_default` sur les en-têtes Elo absents ou illisibles.

    Args:
        game: Partie à préparer (modifiée).
        elo_default: Elo de repli pour Toby.

    Returns:
        Les en-têtes remplacés (`WhiteElo`, `BlackElo`), vide si les deux étaient lus.

    Examples:
        >>> g = Game()
        >>> g.headers["WhiteElo"] = "2700"
        >>> apply_default_elo(g, 2500), g.headers["BlackElo"]
        (['BlackElo'], '2500')
    """
    replaced = []
    for header in _ELO_HEADERS:
        value = game.headers.get(header, "")
        if not value.isdigit() or int(value) <= 0:
            game.headers[header] = str(elo_default)
            replaced.append(header)
    return replaced


@beartype
def _notation(node: GameNode) -> str:
    """Coup en notation numérotée, ex. `59.h4` ou `59...Kg7`."""
    assert node.parent is not None and node.move is not None
    san = node.parent.board().san(node.move)
    number = (node.ply() + 1) // 2
    return f"{number}.{san}" if node.ply() % 2 == 1 else f"{number}...{san}"


@beartype
def _criteria(
    fact: dict[str, Any], es_before: float
) -> tuple[dict[str, bool] | None, dict[str, bool] | None]:
    """Critères de `is_brilliant` et de `is_speculative`, None si non évalués."""
    nag_dict = fact["nag_dict"]
    brilliance, trap = fact["brilliance"], fact["trap"]
    brilliant = (
        brilliant_criteria(
            es_before, nag_dict["es_after_move"], brilliance, fact["played_move_proba"]
        )
        if isinstance(brilliance, Brilliance)
        else None
    )
    speculative = (
        speculative_criteria(nag_dict["es_after_before_delta"], trap)
        if isinstance(trap, Trap)
        else None
    )
    return brilliant, speculative


@beartype
def compare_moves(
    game_id: str, author: dict[int, int], facts: list[dict[str, Any]], theory: int
) -> list[dict[str, Any]]:
    """Un enregistrement par coup comparé : NAG de l'auteur et de caissAI.

    Les coups jusqu'à la sortie de théorie ne sont pas comparés, quel que soit
    leur NAG chez l'auteur.

    Args:
        game_id: Identifiant de la partie.
        author: NAGs de l'annotateur (voir `author_nags`).
        facts: Enregistrements de `process_game(facts_out=...)`.
        theory: Dernier demi-coup de théorie (voir `theory_ply`).

    Returns:
        Les enregistrements JSON, dans l'ordre de la partie.
    """
    records = []
    for fact in facts:
        node = fact["node"]
        if node.ply() <= theory:
            continue
        nag_dict = fact["nag_dict"]
        es_after = nag_dict["es_after_move"]
        es_before = es_after - nag_dict["es_after_before_delta"]
        brilliant, speculative = _criteria(fact, es_before)
        records.append(
            {
                "partie": game_id,
                "demi_coup": node.ply(),
                "coup": _notation(node),
                "fen": node.parent.board().fen() if node.parent else "",
                "auteur": author.get(node.ply()),
                "caissai": move_nag(nag_dict["nag"]),
                "es_avant": es_before,
                "es_apres": es_after,
                "gain_es_sur_deux_coups": nag_dict["es_after_two_moves_before_delta"],
                "proba_toby": fact["played_move_proba"],
                "meilleur_coup": fact["best_move_variation"][0].uci(),
                "criteres_brillant": brilliant,
                "criteres_piegeux": speculative,
            }
        )
    return records


@beartype
def tally(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Comptes par NAG : annotés par l'auteur, trouvés, manqués, inventés.

    Args:
        records: Enregistrements de `compare_moves`.

    Returns:
        `{symbole: {annotes, trouves, manques, inventes}}` pour les six NAGs.
        Un coup manqué est un NAG de l'auteur absent ou différent chez caissAI ;
        un coup inventé porte un NAG chez caissAI et aucun chez l'auteur.
    """
    counts = {
        symbol: {"annotes": 0, "trouves": 0, "manques": 0, "inventes": 0}
        for symbol in SYMBOLES.values()
    }
    for record in records:
        author, caissai = record["auteur"], record["caissai"]
        if author is not None:
            row = counts[SYMBOLES[author]]
            row["annotes"] += 1
            row["trouves" if caissai == author else "manques"] += 1
        elif caissai is not None:
            counts[SYMBOLES[caissai]]["inventes"] += 1
    return counts
