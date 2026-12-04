"""Questions du joueur, écrites en commentaire de son PGN après la balise `Q:`.

Une question porte sur un coup de la ligne principale ; les variantes attachées à
ce coup sont les lignes que le joueur veut voir discutées (SPEC-003 § Questions du
joueur).
"""

import logging
from dataclasses import dataclass, field

from beartype import beartype
from chess import Move
from chess.pgn import Game, GameNode

_log = logging.getLogger(__name__)

# Balise qui ouvre une question dans le commentaire d'un coup.
QUESTION_TAG: str = "Q:"
# Nombre maximal de lignes du joueur analysées par question.
PLAYER_LINES_MAX: int = 3


@dataclass
class PlayerLine:
    """Ligne principale d'une variante du joueur."""

    #: Demi-coup du premier coup de la ligne.
    ply: int
    #: Coups de la ligne.
    moves: list[Move]


@dataclass
class Question:
    """Question du joueur sur un coup de la ligne principale."""

    #: Demi-coup questionné (1 = premier coup blanc).
    ply: int
    #: Texte de la question, balise exclue.
    texte: str
    #: Lignes du joueur à discuter, dans l'ordre du PGN.
    lignes: list[PlayerLine] = field(default_factory=list)


def _question_text(comment: str) -> str | None:
    """Texte de la question si `comment` commence par `Q:` (espaces en tête ignorés)."""
    stripped = comment.lstrip()
    if not stripped.startswith(QUESTION_TAG):
        return None
    return stripped[len(QUESTION_TAG) :].strip()


def _label(node: GameNode) -> str:
    """Coup numéroté d'un nœud : `7.h3` ou `7...Bg4`."""
    assert node.parent is not None and node.move is not None
    number = (node.ply() + 1) // 2
    mark = "." if node.ply() % 2 else "..."
    return f"{number}{mark}{node.parent.board().san(node.move)}"


def _main_line(node: GameNode) -> PlayerLine:
    """Ligne principale de la variante qui commence à `node`."""
    moves = [node.move] if node.move is not None else []
    moves.extend(n.move for n in node.mainline() if n.move is not None)
    return PlayerLine(ply=node.ply(), moves=moves)


def _player_lines(node: GameNode) -> list[PlayerLine]:
    """Variantes attachées au coup `node` : alternatives au coup, puis à la réponse."""
    assert node.parent is not None
    starts = [*node.parent.variations[1:], *node.variations[1:]]
    lines = [_main_line(start) for start in starts]
    if len(lines) > PLAYER_LINES_MAX:
        _log.warning(
            "Question sur %s : %d lignes, seules les %d premières sont analysées",
            _label(node),
            len(lines),
            PLAYER_LINES_MAX,
        )
    return lines[:PLAYER_LINES_MAX]


@beartype
def read_questions(game: Game) -> list[Question]:
    """Relève les questions de la partie du joueur.

    À appeler avant `clean_game`, qui efface les commentaires et les variantes.
    Une balise `Q:` hors de la ligne principale est ignorée avec un avertissement.

    Args:
        game: La partie telle que lue dans le PGN source.

    Returns:
        Une question par coup de la ligne principale dont le commentaire commence
        par `Q:`, dans l'ordre de la partie.

    Examples:
        >>> import io
        >>> from chess.pgn import read_game
        >>> pgn = "1. e4 {Q: pourquoi ?} (1. d4 {Q: ignorée}) e5 *"
        >>> g = read_game(io.StringIO(pgn))
        >>> [(q.ply, q.texte) for q in read_questions(g)]
        [(1, 'pourquoi ?')]
        >>> [line.moves[0].uci() for line in read_questions(g)[0].lignes]
        ['d2d4']
    """
    mainline = {id(node) for node in game.mainline()}
    stack: list[GameNode] = list(game.variations)
    found: list[Question] = []
    while stack:
        node = stack.pop()
        stack.extend(node.variations)
        texte = _question_text(node.comment)
        if texte is None:
            continue
        if id(node) in mainline:
            found.append(Question(node.ply(), texte, _player_lines(node)))
        else:
            _log.warning(
                "Balise Q: ignorée hors de la ligne principale : %s", _label(node)
            )
    return sorted(found, key=lambda question: question.ply)
