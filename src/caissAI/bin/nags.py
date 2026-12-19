"""Critères des NAGs positifs `!?` et `!!` (SPEC-003, « NAGs positifs »).

Les fonctions de décision sont pures (évaluations et distributions en entrée).
Les fonctions qui interrogent Stockfish (`reply_es`, `brilliance_facts`) ne sont
appelées que pour les coups candidats.
"""

from dataclasses import asdict, dataclass

import chess
import chess.engine
from beartype import beartype
from chess import Board, Move

from .engine_cache import EngineCache, analyse, engine_identity, memoized
from .utils import get_es

# ---------------------------------------------------------------------------
# Seuils de SPEC-003, à calibrer sur `mes parties.pgn` après CAI-003
# ---------------------------------------------------------------------------

# `!?` : le coup n'est pas une erreur (perte d'ES maximale vs le meilleur coup).
SPECULATIVE_LOSS_MAX: float = 0.05
# `!?` : `P_err(après le coup) − P_err(après le meilleur coup)` minimal.
SPECULATIVE_P_ERR_DELTA_MIN: float = 0.10
# `!?` : seuil absolu sur `P_err(après le coup)`.
SPECULATIVE_P_ERR_MIN: float = 0.10
# `!?` : la réponse la plus probable, si elle perd, vaut ce multiple de la 2e.
SPECULATIVE_RATIO_MIN: float = 2.0
# Une réponse est perdante si elle perd au moins cet ES vs la meilleure réponse…
REPLY_LOSS_MIN: float = 0.10
# … et loufoque (écartée de `P_err`) si elle perd cet ES ou plus.
REPLY_LOSS_SILLY: float = 0.30
# `!!` : écart d'ES maximal avec le meilleur coup.
BRILLIANT_BEST_TOLERANCE: float = 0.02
# `!!` : écart d'ES minimal avec le 2e meilleur coup (coup quasi unique).
BRILLIANT_UNIQUE_GAP_MIN: float = 0.15
# `!!` : ES minimal après le coup…
BRILLIANT_RESULT_MIN: float = 0.5
# … ou gain minimal sur le 2e meilleur coup (position sauvée).
BRILLIANT_RESCUE_GAIN_MIN: float = 0.20
# `!!` : probabilité Toby maximale du coup joué (un coup que Toby juge probable
# est à la portée d'un joueur de ce niveau). Mesure : SPEC-004 (CAI-010).
BRILLIANT_HUMAN_PROBA_MAX: float = 0.10
# Profondeur des analyses Stockfish des coups candidats.
CANDIDATE_DEPTH: int = 16

_MATE_SCORE: int = 100000
_EPSILON: float = 1e-9
_PIECE_VALUES: dict[int, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}


@dataclass(frozen=True)
class Replies:
    """Réponses adverses après un coup."""

    #: Distribution Toby ``{coup UCI: probabilité}`` de l'adversaire.
    probs: dict[str, float]
    #: ES de l'adversaire après chacune de ses réponses légales ``{coup UCI: ES}``.
    es: dict[str, float]


@dataclass(frozen=True)
class Trap:
    """Réponses adverses après le coup joué et après le meilleur coup."""

    played: Replies
    best: Replies


@dataclass(frozen=True)
class Brilliance:
    """Faits Stockfish sur un coup joué proche du meilleur."""

    #: ES du meilleur coup (MultiPV 2, point de vue du joueur).
    es_best: float
    #: ES du meilleur autre coup que le coup joué.
    es_alternative: float
    #: L'échange statique sur la case d'arrivée est perdant.
    is_sacrifice: bool
    #: Ni prise ni échec, ni fuite d'une pièce en prise, alors que des prises
    #: ou échecs existent.
    is_quiet: bool
    #: Le coup n'est pas en tête de l'analyse rapide.
    found_late: bool
    #: La pièce jouée était en prise sur sa case de départ.
    is_evasion: bool = False


@beartype
def losing_replies(replies: Replies) -> dict[str, float]:
    """Réponses plausibles qui perdent de l'espérance de gain.

    Args:
        replies: Réponses adverses d'une position.

    Returns:
        dict[str, float]: `{coup UCI: perte d'ES}` des réponses qui perdent au
        moins `REPLY_LOSS_MIN` et strictement moins que `REPLY_LOSS_SILLY`.
    """
    if not replies.es:
        return {}
    best = max(replies.es.values())
    losses = {move: best - es for move, es in replies.es.items()}
    return {
        move: loss
        for move, loss in losses.items()
        if loss >= REPLY_LOSS_MIN - _EPSILON and loss < REPLY_LOSS_SILLY - _EPSILON
    }


@beartype
def p_err(replies: Replies) -> float:
    """Probabilité que l'adversaire se trompe.

    Args:
        replies: Réponses adverses d'une position.

    Returns:
        float: Somme des probabilités Toby des réponses perdantes plausibles.
    """
    losing = losing_replies(replies)
    return sum((prob for move, prob in replies.probs.items() if move in losing), 0.0)


@beartype
def passes_p_err_thresholds(replies: Replies) -> bool:
    """Conditions 3 (seuil absolu) et 4 (seuil relatif) du `!?`.

    La condition 4 ne joue que si la réponse la plus probable est perdante :
    elle exige alors au moins `SPECULATIVE_RATIO_MIN` fois la probabilité de la
    2e réponse. Si la plus probable est une bonne réponse, elle ne contraint rien.

    Args:
        replies: Réponses adverses après le coup joué.

    Returns:
        bool: True si les deux seuils sont respectés.
    """
    if p_err(replies) < SPECULATIVE_P_ERR_MIN - _EPSILON:
        return False
    ranked = sorted(replies.probs.items(), key=lambda item: item[1], reverse=True)
    if not ranked or ranked[0][0] not in losing_replies(replies):
        return True
    return len(ranked) == 1 or ranked[0][1] >= SPECULATIVE_RATIO_MIN * ranked[1][1]


@beartype
def speculative_criteria(es_after_before_delta: float, trap: Trap) -> dict[str, bool]:
    """Conditions du `!?` (SPEC-003), chacune avec son verdict.

    Args:
        es_after_before_delta: ES après le coup moins ES avant, pour le joueur.
        trap: Réponses adverses après le coup joué et après le meilleur coup.

    Returns:
        dict[str, bool]: `{condition: remplie}` ; le coup mérite `!?` si toutes le
        sont.
    """
    return {
        "pas_une_erreur": es_after_before_delta >= -SPECULATIVE_LOSS_MAX - _EPSILON,
        "seuils_p_err": passes_p_err_thresholds(trap.played),
        "piege_vient_du_coup": p_err(trap.played) - p_err(trap.best)
        >= SPECULATIVE_P_ERR_DELTA_MIN - _EPSILON,
    }


@beartype
def is_speculative(es_after_before_delta: float, trap: Trap) -> bool:
    """Critère `!?` : le coup piégeux (SPEC-003, cinq conditions).

    Args:
        es_after_before_delta: ES après le coup moins ES avant, pour le joueur.
        trap: Réponses adverses après le coup joué et après le meilleur coup.

    Returns:
        bool: True si le coup mérite `!?`.
    """
    return all(speculative_criteria(es_after_before_delta, trap).values())


@beartype
def brilliant_criteria(
    es_before_move: float,
    es_after_move: float,
    brilliance: Brilliance,
    played_move_proba: float,
) -> dict[str, bool]:
    """Conditions du `!!` (SPEC-003), chacune avec son verdict.

    Args:
        es_before_move: ES du meilleur coup avant le coup, pour le joueur.
        es_after_move: ES après le coup joué, pour le joueur.
        brilliance: Faits Stockfish du coup.
        played_move_proba: Probabilité Toby du coup joué (0 s'il est absent).

    Returns:
        dict[str, bool]: `{condition: remplie}` ; le coup mérite `!!` si toutes le
        sont.
    """
    return {
        "proche_du_meilleur": es_before_move - es_after_move
        <= BRILLIANT_BEST_TOLERANCE + _EPSILON,
        "coup_quasi_unique": brilliance.es_best - brilliance.es_alternative
        >= BRILLIANT_UNIQUE_GAP_MIN - _EPSILON,
        "resultat": es_after_move >= BRILLIANT_RESULT_MIN - _EPSILON
        or es_after_move - brilliance.es_alternative
        >= BRILLIANT_RESCUE_GAIN_MIN - _EPSILON,
        "difficile": brilliance.is_sacrifice
        or brilliance.is_quiet
        or brilliance.found_late,
        "improbable": played_move_proba <= BRILLIANT_HUMAN_PROBA_MAX + _EPSILON,
    }


@beartype
def is_brilliant(
    es_before_move: float,
    es_after_move: float,
    brilliance: Brilliance,
    played_move_proba: float,
) -> bool:
    """Critère `!!` : le coup brillant, que Toby juge improbable.

    Args:
        es_before_move: ES du meilleur coup avant le coup, pour le joueur.
        es_after_move: ES après le coup joué, pour le joueur.
        brilliance: Faits Stockfish du coup.
        played_move_proba: Probabilité Toby du coup joué (0 s'il est absent).

    Returns:
        bool: True si le coup mérite `!!`.
    """
    return all(
        brilliant_criteria(
            es_before_move, es_after_move, brilliance, played_move_proba
        ).values()
    )


@beartype
def static_exchange(board: Board, move: Move) -> int:
    """Bilan matériel de l'échange statique sur la case d'arrivée du coup.

    Args:
        board: Position avant le coup.
        move: Coup du joueur.

    Returns:
        int: Gain net du joueur en points de matériel (négatif : sacrifice).

    Examples:
        >>> static_exchange(chess.Board(), chess.Move.from_uci("g1f3"))
        0
        >>> b = chess.Board("4k3/8/2p5/3p4/8/8/3R4/4K3 w - - 0 1")
        >>> static_exchange(b, chess.Move.from_uci("d2d5"))
        -4
    """
    captured = board.piece_at(move.to_square)
    gain = _PIECE_VALUES[captured.piece_type] if captured is not None else 0
    after = board.copy(stack=False)
    after.push(move)
    return gain - _best_recapture(after, move.to_square)


@beartype
def en_prise(board: Board, square: int) -> bool:
    """Indique si la pièce du camp au trait sur `square` est en prise.

    Elle l'est si l'adversaire, à son tour de jouer, a une prise sur cette case
    dont l'échange statique lui est favorable. Un joueur en échec n'a pas de
    prise adverse à examiner : le résultat est False.

    Args:
        board: Position où le joueur à qui appartient la pièce est au trait.
        square: Case de la pièce.

    Returns:
        bool: True si l'adversaire gagne du matériel en prenant la pièce.

    Examples:
        >>> en_prise(chess.Board("4k3/8/8/8/1p6/8/B7/4K3 w - - 0 1"), chess.A2)
        False
        >>> en_prise(chess.Board("4k3/8/8/8/p7/1B6/8/4K3 w - - 0 1"), chess.B3)
        True
    """
    piece = board.piece_at(square)
    if piece is None or piece.color != board.turn or board.is_check():
        return False
    opponent_turn = board.copy(stack=False)
    opponent_turn.push(Move.null())
    return any(
        move.to_square == square and static_exchange(opponent_turn, move) > 0
        for move in opponent_turn.legal_moves
    )


@beartype
def _best_recapture(board: Board, square: int) -> int:
    """Meilleur gain du camp au trait en reprenant sur `square` (0 s'il passe)."""
    recaptures = [m for m in board.legal_moves if m.to_square == square]
    victim = board.piece_at(square)
    if not recaptures or victim is None:
        return 0
    move = min(
        recaptures,
        key=lambda m: _PIECE_VALUES[board.piece_type_at(m.from_square) or chess.PAWN],
    )
    value = _PIECE_VALUES[victim.piece_type]
    board = board.copy(stack=False)
    board.push(move)
    return max(0, value - _best_recapture(board, square))


@beartype
def _mover_es(info: chess.engine.InfoDict, turn: bool, elo: int) -> float:
    """ES du camp `turn` d'après un résultat d'analyse Stockfish."""
    return get_es(elo, info["score"].pov(turn).score(mate_score=_MATE_SCORE))


@beartype
def reply_es(
    board: Board,
    engine: chess.engine.SimpleEngine,
    elo: int,
    probs: dict[str, float],
    cache: EngineCache | None = None,
) -> dict[str, float]:
    """Évalue les réponses de Toby et la meilleure réponse de Stockfish.

    Une réponse absente de `probs` a une probabilité nulle et ne compte pas dans
    `P_err` : seule la référence « meilleure réponse » doit rester exacte. Elle
    vient d'une analyse `multipv=1` de la position ; les réponses de Toby sont
    ensuite analysées avec `searchmoves`.

    Args:
        board: Position où l'adversaire est au trait.
        engine: Moteur UCI.
        elo: ELO de l'adversaire.
        probs: Distribution Toby `{coup UCI: probabilité}` de l'adversaire.
        cache: Cache disque des analyses, ou None.

    Returns:
        dict[str, float]: `{coup UCI: ES de l'adversaire après ce coup}` pour la
        meilleure réponse et les réponses légales de `probs`.
    """
    asked = sorted(uci for uci in probs if Move.from_uci(uci) in board.legal_moves)
    key = {
        "fen": board.fen(),
        "elo": elo,
        "profondeur": CANDIDATE_DEPTH,
        "coups": asked,
        "moteur": engine_identity(engine) if cache is not None else "",
    }
    return memoized(
        cache, "reply_es", key, lambda: _reply_es(board, engine, elo, asked)
    )


@beartype
def _reply_es(
    board: Board, engine: chess.engine.SimpleEngine, elo: int, asked: list[str]
) -> dict[str, float]:
    """Analyse la meilleure réponse, puis les réponses `asked` (UCI)."""
    if board.legal_moves.count() == 0:
        return {}
    limit = chess.engine.Limit(depth=CANDIDATE_DEPTH)
    infos = analyse(engine, board, limit, multipv=1)
    if asked:
        infos = [
            *infos,
            *analyse(
                engine,
                board,
                limit,
                multipv=len(asked),
                root_moves=[Move.from_uci(uci) for uci in asked],
            ),
        ]
    return {
        info["pv"][0].uci(): _mover_es(info, board.turn, elo)
        for info in infos
        if "pv" in info
    }


@beartype
def brilliance_facts(
    board_before: Board,
    move: Move,
    quick_best_move: Move,
    engine: chess.engine.SimpleEngine,
    elo: int,
    cache: EngineCache | None = None,
) -> Brilliance | None:
    """Mesure l'unicité et la difficulté d'un coup (MultiPV 2 avant le coup).

    Args:
        board_before: Position avant le coup.
        move: Coup joué.
        quick_best_move: Meilleur coup de l'analyse rapide de la position.
        engine: Moteur UCI.
        elo: ELO du joueur.
        cache: Cache disque des analyses, ou None.

    Returns:
        Brilliance | None: Les faits, ou None si le joueur n'a aucune
        alternative (coup unique légal).
    """
    key = {
        "fen": board_before.fen(),
        "coup": move.uci(),
        "analyse_rapide": quick_best_move.uci(),
        "elo": elo,
        "profondeur": CANDIDATE_DEPTH,
        "multipv": 2,
        "moteur": engine_identity(engine) if cache is not None else "",
    }
    facts: Brilliance | None = memoized(
        cache,
        "brilliance_facts",
        key,
        lambda: _brilliance_facts(board_before, move, quick_best_move, engine, elo),
        (
            lambda facts: None if facts is None else asdict(facts),
            lambda stored: None if stored is None else Brilliance(**stored),
        ),
    )
    return facts


@beartype
def _brilliance_facts(
    board_before: Board,
    move: Move,
    quick_best_move: Move,
    engine: chess.engine.SimpleEngine,
    elo: int,
) -> Brilliance | None:
    """Analyse MultiPV 2 de la position avant le coup (voir `brilliance_facts`)."""
    infos = analyse(
        engine, board_before, chess.engine.Limit(depth=CANDIDATE_DEPTH), multipv=2
    )
    lines = [
        (info["pv"][0], _mover_es(info, board_before.turn, elo))
        for info in infos
        if "pv" in info
    ]
    alternatives = [es for line_move, es in lines if line_move != move]
    if not lines or not alternatives:
        return None
    legal = list(board_before.legal_moves)
    forcing_exists = any(
        board_before.is_capture(m) or board_before.gives_check(m) for m in legal
    )
    is_evasion = en_prise(board_before, move.from_square)
    return Brilliance(
        es_best=lines[0][1],
        es_alternative=max(alternatives),
        is_sacrifice=static_exchange(board_before, move) < 0,
        is_quiet=forcing_exists
        and not board_before.is_capture(move)
        and not board_before.gives_check(move)
        and not is_evasion,
        found_late=move != quick_best_move,
        is_evasion=is_evasion,
    )
