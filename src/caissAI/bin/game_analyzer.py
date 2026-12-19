from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast

import chess.pgn
import pandas as pd
from beartype import beartype
from chess import Board, Move
from chess.engine import Cp, Mate, PovScore, SimpleEngine
from chess.pgn import Game, GameNode
from memoization import cached
from openai import OpenAI

from . import llm_comments
from .durees import GameTimer
from .engine_cache import EngineCache, analyse, engine_identity, memoized
from .moments import MOMENTS_K, build_moments
from .nags import (
    BRILLIANT_BEST_TOLERANCE,
    SPECULATIVE_LOSS_MAX,
    Brilliance,
    Replies,
    Trap,
    brilliance_facts,
    is_brilliant,
    is_speculative,
    losing_replies,
    p_err,
    passes_p_err_thresholds,
    reply_es,
)
from .questions import Question
from .toby import TobyEngine
from .utils import (
    classify_epd,
    clean_previous_variations,
    get_advantage,
    get_eco_file,
    get_es,
    get_nag_advantage,
)


@beartype
def classify_opening(game: Game, eco_path: Path) -> GameNode:
    """Takes a game and adds the ECO code an description in its header as well as
    a comment of the last theoretical game.

    Args:
        game (Game): The game to classify.
        eco_path (Path): The path to the Lichess ECO database.

    Returns:
        GameNode: Returns the game positioned at the last theoretical move.
    """
    df_eco = get_eco_file(eco_path)
    opening_node: GameNode = game.root()
    node: GameNode = game.end()
    while not node == game.root():
        assert node.parent is not None
        prev_node = node.parent
        classification = classify_epd(node.board().epd(), df_eco)
        if classification["code"] != "":
            # Add some comments classifying the opening
            game.headers["ECO"] = classification["code"]
            game.headers["Opening"] = classification["desc"]
            node.comment = "{} {}".format(
                classification["code"], classification["desc"]
            )
            # Remember this position so we don't analyze the moves
            # preceding it later
            opening_node = node
            # Break (don't classify previous positions)
            break
        node = prev_node
    return opening_node


@beartype
def extract_game_data(opening_node: GameNode) -> pd.DataFrame:
    """Extract nodes and ratings of player and opponent for each
    move of the game.

    Args:
        opening_node (GameNode): The last theoretical move
        of the game.

    Returns:
        pd.DataFrame: A dataframe with the infos.
    """
    node: GameNode | None = opening_node.parent
    assert node is not None
    w_elo = int(cast(Game, node.root()).headers["WhiteElo"])
    b_elo = int(cast(Game, node.root()).headers["BlackElo"])
    node_list = []
    move_list = []
    player_elo_list = []
    is_forced_list = []
    opponent_elo_list = []
    # Cache board per iteration to avoid replaying from root repeatedly (#8)
    board = node.board()
    while node is not None and not board.is_game_over():
        assert node.parent is not None
        parent_board = node.parent.board()
        node_list.append(node)
        assert node.move is not None
        move_list.append(node.move)
        is_forced_list.append(parent_board.legal_moves.count() == 1)
        player_elo_list.append(b_elo if board.turn else w_elo)
        opponent_elo_list.append(w_elo if board.turn else b_elo)
        node = node.next()
        board = node.board() if node is not None else board
    game_data = {
        "node": node_list,
        "played_move": move_list,
        "is_forced": is_forced_list,
        "player_elo": player_elo_list,
        "opponent_elo": opponent_elo_list,
    }
    df_game = pd.DataFrame.from_dict(game_data)
    return df_game


@beartype
def get_move_probs(df_game: pd.DataFrame, toby: TobyEngine) -> pd.DataFrame:
    """Get likeliest move of each node with its probability.

    Args:
        df_game (pd.DataFrame): The dataframe with the game infos.
        toby (TobyEngine): Toby (https://toby.tribychess.org), which gives the
            probability of each move for the two players' ratings. A move
            missing from its output has a probability of 0.

    Returns:
        pd.DataFrame: The dataframe with added infos, among them `move_probs`,
        the full distribution `{UCI move: probability}` of each position.
    """
    likeliest_move_list = []
    main_proba_list = []
    played_move_prob_list = []
    move_probs_list = []
    for node, played_move, player_elo, opponent_elo in df_game[
        ["node", "played_move", "player_elo", "opponent_elo"]
    ].values:
        move_probs = toby.move_probs(
            node.parent.board(),
            int(player_elo),
            int(opponent_elo),
            node.game().headers.get("TimeControl"),
        )
        likeliest_move_list.append(Move.from_uci(next(iter(move_probs))))
        main_proba_list.append(next(iter(move_probs.values())))
        played_move_prob_list.append(move_probs.get(played_move.uci(), 0.0))
        move_probs_list.append(move_probs)
    df_game["likeliest_move"] = likeliest_move_list  # type: ignore[assignment]
    df_game["likeliest_move_proba"] = main_proba_list
    df_game["played_move_proba"] = played_move_prob_list
    df_game["move_probs"] = pd.Series(
        move_probs_list, index=df_game.index, dtype=object
    )
    return df_game


@beartype
def get_position_depth(
    board: Board,
    elo: int,
    engine: chess.engine.SimpleEngine,
    times: list[float] | None = None,
) -> tuple[int, Move]:
    """Perform to separate Stockfish analysis, a quick one of time 0.1 and
    a longer one of time 1.
    The more different are the two analysis, the more complex the position is.
    We set the time needed to fully appreciate the position in our analysis
    accordingly.

    Args:
        board (Board): The position to assess.
        elo (int): The player's ELO.
        engine (chess.engine.SimpleEngine): The UCI engine to use.
        times (list, optional): The times to perform the two analysis.
        Defaults to [0.3, 1].

    Returns:
        tuple[int, Move]: The defined depth to use for further analysis and
        the best move of the quick analysis (first time).
    """
    if times is None:
        times = [0.3, 1.0]
    evals = []
    best_moves = []
    depth: list[int] = []
    for time in times:
        info = analyse(engine, board, chess.engine.Limit(time=time))
        eval_score = get_es(elo, info["score"].white().score(mate_score=10000))
        best_move = info["pv"][0]
        evals.append(eval_score)
        best_moves.append(best_move)
        depth.append(info["depth"])
    # Indicateur 1 : Changement d'évaluation entre depths
    delta_evals = abs(evals[1] - evals[0])
    # Indicateur 2 : Changement de meilleur coup
    changement_coup = best_moves[0] != best_moves[1]
    if delta_evals > 0.02 and changement_coup:
        return int(depth[1] * 1.1), best_moves[0]
    elif delta_evals > 0.02 or changement_coup:
        return depth[1], best_moves[0]
    else:
        return depth[0], best_moves[0]


@beartype
def get_eval(
    board: Board,
    engine: chess.engine.SimpleEngine,
    depth: int,
) -> dict[str, Any]:
    """Compute the position's evaluation and the best variation
    according to the engine and the position's complexity.

    Args:
        board (Board): The position to analyse.
        engine (chess.engine.SimpleEngine): The engine to use.
        depth (int): The depth to perform the analysis.

    Returns:
        dict: a dictionary containing the two best variations and their score.
    """
    info = analyse(engine, board, chess.engine.Limit(depth=depth))
    eval_result = {"variation": info["pv"], "score": info["score"]}
    return eval_result


def _encode_evaluation(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Forme JSON d'une évaluation de `evaluate_position`."""
    relative = evaluation["score"].relative
    return {
        "variation": [move.uci() for move in evaluation["variation"]],
        "cp": relative.cp if isinstance(relative, Cp) else None,
        "mat": relative.moves if isinstance(relative, Mate) else None,
        "trait": evaluation["score"].turn,
        "analyse_rapide": evaluation["quick_best_move"].uci(),
    }


def _decode_evaluation(stored: dict[str, Any]) -> dict[str, Any]:
    """Évaluation de `evaluate_position` relue de sa forme JSON."""
    relative = Cp(stored["cp"]) if stored["mat"] is None else Mate(stored["mat"])
    return {
        "variation": [Move.from_uci(uci) for uci in stored["variation"]],
        "score": PovScore(relative, stored["trait"]),
        "quick_best_move": Move.from_uci(stored["analyse_rapide"]),
    }


@beartype
def evaluate_position(
    board: Board,
    elo: int,
    engine: chess.engine.SimpleEngine,
    cache: EngineCache | None = None,
) -> dict[str, Any]:
    """Assess a position according to its complexity.

    Args:
        board (Board): The position to analyse.
        elo (int): The player's ELO.
        engine (chess.engine.SimpleEngine): The engine to use.
        cache (EngineCache, optional): Disk cache of the evaluations. The depth
            comes from two time-limited analyses, so a cached position keeps
            the same evaluation from one run to the next.

    Returns:
        dict: A dictionary containing the best variation, its score and the best
        move of the quick analysis (`quick_best_move`).
    """

    def compute() -> dict[str, Any]:
        depth, quick_best_move = get_position_depth(board, elo, engine)
        eval_result = get_eval(board, engine, depth)
        eval_result["quick_best_move"] = quick_best_move
        return eval_result

    key = {
        "fen": board.fen(),
        "elo": elo,
        "moteur": engine_identity(engine) if cache is not None else "",
    }
    return memoized(
        cache,
        "evaluate_position",
        key,
        compute,
        (_encode_evaluation, _decode_evaluation),
    )


@beartype
def process_row(
    row_data: tuple[GameNode, int, Move, Move],
    engine_path: Path,
    cache: EngineCache | None = None,
) -> dict[str, Any]:
    """Get position and likeliest position evaluations.

    Args:
        row_data (tuple): List with needed infos.
        engine_path (Path): Path to the engine.
        cache (EngineCache, optional): Disk cache of the evaluations.

    Returns:
        dict[str, Any]: Dictionary with the two evaluations.
    """
    node, player_elo, played_move, likeliest_move = row_data
    engine = SimpleEngine.popen_uci(str(engine_path))
    engine.configure({"Threads": 2, "Hash": 256})
    evals: dict[str, Any] = {}
    evals["played_move_eval"] = evaluate_position(
        node.board(), player_elo, engine, cache
    )
    evals["likeliest_move_eval"] = evals["played_move_eval"]
    if played_move != likeliest_move:
        # Build the likeliest board by copying the parent board and pushing the
        # move — avoids mutating the shared game tree from multiple threads (#4)
        assert node.parent is not None
        likeliest_board = node.parent.board()
        likeliest_board.push(likeliest_move)
        evals["likeliest_move_eval"] = evaluate_position(
            likeliest_board, player_elo, engine, cache
        )
    engine.quit()
    return evals


@beartype
def evaluate_game(
    df_game: pd.DataFrame,
    engine_path: Path,
    workers: int,
    cache: EngineCache | None = None,
) -> pd.DataFrame:
    """Process each node of the game to get its evaluations.

    Args:
        df_game (pd.DataFrame): Dataframe of the game.
        engine_path (Path): Path to the engine.
        workers (int): Number of CPU workers to use in parallel.
        cache (EngineCache, optional): Disk cache of the evaluations.

    Returns:
        pd.DataFrame: The dataframe with evaluations added.
    """
    # itertuples is significantly faster than iterrows for row iteration (#6)
    row_data = [
        (row.node, row.player_elo, row.played_move, row.likeliest_move)
        for row in df_game[
            ["node", "player_elo", "played_move", "likeliest_move"]
        ].itertuples(index=False)
    ]
    process_func = partial(process_row, engine_path=engine_path, cache=cache)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        evals: list[dict[str, Any]] = list(executor.map(process_func, row_data))
    df_evals = pd.json_normalize(evals)
    df_game = pd.concat([df_game, df_evals], axis=1)
    return df_game


@cached
@beartype
def get_nags(
    is_forced: bool,
    two_moves_before_score: PovScore,
    before_move_score: PovScore,
    after_move_score: PovScore,
    player_elo: int,
    trap: Trap | None = None,
    brilliance: Brilliance | None = None,
    played_move_proba: float = 0.0,
) -> dict[str, Any]:
    """Compare the player's move performance with the best one.
    We use the two following references to classify a move.
    First the expected score delta between two moves as defined by chess.com :
    https://support.chess.com/en/articles/8572705-how-are-moves-classified-what-is-a-blunder-or-brilliant-etc
    Then, we add a criteria of advantage magnitude delta as defined there :
    https://chessdream.app/blogs/advanced-stockfish-analysis
    A dubious move reduces the player's advantage by a magnitude of at least 1 and
    its expected score by at least 0.05.
    A mistake reduces the player's advantage by a magnitude of at least 2 and
    its expected score by at least 0.1.
    A blunder reduces the player's advantage by a magnitude of 3 or more and
    its expected score by at least 0.2.
    A move is defined as brilliant (`!!`, see `nags.is_brilliant`, Stockfish only)
    if it is nearly the best move, nearly the only one, leads to a good result,
    is objectively difficult (sacrifice, quiet move, found late by the engine)
    and Toby gives it a low probability (`BRILLIANT_HUMAN_PROBA_MAX`).

    A move is defined as good if :

        - the player's expected score improved by at least 0.1.
        - the player's avantage magnitude improved by at least 2.

    A move is defined as speculative (`!?`, see `nags.is_speculative`) if it is
    not a mistake and makes the opponent likely to go wrong (`P_err`) because
    of the move itself.

    Args:
        is_forced (bool): True if the move is forced.
        two_moves_before_score (PovScore): The position's evaluation last time
        the current player played.
        before_move_score (PovScore): The position's evaluation before the
        current player moved.
        after_move_score (PovScore): The position's evaluation after the
        current player moved.
        player_elo (int): The player's ELO.
        trap (Trap, optional): The opponent's replies after the played move
        and after the best move, None if the move is not a candidate.
        brilliance (Brilliance, optional): The Stockfish facts of the move,
        None if the move is not a candidate.
        played_move_proba (float): Toby's probability of the played move.

    Returns:
        dict: A dictionary with all needed informations.
    """
    color_player = bool(before_move_score.turn)  # True = white (#11)
    adv_after_move = get_advantage(after_move_score.white().score(mate_score=100000))
    nag_after_move = get_nag_advantage(adv_after_move)
    es_after_move = get_es(
        player_elo, after_move_score.white().score(mate_score=100000)
    )
    adv_before_move = get_advantage(before_move_score.white().score(mate_score=100000))
    es_before_move = get_es(
        player_elo, before_move_score.white().score(mate_score=100000)
    )
    adv_two_moves_before = get_advantage(
        two_moves_before_score.white().score(mate_score=100000)
    )
    es_two_moves_before = get_es(
        player_elo, two_moves_before_score.white().score(mate_score=100000)
    )
    if not color_player:
        es_after_move = 1 - es_after_move
        es_before_move = 1 - es_before_move
        es_two_moves_before = 1 - es_two_moves_before
    es_after_before_delta = es_after_move - es_before_move
    es_after_two_moves_before_delta = es_after_move - es_two_moves_before
    adv_after_before_delta = abs(adv_after_move - adv_before_move)
    adv_after_two_moves_before_delta = abs(adv_after_move - adv_two_moves_before)
    nag_dict: dict[str, Any] = {
        "nag": [],
        "es_after_two_moves_before_delta": es_after_two_moves_before_delta,
        "es_after_before_delta": es_after_before_delta,
        "es_after_move": es_after_move,
    }
    if is_forced:
        nag_dict["nag"] = [chess.pgn.NAG_SINGULAR_MOVE]
    else:
        if es_after_before_delta <= -0.2 and adv_after_before_delta >= 3:
            nag_dict["nag"] = [chess.pgn.NAG_BLUNDER]
        elif es_after_before_delta <= -0.2 or (
            es_after_before_delta <= -0.1 and adv_after_before_delta >= 2
        ):
            nag_dict["nag"] = [chess.pgn.NAG_MISTAKE]
        elif es_after_before_delta <= -0.05 and adv_after_before_delta >= 1:
            nag_dict["nag"] = [chess.pgn.NAG_DUBIOUS_MOVE]
        elif brilliance is not None and is_brilliant(
            es_before_move, es_after_move, brilliance, played_move_proba
        ):
            nag_dict["nag"] = [chess.pgn.NAG_BRILLIANT_MOVE]
            nag_dict["brilliant_gap"] = brilliance.es_best - brilliance.es_alternative
            nag_dict["brilliant_proba"] = played_move_proba
            nag_dict["brilliant_reasons"] = [
                reason
                for reason, present in (
                    ("sacrifice", brilliance.is_sacrifice),
                    ("tranquille", brilliance.is_quiet),
                    ("tardif", brilliance.found_late),
                )
                if present
            ]
        elif (
            adv_after_two_moves_before_delta >= 2
            and es_after_two_moves_before_delta >= 0.1
        ):
            nag_dict["nag"] = [chess.pgn.NAG_GOOD_MOVE]
        elif trap is not None and is_speculative(es_after_before_delta, trap):
            nag_dict["nag"] = [chess.pgn.NAG_SPECULATIVE_MOVE]
            nag_dict["p_err"] = p_err(trap.played)
            nag_dict["p_err_best"] = p_err(trap.best)
            losing = losing_replies(trap.played)
            reply = max(losing, key=lambda move: trap.played.probs.get(move, 0.0))
            nag_dict["trap_reply"] = reply
            nag_dict["trap_reply_proba"] = trap.played.probs.get(reply, 0.0)
            nag_dict["trap_reply_loss"] = losing[reply]
        if len(nag_dict["nag"]) > 0:
            nag_dict["nag"].append(nag_after_move)
    return nag_dict


@cached
@beartype
def get_comment(
    node: GameNode,
    played_move_score: PovScore,
    nag_dict: dict[str, Any],
) -> str:
    """Generate a comment for an annotated move according to its specificities.

    Args:
        node (GameNode): The node to comment.
        played_move_score (PovScore): The score position after the move.
        nag_dict (dict): The dictionary containing the NAG infos.

    Returns:
        str: The resulting comment.
    """
    comment = ""
    player_color = "noirs" if played_move_score.turn else "blancs"
    next_player_color = "blancs" if played_move_score.turn else "noirs"
    assert node.parent is not None
    if chess.pgn.NAG_BRILLIANT_MOVE in nag_dict["nag"]:
        reasons = {
            "sacrifice": "c'est un sacrifice",
            "tranquille": "c'est un coup tranquille alors que des prises ou des "
            "échecs existaient",
            "tardif": "le moteur ne le trouve pas tout de suite",
        }
        comment = (
            "Un coup brillant : presque le seul coup, le suivant perd "
            f"{100 * nag_dict['brilliant_gap']:.2f}% d'espérance de gain pour "
            f"les {player_color} ; "
            + ", ".join(reasons[reason] for reason in nag_dict["brilliant_reasons"])
            + ". Coup joué par environ "
            f"{100 * nag_dict['brilliant_proba']:.0f}% des joueurs de ce niveau "
            "selon Toby."
        )
    elif chess.pgn.NAG_GOOD_MOVE in nag_dict["nag"]:
        comment = (
            f"Un très bon coup qui améliore l'espérance de gain des {player_color} "
            f"de +{100 * nag_dict['es_after_two_moves_before_delta']:.2f}%."
        )
    elif chess.pgn.NAG_SPECULATIVE_MOVE in nag_dict["nag"]:
        reply = node.board().san(Move.from_uci(nag_dict["trap_reply"]))
        comment = (
            "Un coup piégeux. Dans la position résultante, les "
            f"{next_player_color} ont une probabilité de "
            f"{100 * nag_dict['p_err']:.2f}% de jouer une réponse perdante "
            f"(contre {100 * nag_dict['p_err_best']:.2f}% après le meilleur coup), "
            f"la plus probable étant {reply} "
            f"({100 * nag_dict['trap_reply_proba']:.2f}%) qui perd "
            f"{100 * nag_dict['trap_reply_loss']:.2f}% d'espérance de gain."
        )
    elif any(  # dubious, mistake and blunder share the same comment format (#10)
        nag in nag_dict["nag"]
        for nag in (
            chess.pgn.NAG_DUBIOUS_MOVE,
            chess.pgn.NAG_MISTAKE,
            chess.pgn.NAG_BLUNDER,
        )
    ):
        comment = (
            f"Espérance de gain pour les {player_color} : "
            f"{100 * nag_dict['es_after_before_delta']:.2f}%."
        )
    return comment


@beartype
def comment_end(end_node: GameNode, last_eval: float, last_player_color: str) -> str:
    """Analyse the game's end nature and provide an adapted comment.

    Args:
        end_node (chess.pgn.ChildNode): The last node of the game.
        last_eval (float): Last expected score of the game.
        last_player_color (str): Color of the last player of the game.

    Returns:
        str: The comment of the end node.
    """
    if end_node.board().outcome():
        if end_node.board().is_stalemate():
            return "Stalemate"
        elif end_node.board().is_insufficient_material():
            return " Insufficient material to mate"
        elif end_node.board().can_claim_fifty_moves():
            return " Fifty move rule"
        elif end_node.board().can_claim_threefold_repetition():
            return " Three-fold repetition"
        elif end_node.board().is_checkmate():
            return " Checkmate"
        return ""
    else:
        end_comment = (
            f"Espérance de gain pour les {last_player_color} : {100 * last_eval:.2f}%"
        )
        return end_comment


@beartype
def df_to_pgn(df: pd.DataFrame) -> Game:
    """Convert a dataframe to a PGN game.

    Args:
        df (pd.DataFrame): The dataframe with all the infos.

    Returns:
        Game: A PGN formatted game.
    """
    node = df.iloc[-1:]["node"].values[0]
    last_eval = df.iloc[-1:]["nag_dict"].values[0]["es_after_move"]
    last_player_color = (
        "noirs" if df.iloc[-1:]["played_move_eval.score"].values[0].turn else "blancs"
    )
    node = clean_previous_variations(node)
    for _index, row in df[::-1].iterrows():
        node.nags = row["nag_dict"]["nag"]
        node.comment = row["comment"]
        if (
            len(row["nag_dict"]["nag"]) > 0
            and row["nag_dict"]["nag"][0]
            in [
                chess.pgn.NAG_DUBIOUS_MOVE,
                chess.pgn.NAG_MISTAKE,
                chess.pgn.NAG_BLUNDER,
            ]
            and row["best_move_variation"][0] != row["played_move"]
        ):
            assert node.parent is not None
            node.parent.add_line(
                moves=row["best_move_variation"], comment="Meilleure variante."
            )
        assert node.parent is not None
        node = node.parent
    node.end().comment = comment_end(node.end(), last_eval, last_player_color)
    return cast(Game, node.root())


@beartype
def summarise_game(game: Game, client: OpenAI, openai_model: str) -> Game:
    """Prompt GPT for a synthesis of the entire game
    to insert as final comment.

    Args:
        game (Game): The game to summarized.
        client (OpenAI): OpenAI API's client.
        openai_model (str): OpenAI model name to use.

    Returns:
        chess.pgn.Game: The game with the synthesis as final comment.
    """
    response = client.responses.create(
        model=openai_model,
        instructions="Tu es un coach d'échecs de niveau 3200 ELO en charge de "
        f"produire une analyse éclairante de la partie {game}.",
        input="Répond en trois phrases. Une pour mettre en lumière les moments "
        "clés de la partie. Une pour résumer les réussites et les erreurs des "
        "blancs ainsi que ce qu'ils doivent améliorer. Enfin, une dernière pour "
        "résumer les réussites et les erreurs de noirs ainsi que ce qu'ils "
        "doivent améliorer.",
    )
    llm_comments.log_usage(response, "résumé")
    game.end().comment += f" - {response.output_text}"
    return game


@dataclass(frozen=True)
class _Candidate:
    """Move to evaluate for `!?` and/or `!!` (see `evaluate_candidates`)."""

    node: GameNode
    move: Move
    best_move: Move
    quick_best_move: Move
    player_elo: int
    opponent_elo: int
    played_probs: dict[str, float] | None
    brilliant: bool


@beartype
def _es_after_before_delta(
    before_score: PovScore, after_score: PovScore, elo: int
) -> float:
    """Expected score gained by the player with his move (his point of view)."""
    delta = get_es(elo, after_score.white().score(mate_score=100000)) - get_es(
        elo, before_score.white().score(mate_score=100000)
    )
    return delta if before_score.turn else -delta


@beartype
def process_candidate(
    candidate: _Candidate, engine_path: Path, cache: EngineCache | None = None
) -> tuple[Replies | None, Brilliance | None]:
    """Evaluate the played move of a candidate with Stockfish.

    Toby is not asked for the position after the best move here: it is only
    needed if the replies after the played move already pass the absolute and
    relative thresholds of `!?` (see `complete_trap`).

    Args:
        candidate (_Candidate): The move and its context.
        engine_path (Path): Path to the engine.
        cache (EngineCache, optional): Disk cache of the evaluations.

    Returns:
        tuple: The replies after the played move (None if not a `!?` candidate
        or if they fail the thresholds) and the `Brilliance` (None if not a
        `!!` candidate).
    """
    assert candidate.node.parent is not None
    board_before = candidate.node.parent.board()
    engine = SimpleEngine.popen_uci(str(engine_path))
    engine.configure({"Threads": 2, "Hash": 256})
    played: Replies | None = None
    brilliance: Brilliance | None = None
    try:
        if candidate.played_probs is not None:
            replies = Replies(
                candidate.played_probs,
                reply_es(
                    candidate.node.board(),
                    engine,
                    candidate.opponent_elo,
                    candidate.played_probs,
                    cache,
                ),
            )
            if passes_p_err_thresholds(replies):
                played = replies
        if candidate.brilliant:
            brilliance = brilliance_facts(
                board_before,
                candidate.move,
                candidate.quick_best_move,
                engine,
                candidate.player_elo,
                cache,
            )
    finally:
        engine.quit()
    return played, brilliance


@beartype
def complete_trap(
    candidate: _Candidate,
    played: Replies,
    best_probs: dict[str, float],
    engine_path: Path,
    cache: EngineCache | None = None,
) -> Trap:
    """Evaluate the replies after the best move and build the `Trap`.

    Args:
        candidate (_Candidate): The move and its context.
        played (Replies): The replies after the played move.
        best_probs (dict): Toby's distribution after the best move.
        engine_path (Path): Path to the engine.
        cache (EngineCache, optional): Disk cache of the evaluations.

    Returns:
        Trap: The replies after the played move and after the best move.
    """
    assert candidate.node.parent is not None
    board_best = candidate.node.parent.board()
    board_best.push(candidate.best_move)
    engine = SimpleEngine.popen_uci(str(engine_path))
    engine.configure({"Threads": 2, "Hash": 256})
    try:
        best = Replies(
            best_probs,
            reply_es(board_best, engine, candidate.opponent_elo, best_probs, cache),
        )
    finally:
        engine.quit()
    return Trap(played, best)


@beartype
def evaluate_candidates(
    df: pd.DataFrame,
    engine_path: Path,
    toby: TobyEngine,
    workers: int,
    cache: EngineCache | None = None,
) -> pd.DataFrame:
    """Add the `trap` and `brilliance` columns, only evaluated for candidates.

    A move is a `!?` candidate if it is not forced, not the best move and not a
    mistake. It is a `!!` candidate if it is not forced and is the best move
    or nearly so. Other moves keep None in both columns.

    Toby is not shared between threads, so the played moves are evaluated first
    (Stockfish, in parallel); Toby then gives, one position at a time, the
    distribution after the best move of the candidates that passed the `!?`
    thresholds; Stockfish finally completes them in parallel.

    Args:
        df (pd.DataFrame): The output of `_build_analysis_columns`.
        engine_path (Path): Path to the engine.
        toby (TobyEngine): Toby, for the position after the best move.
        workers (int): Number of CPU workers to use in parallel.
        cache (EngineCache, optional): Disk cache of the Stockfish evaluations.

    Returns:
        pd.DataFrame: The dataframe with the two columns added.
    """
    candidates: dict[Any, _Candidate] = {}
    for index, row in df.iterrows():
        if row["is_forced"]:
            continue
        delta = _es_after_before_delta(
            row["before_move_score"], row["played_move_eval.score"], row["player_elo"]
        )
        best_move = row["best_move_variation"][0]
        trap_candidate = (
            best_move != row["played_move"]
            and delta >= -SPECULATIVE_LOSS_MAX
            and isinstance(row["next_move_probs"], dict)
        )
        brilliant = delta >= -BRILLIANT_BEST_TOLERANCE
        if not (trap_candidate or brilliant):
            continue
        candidates[index] = _Candidate(
            node=row["node"],
            move=row["played_move"],
            best_move=best_move,
            quick_best_move=row["quick_best_move_before"],
            player_elo=row["player_elo"],
            opponent_elo=row["opponent_elo"],
            played_probs=row["next_move_probs"] if trap_candidate else None,
            brilliant=brilliant,
        )
    process_func = partial(process_candidate, engine_path=engine_path, cache=cache)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        facts = dict(
            zip(
                candidates,
                executor.map(process_func, candidates.values()),
                strict=True,
            )
        )
    survivors: dict[Any, tuple[Replies, dict[str, float]]] = {}
    for index, (played, _) in facts.items():
        if played is None:
            continue
        candidate = candidates[index]
        assert candidate.node.parent is not None
        board_best = candidate.node.parent.board()
        board_best.push(candidate.best_move)
        survivors[index] = (
            played,
            {}
            if board_best.is_game_over()
            else toby.move_probs(
                board_best,
                candidate.opponent_elo,
                candidate.player_elo,
                candidate.node.game().headers.get("TimeControl"),
            ),
        )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        traps = dict(
            zip(
                survivors,
                executor.map(
                    lambda item: complete_trap(
                        candidates[item[0]],
                        item[1][0],
                        item[1][1],
                        engine_path,
                        cache,
                    ),
                    survivors.items(),
                ),
                strict=True,
            )
        )
    df = df.copy()
    df["trap"] = pd.Series({i: traps.get(i) for i in facts}, dtype=object)
    df["brilliance"] = pd.Series({i: f[1] for i, f in facts.items()}, dtype=object)
    return df


@beartype
def _build_analysis_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Align each row with the context it needs for NAG/comment computation:
    previous evaluations (shift forward) and the opponent's move distribution
    after the played move (shift back).

    Args:
        df (pd.DataFrame): Fully evaluated game DataFrame.

    Returns:
        pd.DataFrame: Copy of df starting from move index 2, with context
        columns added.
    """
    df = df.copy()
    df["best_move_variation"] = df.shift(1)["played_move_eval.variation"]
    df["before_move_score"] = df.shift(1)["played_move_eval.score"]
    df["two_moves_before_score"] = df.shift(2)["played_move_eval.score"]
    df["quick_best_move_before"] = df.shift(1)["played_move_eval.quick_best_move"]
    df["next_move_probs"] = df.shift(-1)["move_probs"]
    return df.iloc[2:].copy()  # first two rows lack the required context (#5)


@beartype
def process_game(
    game: Game,
    config_path: Path,
    engine_path: Path,
    toby: TobyEngine,
    n_workers: int,
    openai_client: OpenAI,
    comment: bool,
    openai_model: str = "gpt-4.1",
    moments_out: list[dict[str, Any]] | None = None,
    player_color: bool | None = None,
    annotated: set[int] | None = None,
    deep_comments: int = 0,
    cache_dir: Path | None = None,
    batch_out: list[llm_comments.PendingGame] | None = None,
    questions: list[Question] | None = None,
    source_pgn: str | None = None,
    engine_cache: EngineCache | None = None,
    facts_out: list[dict[str, Any]] | None = None,
) -> Game:
    """Iterate through a game from the last theoretical move to the end.
    For each move, detect if it is a critical one.
    If so, we annonate it with the appropriates NAGs and we provide
    a comment.
    Finally, we provide a comment to explain why the game ended and
    we ask GPT for a game analysis.

    Args:
        game (Game): The game to comment.
        config_path (Path): Path to the config folder.
        engine_path (Path): Path to the engine.
        toby (TobyEngine): Toby (https://toby.tribychess.org).
        n_workers (int): Number of CPU workers to use.
        openai_client (OpenAI): The OpenAI API client to use.
        comment (bool): Whether to ask GPT for a comment of the game or not.
        openai_model (str): OpenAI model name to use for game summarisation.
            Defaults to "gpt-4.1". Read from OPENAI_MODEL env var in __main__.py.
        moments_out (list, optional): If given, receives the fact files of the
            key moments (see `moments.build_moments`). The annotated game is
            not modified.
        player_color (bool, optional): Colour of the analysed player used to
            select key moments (True = white). None means both colours.
        annotated (set, optional): Plies the source PGN marks ``?!``, ``?`` or
            ``??`` (see `moments.annotated_plies`), always candidate moments.
        deep_comments (int): Number of key moments commented by the LLM, in one
            call that also writes the summary. 0 keeps the legacy summary call.
            Needs ``comment``.
        cache_dir (Path, optional): Folder of the per-game comment cache.
        batch_out (list, optional): If given, the LLM request is appended here
            instead of being sent (Batch API); the caller applies the answer
            with `llm_comments.finish_pending`.
        questions (list, optional): Player's questions (see
            `questions.read_questions`). Each one is always a commented moment,
            even with ``deep_comments`` at 0.
        source_pgn (str, optional): The player's PGN with its comments and
            variations, hashed for the cache key. Defaults to ``str(game)``.
        engine_cache (EngineCache, optional): Disk cache of the Stockfish
            evaluations (Toby's cache is held by ``toby``). None ignores it.
        facts_out (list, optional): If given, receives one record per analysed
            move (``node``, ``is_forced``, ``played_move_proba``, ``nag_dict``,
            ``brilliance``, ``trap``, ``best_move_variation``), for the
            evaluation bench. The annotated game is not modified.

    Returns:
        Game: The annotated game.
    """
    questions = questions or []
    deep = comment and (deep_comments > 0 or bool(questions))
    key = llm_comments.cache_key(
        source_pgn if source_pgn is not None else str(game),
        deep_comments,
        player_color,
        openai_model,
    )
    cache_path = cache_dir / f"{key}.json" if deep and cache_dir is not None else None
    cached = llm_comments.load_cache(cache_path)
    timer = GameTimer(
        f"{game.headers.get('White', '?')} - {game.headers.get('Black', '?')}"
    )
    with timer.step("ouverture"):
        opening_node = _reach_questions(
            classify_opening(game, config_path / "lichess_eco.parquet"), questions
        )
        df_game = extract_game_data(opening_node)
    with timer.step("get_move_probs"):
        df_game = get_move_probs(df_game, toby)
    with timer.step("evaluate_game"):
        df_game = evaluate_game(
            df_game, engine_path=engine_path, workers=n_workers, cache=engine_cache
        )
    # Build context columns and drop the first two rows that lack prior context
    df_game_to_comment = _build_analysis_columns(df_game)
    with timer.step("evaluate_candidates"):
        df_game_to_comment = evaluate_candidates(
            df_game_to_comment, engine_path, toby, n_workers, engine_cache
        )
    # Use named kwargs to make the column→parameter mapping explicit (#9)
    df_game_to_comment["nag_dict"] = df_game_to_comment.apply(
        lambda row: get_nags(
            is_forced=row["is_forced"],
            two_moves_before_score=row["two_moves_before_score"],
            before_move_score=row["before_move_score"],
            after_move_score=row["played_move_eval.score"],
            player_elo=row["player_elo"],
            trap=row["trap"] if isinstance(row["trap"], Trap) else None,
            brilliance=(
                row["brilliance"] if isinstance(row["brilliance"], Brilliance) else None
            ),
            played_move_proba=row["played_move_proba"],
        ),
        axis=1,
    )
    if facts_out is not None:
        columns = [
            "node",
            "is_forced",
            "played_move_proba",
            "nag_dict",
            "brilliance",
            "trap",
            "best_move_variation",
        ]
        facts_out.extend(
            {str(key): value for key, value in record.items()}
            for record in df_game_to_comment[columns].to_dict("records")
        )
    dossiers: list[dict[str, Any]] = []
    if moments_out is not None or (deep and cached is None):
        with timer.step("build_moments"):
            dossiers = build_moments(
                df_game_to_comment,
                engine_path,
                color=player_color,
                k=deep_comments if deep else MOMENTS_K,
                annotated=annotated,
                questions=questions,
            )
    if moments_out is not None:
        moments_out.extend(dossiers)
    df_game_to_comment["comment"] = df_game_to_comment.apply(
        lambda row: get_comment(
            node=row["node"],
            played_move_score=row["played_move_eval.score"],
            nag_dict=row["nag_dict"],
        ),
        axis=1,
    )
    commented_game = df_to_pgn(df_game_to_comment)
    if deep:
        with timer.step("appel LLM"):
            commented_game = _deep_comment(
                commented_game,
                dossiers,
                cached,
                (openai_client, openai_model, config_path),
                (cache_path, batch_out),
            )
    elif comment:
        with timer.step("appel LLM"):
            commented_game = summarise_game(commented_game, openai_client, openai_model)
    timer.summary()
    return commented_game


def _reach_questions(opening_node: GameNode, questions: list[Question]) -> GameNode:
    """Remonte le début de l'analyse jusqu'au premier coup questionné.

    Deux lignes d'analyse précèdent toute ligne annotée (`_build_analysis_columns`) :
    le départ est donc le coup qui précède d'un demi-coup le premier coup questionné.
    """
    if not questions:
        return opening_node
    start = max(min(q.ply for q in questions) - 1, 2)
    node = opening_node
    while node.ply() > start and node.parent is not None:
        node = node.parent
    return node


def _deep_comment(
    game: Game,
    dossiers: list[dict[str, Any]],
    cached: dict[str, Any] | None,
    llm: tuple[OpenAI, str, Path],
    target: tuple[Path | None, list[llm_comments.PendingGame] | None],
) -> Game:
    """Pose les commentaires qualitatifs : cache, appel unique ou requête Batch."""
    client, model, config_path = llm
    cache_path, batch_out = target
    result = cached
    if result is None:
        body = llm_comments.build_request(game, dossiers, model, config_path)
        if batch_out is not None:
            batch_out.append(
                llm_comments.PendingGame(
                    "partie", body, dossiers, cache_path, model, config_path
                )
            )
            return game
        label = f"{game.headers.get('White', '?')} - {game.headers.get('Black', '?')}"
        text = llm_comments.request_comments(client, body, label)
        result = llm_comments.complete_result(
            client, game, text, dossiers, (model, config_path, cache_path)
        )
    if result is not None:
        llm_comments.apply_comments(game, result)
    return game
