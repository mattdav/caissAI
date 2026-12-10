"""Entry point for the caissAI CLI."""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import psutil
from dotenv import find_dotenv, load_dotenv
from openai import OpenAI

from caissAI.bin.annotator import comment_game_from_input_dir, comment_games_from_file
from caissAI.bin.engine_cache import open_engine_cache
from caissAI.bin.llm_comments import resolve_deep_comments
from caissAI.bin.paths import (
    resolve_data_dir,
    resolve_log_dir,
    resolve_pgn_path,
    resolve_toby_path,
)
from caissAI.bin.toby import (
    DEFAULT_RATING_SOURCE,
    DEFAULT_TIME_CONTROL,
    TobyEngine,
    launch_command,
)
from caissAI.bin.utils import (
    get_folder_path,
    list_games,
    parse_game_indices,
    read_games_from_file,
)

logger = logging.getLogger(__name__)


def main() -> None:  # pragma: no cover
    """Entry point for the caissAI CLI."""
    env_file = find_dotenv(usecwd=True) or str(
        Path(__file__).parent.parent.parent / ".env"
    )
    load_dotenv(env_file)

    config_path = get_folder_path("config")
    log_path = resolve_log_dir()
    log_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        filename=log_path / f"app_{timestamp}.log",
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.DEBUG,
    )

    parser = argparse.ArgumentParser(
        prog="caissAI",
        description=(
            "Annote des parties d'échecs avec Toby + Stockfish + GPT.\n\n"
            "Sans --pgn : traite tous les fichiers PGN du dossier data/input/.\n"
            "Avec --pgn  : traite les parties sélectionnées du fichier indiqué."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--pgn",
        metavar="CHEMIN",
        default=None,
        help=(
            "Fichier PGN source (peut contenir plusieurs parties). "
            'Ex : --pgn "C:/ChessBase/mes parties.pgn". '
            "Repli sur la variable CAISSAI_PGN si absent."
        ),
    )
    parser.add_argument(
        "--output",
        metavar="CHEMIN",
        default=None,
        help=(
            "Fichier PGN de sortie pour les parties annotées. "
            "Défaut : le fichier source --pgn lui-même (les parties annotées "
            "sont ajoutées à la suite). "
            "Les parties sont ajoutées à la suite si le fichier existe déjà."
        ),
    )
    parser.add_argument(
        "--games",
        metavar="N",
        nargs="+",
        default=None,
        help=(
            "Indices (1-basés) des parties à annoter, isolés ou en plage. "
            "Ex : --games 3  ou  --games 1 5 12  ou  --games 250:266 "
            "(plage inclusive)  ou un mélange : --games 3 250:266. "
            "Utilisez --list pour connaître les indices."
        ),
    )
    parser.add_argument(
        "--player",
        metavar="NOM",
        default=None,
        help=(
            "Filtre les parties par nom de joueur (correspondance partielle, "
            "insensible à la casse). Ex : --player Dupont"
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Affiche la liste numérotée des parties du fichier --pgn et quitte.",
    )
    parser.add_argument(
        "--no-comment",
        action="store_true",
        help="Désactive le résumé GPT (annotation Stockfish + Toby uniquement).",
    )
    parser.add_argument(
        "--moments-json",
        metavar="FICHIER",
        default=None,
        help=(
            "Écrit dans ce fichier JSON les dossiers de faits des moments clés "
            "de chaque partie traitée (le PGN produit est inchangé)."
        ),
    )
    parser.add_argument(
        "--deep-comments",
        metavar="K",
        type=int,
        default=None,
        help=(
            "Nombre de moments clés commentés par le LLM, en un seul appel par "
            "partie (résumé compris). 0 : résumé seul, comportement historique. "
            "Repli sur CAISSAI_DEEP_COMMENTS, défaut 4."
        ),
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help=(
            "Envoie les parties par l'API Batch d'OpenAI (tarif réduit, réponse "
            "sous 24 h) au lieu d'un appel immédiat par partie. "
            "Incompatible avec --deep-comments 0 et --no-comment."
        ),
    )
    parser.add_argument(
        "--no-engine-cache",
        action="store_true",
        help=(
            "Ignore le cache disque des analyses de Toby et de Stockfish "
            "(<CAISSAI_DATA_DIR>/cache/engines/) : ni lecture, ni écriture."
        ),
    )
    parser.add_argument(
        "--workers",
        metavar="N",
        type=int,
        default=None,
        help="Nombre de workers CPU (défaut : moitié des CPUs logiques).",
    )
    args = parser.parse_args()

    pgn_path = resolve_pgn_path(args.pgn)

    game_indices: list[int] | None = None
    if args.games:
        try:
            game_indices = parse_game_indices(args.games)
        except ValueError as exc:
            parser.error(str(exc))

    # ── Mode --list : ne nécessite ni OpenAI ni Stockfish, on sort tôt ────
    if args.list:
        if pgn_path is None:
            parser.error("--list requiert --pgn (ou la variable CAISSAI_PGN).")
        if not pgn_path.is_file():
            parser.error(f"Fichier introuvable : {pgn_path}")
        list_games(read_games_from_file(pgn_path))
        sys.exit(0)

    # ── Validation des variables d'environnement (inutile pour --list) ────
    try:
        deep_comments = resolve_deep_comments(args.deep_comments)
    except ValueError as exc:
        parser.error(str(exc))
    if args.batch and (deep_comments == 0 or args.no_comment):
        parser.error("--batch requiert --deep-comments > 0 et pas de --no-comment.")

    openai_api_key = os.environ.get("OPENAI_API_KEY", "")
    stockfish_path_str = os.environ.get("STOCKFISH_PATH", "")
    toby_path_str = resolve_toby_path()

    legacy_openai_model = os.environ.get("OPENAI_MODEL", "").strip()
    if legacy_openai_model:
        logger.warning(
            "OPENAI_MODEL est dépréciée, utilisez CAISSAI_OPENAI_MODEL à la place."
        )
    openai_model = os.environ.get(
        "CAISSAI_OPENAI_MODEL", legacy_openai_model or "gpt-4.1"
    )

    missing = []
    if not openai_api_key:
        missing.append("OPENAI_API_KEY")
    if not stockfish_path_str:
        missing.append("STOCKFISH_PATH")
    if not toby_path_str:
        missing.append("CAISSAI_TOBY_PATH")
    if missing:
        parser.error(
            f"Variables d'environnement manquantes dans .env : {', '.join(missing)}"
        )

    engine_path = Path(stockfish_path_str)
    if not engine_path.exists():
        parser.error(f"Stockfish introuvable : {engine_path}")

    # ── Initialisation des ressources lourdes ──────────────────────────────
    n_workers = args.workers or int((psutil.cpu_count(logical=True) or 2) / 2)
    openai_client = OpenAI(api_key=openai_api_key)
    comment = not args.no_comment
    moments_json = Path(args.moments_json) if args.moments_json else None

    try:
        launch_command(toby_path_str)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    rating_source = os.environ.get("CAISSAI_RATING_SOURCE", DEFAULT_RATING_SOURCE)
    time_control = os.environ.get("CAISSAI_TIME_CONTROL", DEFAULT_TIME_CONTROL)
    logger.info("Toby : %s (%s, %s)", toby_path_str, rating_source, time_control)
    engine_cache = open_engine_cache(args.no_engine_cache)
    with TobyEngine.launch(
        toby_path_str, rating_source, time_control, engine_cache
    ) as toby:
        # ── Mode --pgn (ou CAISSAI_PGN) ──────────────────────────────────────────
        if pgn_path is not None:
            if not pgn_path.is_file():
                parser.error(f"Fichier introuvable : {pgn_path}")

            output_path = Path(args.output) if args.output else pgn_path

            comment_games_from_file(
                pgn_path=pgn_path,
                output_path=output_path,
                config_path=config_path,
                engine_path=engine_path,
                toby=toby,
                n_workers=n_workers,
                openai_client=openai_client,
                comment=comment,
                openai_model=openai_model,
                indices=game_indices,
                player=args.player,
                moments_json=moments_json,
                deep_comments=deep_comments,
                batch=args.batch,
                engine_cache=engine_cache,
            )

        # ── Mode classique input/output ────────────────────────────────────────
        else:
            data_path = resolve_data_dir()
            (data_path / "input").mkdir(parents=True, exist_ok=True)
            (data_path / "output").mkdir(parents=True, exist_ok=True)
            comment_game_from_input_dir(
                data_path=data_path,
                config_path=config_path,
                engine_path=engine_path,
                toby=toby,
                n_workers=n_workers,
                openai_client=openai_client,
                comment=comment,
                openai_model=openai_model,
                moments_json=moments_json,
                deep_comments=deep_comments,
                batch=args.batch,
                engine_cache=engine_cache,
            )


if __name__ == "__main__":
    main()
