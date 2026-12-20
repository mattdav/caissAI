"""Commande `caissAI-banc` : compare les NAGs de caissAI à ceux d'un annotateur.

Une partie terminée laisse `parties/<id>.jsonl` (un coup comparé par ligne) puis
`parties/<id>.json` (ses métadonnées, écrites en dernier) : relancer la commande
reprend aux parties sans `.json`.
"""

import argparse
import json
import logging
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil
from beartype import beartype
from chess.pgn import Game
from dotenv import find_dotenv, load_dotenv
from openai import OpenAI

from caissAI.bin.engine_cache import open_engine_cache
from caissAI.bin.game_analyzer import process_game
from caissAI.bin.toby import (
    DEFAULT_RATING_SOURCE,
    DEFAULT_TIME_CONTROL,
    TobyEngine,
    launch_command,
)
from caissAI.bin.utils import (
    clean_game,
    copy_game,
    get_folder_path,
    read_games_from_file,
)

from .comparaison import (
    apply_default_elo,
    author_nags,
    compare_moves,
    theory_ply,
)
from .rapport import (
    agreement,
    read_errors,
    read_results,
    render_agreement,
    render_gaps,
)

_log = logging.getLogger(__name__)

DEFAULT_ELO: int = 2500

#: Analyse une partie préparée et rend les faits de `process_game(facts_out=...)`.
Analyser = Callable[[Game], list[dict[str, Any]]]


@beartype
def _write_atomic(path: Path, text: str) -> None:
    """Écrit `text` dans `path` sans jamais laisser un fichier tronqué."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as tmp:
        tmp.write(text)
    os.replace(tmp_name, path)


@beartype
def reference_games(reference: Path) -> list[tuple[str, Game]]:
    """Parties d'un PGN ou de tous les PGN d'un dossier, avec leur identifiant.

    Args:
        reference: Fichier PGN ou dossier de fichiers `.pgn`.

    Returns:
        `[(identifiant, partie)]` ; l'identifiant est `<fichier>-<rang>`.
    """
    files = sorted(reference.glob("*.pgn")) if reference.is_dir() else [reference]
    return [
        (f"{re.sub(r'[^\w-]+', '_', path.stem)}-{rank:04d}", game)
        for path in files
        for rank, game in enumerate(read_games_from_file(path), start=1)
    ]


@beartype
def run_game(
    game_id: str,
    game: Game,
    output: Path,
    elo_default: int,
    config_path: Path,
    analyser: Analyser,
) -> None:
    """Compare une partie et écrit ses fichiers, sauf si elle est déjà faite.

    Args:
        game_id: Identifiant de la partie.
        game: Partie de référence.
        output: Dossier de sortie du banc.
        elo_default: Elo de repli pour Toby.
        config_path: Dossier `config/` de caissAI.
        analyser: Analyse de la partie par `process_game`.
    """
    stem = output / "parties" / game_id
    if stem.with_suffix(".json").exists():
        return
    stem.with_suffix(".erreur").unlink(missing_ok=True)
    try:
        author = author_nags(game)
        theory = theory_ply(game, config_path)
        prepared = clean_game(copy_game(game))
        replaced = apply_default_elo(prepared, elo_default)
        records = compare_moves(game_id, author, analyser(prepared), theory)
    except Exception as exc:
        _log.warning("Partie %s ignorée : %s", game_id, exc)
        _write_atomic(stem.with_suffix(".erreur"), f"{type(exc).__name__}: {exc}")
        return
    _write_atomic(
        stem.with_suffix(".jsonl"),
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
    )
    meta = {
        "partie": game_id,
        "blancs": game.headers.get("White", "?"),
        "noirs": game.headers.get("Black", "?"),
        "elo_defaut": replaced,
        "demi_coup_theorie": theory,
    }
    _write_atomic(stem.with_suffix(".json"), json.dumps(meta, ensure_ascii=False))


@beartype
def run_bench(
    reference: Path,
    output: Path,
    elo_default: int,
    config_path: Path,
    analyser: Analyser,
) -> None:
    """Compare toutes les parties de la référence, puis écrit les rapports.

    Args:
        reference: Fichier PGN ou dossier de PGN de référence.
        output: Dossier de sortie (hors dépôt).
        elo_default: Elo de repli pour les parties sans Elo.
        config_path: Dossier `config/` de caissAI.
        analyser: Analyse d'une partie par `process_game`.
    """
    for game_id, game in reference_games(reference):
        run_game(game_id, game, output, elo_default, config_path, analyser)
        print(f"{game_id} : fait")
    games, moves = read_results(output)
    report = agreement(games, moves, read_errors(output), elo_default)
    _write_atomic(
        output / "accord.json", json.dumps(report, ensure_ascii=False, indent=2)
    )
    _write_atomic(output / "accord.md", render_agreement(report))
    _write_atomic(output / "ecarts.md", render_gaps(moves))


def main() -> None:  # pragma: no cover  # plancher: lance les moteurs réels
    """Point d'entrée de `caissAI-banc`."""
    load_dotenv(find_dotenv(usecwd=True))
    parser = argparse.ArgumentParser(
        prog="caissAI-banc",
        description="Compare les NAGs de caissAI à ceux d'un annotateur.",
    )
    parser.add_argument("--reference", required=True, help="PGN ou dossier de PGN.")
    parser.add_argument("--sortie", required=True, help="Dossier de sortie.")
    parser.add_argument(
        "--elo-defaut",
        type=int,
        default=DEFAULT_ELO,
        help=f"Elo de Toby pour une partie sans Elo (défaut : {DEFAULT_ELO}).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    stockfish = os.environ.get("STOCKFISH_PATH", "")
    toby_path = os.environ.get("CAISSAI_TOBY_PATH", "")
    if not stockfish or not toby_path:
        parser.error("STOCKFISH_PATH et CAISSAI_TOBY_PATH sont requis.")
    launch_command(toby_path)
    engine_path = Path(stockfish)
    workers = int((psutil.cpu_count(logical=True) or 2) / 2)
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY") or "sans-objet")
    config_path = get_folder_path("config")
    cache = open_engine_cache(False)
    with TobyEngine.launch(
        toby_path,
        os.environ.get("CAISSAI_RATING_SOURCE", DEFAULT_RATING_SOURCE),
        os.environ.get("CAISSAI_TIME_CONTROL", DEFAULT_TIME_CONTROL),
        cache,
    ) as toby:

        def analyser(game: Game) -> list[dict[str, Any]]:
            facts: list[dict[str, Any]] = []
            process_game(
                game,
                config_path,
                engine_path,
                toby,
                workers,
                client,
                False,
                facts_out=facts,
                engine_cache=cache,
            )
            return facts

        run_bench(
            Path(args.reference),
            Path(args.sortie),
            args.elo_defaut,
            config_path,
            analyser,
        )


if __name__ == "__main__":
    main()
