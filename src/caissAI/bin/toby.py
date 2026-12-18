"""Pilote de Toby (https://toby.tribychess.org), moteur UCI de coups humains.

Toby prédit les coups d'un joueur pour les classements des deux camps, leur
source de classement et la cadence. Il est lancé comme Stockfish, en processus
séparé : aucun code de Toby n'entre dans caissAI (Toby est sous AGPL v3).
"""

import re
import shlex
import shutil
from collections.abc import Iterable
from pathlib import Path
from types import TracebackType

import chess.engine
from beartype import beartype
from chess import WHITE, Board

from .engine_cache import EngineCache, count, engine_identity, memoized

DEFAULT_RATING_SOURCE: str = "FIDE"
DEFAULT_TIME_CONTROL: str = "Classical"

#: Délai (secondes) accordé à Toby pour répondre à une commande : il charge son
#: réseau en une dizaine de secondes avant le premier `readyok`, au-delà des
#: 10 s par défaut de python-chess.
ENGINE_TIMEOUT_SECONDS: float = 120.0

#: `N` est la probabilité de Toby en cent-millièmes.
PROBABILITY_SCALE: int = 100_000

#: Durée estimée (base + 40 × incrément, en secondes) à partir de laquelle une
#: cadence est dite cadence longue ou rapide (seuils de Lichess).
CLASSICAL_MIN_SECONDS: int = 1500
RAPID_MIN_SECONDS: int = 480

_MOVE_LINE = re.compile(r"^([a-h][1-8][a-h][1-8][qrbn]?)\s+\(\s*\d+\s*\)\s+N:\s*(\d+)")
_TIME_CONTROL = re.compile(r"(\d+)(?:\+(\d+))?")


@beartype
def read_distribution(lines: Iterable[str]) -> dict[str, float]:
    """Lit la distribution finale de Toby dans ses lignes ``info string``.

    Toby émet plusieurs blocs par position (un bloc provisoire, puis le bloc
    final), chacun terminé par une ligne ``node``. Seul le **dernier** bloc
    est retenu. Un coup absent du bloc (moins de 0,1 %) n'y figure pas.

    Args:
        lines: Lignes ``info string`` (affichage ``Nibbler``), dans l'ordre.

    Returns:
        ``{coup UCI: probabilité}``, du plus au moins probable. Vide si Toby
        n'a rendu aucun bloc complet.

    Examples:
        >>> read_distribution(
        ...     [
        ...         "d2d3  (1   ) N:   42243 (+ 0) (P: 42.24%) (WL:  0.0)",
        ...         "node  (  1) N:  100000 (+ 0) (P:  0.00%) (WL:  0.1592)",
        ...         "d2d3  (1   ) N:   42360 (+ 0) (P: 42.24%) (WL:  0.1709)",
        ...         "c2c3  (2   ) N:     861 (+ 0) (P:  1.01%) (WL:  0.1513)",
        ...         "node  (  1) N:  100000 (+ 0) (P:  0.00%) (WL:  0.1852)",
        ...     ]
        ... )
        {'d2d3': 0.4236, 'c2c3': 0.00861}
    """
    block: dict[str, float] = {}
    last: dict[str, float] = {}
    for line in lines:
        if line.startswith("node"):
            last, block = block, {}
        elif match := _MOVE_LINE.match(line):
            block[match.group(1)] = int(match.group(2)) / PROBABILITY_SCALE
    return dict(sorted(last.items(), key=lambda item: item[1], reverse=True))


@beartype
def time_control_from_header(value: str | None) -> str | None:
    """Convertit l'en-tête PGN ``TimeControl`` en cadence de Toby.

    Seuls les formats ``base`` et ``base+incrément`` (en secondes) sont lus.

    Args:
        value: Valeur de l'en-tête ``TimeControl``, ou None.

    Returns:
        ``Classical``, ``Rapid`` ou ``Blitz`` ; None si l'en-tête est absent
        ou illisible.

    Examples:
        >>> time_control_from_header("3000+10")
        'Classical'
        >>> time_control_from_header("600+5")
        'Rapid'
        >>> time_control_from_header("180+2")
        'Blitz'
        >>> time_control_from_header("-") is None
        True
    """
    match = _TIME_CONTROL.fullmatch((value or "").strip())
    if match is None:
        return None
    estimated = int(match.group(1)) + 40 * int(match.group(2) or 0)
    if estimated >= CLASSICAL_MIN_SECONDS:
        return "Classical"
    if estimated >= RAPID_MIN_SECONDS:
        return "Rapid"
    return "Blitz"


@beartype
def launch_command(value: str) -> list[str]:
    """Transforme ``CAISSAI_TOBY_PATH`` en commande de lancement.

    Args:
        value: Chemin de l'exécutable de Toby, ou commande de lancement.

    Returns:
        La commande à passer à ``popen_uci``.

    Raises:
        FileNotFoundError: Si ni le chemin ni le premier mot de la commande
            ne désignent un exécutable.

    Examples:
        >>> launch_command("/bin/sh")
        ['/bin/sh']
    """
    path = Path(value).expanduser()
    if path.exists():
        return [str(path)]
    command = shlex.split(value)
    if not command or shutil.which(command[0]) is None:
        raise FileNotFoundError(f"Toby introuvable : {value}")
    return command


class TobyEngine:
    """Toby ouvert comme moteur UCI, réutilisé d'une position à l'autre.

    Attributes:
        time_control: Cadence par défaut, quand le PGN n'en donne pas.
        cache: Cache disque des distributions, ou None pour l'ignorer.
    """

    @beartype
    def __init__(
        self,
        engine: chess.engine.SimpleEngine,
        rating_source: str = DEFAULT_RATING_SOURCE,
        time_control: str = DEFAULT_TIME_CONTROL,
        cache: EngineCache | None = None,
    ) -> None:
        """Fixe l'affichage de Toby et la source de classement.

        Args:
            engine: Moteur UCI déjà ouvert.
            rating_source: ``Rating Source`` (``FIDE``, ``Lichess Blitz``…).
            time_control: ``Time Control`` par défaut.
            cache: Cache disque des distributions, ou None.
        """
        self._engine = engine
        self._rating_source = rating_source
        self.time_control = time_control
        self.cache = cache
        engine.configure({"Display": "Nibbler", "Rating Source": rating_source})

    @classmethod
    @beartype
    def launch(
        cls,
        command: str,
        rating_source: str = DEFAULT_RATING_SOURCE,
        time_control: str = DEFAULT_TIME_CONTROL,
        cache: EngineCache | None = None,
    ) -> "TobyEngine":
        """Lance Toby.

        Args:
            command: Chemin de l'exécutable ou commande de lancement.
            rating_source: ``Rating Source``.
            time_control: ``Time Control`` par défaut.
            cache: Cache disque des distributions, ou None.

        Returns:
            Le moteur prêt à répondre.
        """
        engine = chess.engine.SimpleEngine.popen_uci(
            launch_command(command), timeout=ENGINE_TIMEOUT_SECONDS
        )
        return cls(engine, rating_source, time_control, cache)

    @beartype
    def move_probs(
        self,
        board: Board,
        player_elo: int,
        opponent_elo: int,
        header_time_control: str | None = None,
    ) -> dict[str, float]:
        """Probabilité de chaque coup du joueur au trait.

        Args:
            board: Position, avec le joueur au trait.
            player_elo: Classement du joueur au trait.
            opponent_elo: Classement de l'adversaire.
            header_time_control: En-tête PGN ``TimeControl`` ; s'il est
                illisible, la cadence par défaut s'applique.

        Returns:
            ``{coup UCI: probabilité}``, du plus au moins probable ; un coup
            absent a une probabilité nulle.
        """
        white, black = (
            (player_elo, opponent_elo)
            if board.turn == WHITE
            else (opponent_elo, player_elo)
        )
        options: dict[str, int | str] = {
            "White Rating": white,
            "Black Rating": black,
            "Time Control": time_control_from_header(header_time_control)
            or self.time_control,
        }
        key = {
            "fen": board.fen(),
            "blancs": white,
            "noirs": black,
            "source": self._rating_source,
            "cadence": options["Time Control"],
            "moteur": engine_identity(self._engine) if self.cache is not None else "",
        }
        return memoized(
            self.cache,
            "toby",
            key,
            lambda: self._analyse(board, options),
            (dict, dict),
        )

    def _analyse(self, board: Board, options: dict[str, int | str]) -> dict[str, float]:
        """Interroge Toby sur la position."""
        count("toby")
        self._engine.configure(options)
        lines: list[str] = []
        # Une limite d'un nœud suffit : Toby rend alors son bloc final, alors
        # qu'une limite de temps le couperait au bloc provisoire.
        with self._engine.analysis(
            board, chess.engine.Limit(nodes=1), multipv=500
        ) as analysis:
            for info in analysis:
                if "string" in info:
                    lines.append(info["string"])
        return read_distribution(lines)

    def close(self) -> None:
        """Ferme Toby."""
        self._engine.quit()

    def __enter__(self) -> "TobyEngine":
        """Entre dans le contexte.

        Returns:
            Le moteur lui-même.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Ferme Toby en sortie de contexte.

        Args:
            exc_type: Type de l'exception éventuelle.
            exc: Exception éventuelle.
            traceback: Trace de l'exception éventuelle.
        """
        self.close()
