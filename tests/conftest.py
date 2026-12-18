"""File to define fixtures to be used by the tests."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, cast

import chess
import chess.engine
import pytest

from caissAI.bin.toby import TobyEngine

_PATH_ENV_VARS = (
    "CAISSAI_PGN",
    "CAISSAI_DATA_DIR",
    "CAISSAI_LOG_DIR",
    "CAISSAI_OPENAI_MODEL",
    "CAISSAI_TOBY_PATH",
    "CAISSAI_RATING_SOURCE",
    "CAISSAI_TIME_CONTROL",
    "OPENAI_MODEL",
    "LOCALAPPDATA",
)


@pytest.fixture(autouse=True)
def clean_path_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralise les variables de chemin héritées de l'environnement.

    Sans cela, un poste de développement où ces variables sont définies
    (via ``.env`` chargé dans le shell, ou l'environnement système) ferait
    passer ou échouer les tests selon la machine.
    """
    for var in _PATH_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# Moteur UCI simulé : Toby n'a pas besoin d'être installé pour les tests.
# ---------------------------------------------------------------------------


def toby_lines(distribution: dict[str, float]) -> list[str]:
    """Lignes ``info string`` d'une position, au format de Toby 2.0.

    Un bloc provisoire (probabilités moitié moindres sur le premier coup) puis
    le bloc final, chacun terminé par la ligne ``node``.

    Args:
        distribution: ``{coup UCI: probabilité}`` du bloc final.

    Returns:
        Les lignes, dans l'ordre d'émission.
    """

    def block(probs: dict[str, float]) -> list[str]:
        ranked = sorted(probs.items(), key=lambda item: item[1])
        lines = [
            f"{uci}  ({len(ranked) - i:<4}) N: {round(p * 100000):>7} (+ 0) "
            f"(P: {p * 100:5.2f}%) (WL:  0.15130) (D: 0.182)"
            for i, (uci, p) in enumerate(ranked)
        ]
        return [*lines, "node  (  1) N:  100000 (+ 0) (P:  0.00%) (WL:  0.18517)"]

    provisional = {uci: p / 2 for uci, p in distribution.items()}
    return [*block(provisional), "Toby (provisional): ...", *block(distribution)]


class _FakeAnalysis:
    """Résultat d'analyse simulé : un contexte itérable sur des ``info``."""

    def __init__(self, infos: list[dict[str, Any]]) -> None:
        self._infos = infos

    def __enter__(self) -> "_FakeAnalysis":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._infos)


class FakeTobyUci(chess.engine.SimpleEngine):
    """Moteur UCI simulé qui rejoue la sortie de Toby.

    Sous-classe de ``SimpleEngine`` (beartype l'exige) sans en appeler le
    constructeur : aucun processus n'est lancé.

    Attributes:
        set_options: Dernières valeurs passées à ``configure``.
        calls: ``(fen, options)`` de chaque position analysée.
    """

    def __init__(
        self,
        distribution: dict[str, float] | None = None,
        lines: list[str] | None = None,
    ) -> None:
        self._distribution = distribution
        self._lines = lines
        self.set_options: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    @property
    def id(self) -> dict[str, str]:
        """Identité annoncée par le moteur simulé."""
        return {"name": "Toby test"}

    def configure(self, options: Mapping[str, str | int | bool | None]) -> None:
        """Mémorise les options, comme le moteur."""
        self.set_options.update(options)

    def analysis(
        self,
        board: chess.Board,
        limit: chess.engine.Limit | None = None,
        *,
        multipv: int | None = None,
        game: object = None,
        info: chess.engine.Info = chess.engine.INFO_ALL,
        root_moves: Iterable[chess.Move] | None = None,
        options: Mapping[str, str | int | bool | None] | None = None,
    ) -> chess.engine.SimpleAnalysisResult:
        """Rend les ``info string`` : ``lines``, sinon la distribution donnée.

        Sans distribution, tous les coups légaux sont équiprobables.
        """
        self.calls.append((board.fen(), dict(self.set_options)))
        distribution = self._distribution
        if distribution is None:
            moves = [move.uci() for move in board.legal_moves]
            distribution = {uci: 1 / len(moves) for uci in moves}
        lines = self._lines if self._lines is not None else toby_lines(distribution)
        return cast(
            chess.engine.SimpleAnalysisResult,
            _FakeAnalysis([{"string": line} for line in lines]),
        )

    def quit(self) -> None:
        """Ferme le moteur simulé."""


def make_fake_toby(
    distribution: dict[str, float] | None = None,
    lines: list[str] | None = None,
    **kwargs: Any,
) -> tuple[TobyEngine, FakeTobyUci]:
    """Toby au-dessus d'un moteur UCI simulé.

    Args:
        distribution: Distribution finale rendue pour toute position.
        lines: Lignes brutes à rejouer, à la place de ``distribution``.
        **kwargs: ``rating_source`` et ``time_control`` de ``TobyEngine``.

    Returns:
        Le ``TobyEngine`` et le moteur simulé, pour inspecter ses appels.
    """
    fake = FakeTobyUci(distribution, lines)
    return TobyEngine(fake, **kwargs), fake
