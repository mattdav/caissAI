"""Durée de chaque étape du traitement d'une partie, journalisée (CAI-011)."""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

from beartype import beartype

from .engine_cache import snapshot

_log = logging.getLogger(__name__)


class GameTimer:
    """Chronomètre les étapes d'une partie et en journalise la synthèse."""

    @beartype
    def __init__(self, label: str) -> None:
        """Démarre le chronomètre de la partie.

        Args:
            label: Libellé de la partie dans le journal.
        """
        self._label = label
        self._start = time.perf_counter()
        self._first = snapshot()
        self._steps: dict[str, float] = {}

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        """Journalise la durée et les appels aux moteurs d'une étape.

        Args:
            name: Nom de l'étape.

        Yields:
            Rien : le corps du `with` est l'étape.
        """
        before, start = snapshot(), time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self._steps[name] = self._steps.get(name, 0.0) + elapsed
            _log.info(
                "Partie %s, étape %s : %.1f s (%s)",
                self._label,
                name,
                elapsed,
                _calls(before),
            )

    def summary(self) -> None:
        """Journalise la synthèse de la partie."""
        steps = ", ".join(f"{name} {s:.1f} s" for name, s in self._steps.items())
        _log.info(
            "Partie %s, synthèse : %.1f s (%s) (%s)",
            self._label,
            time.perf_counter() - self._start,
            steps,
            _calls(self._first),
        )


def _calls(before: dict[str, int]) -> str:
    """Appels aux moteurs depuis le relevé `before`."""
    now = snapshot()
    delta = {name: now[name] - before[name] for name in now}
    return (
        f"Toby {delta['toby']} appels, {delta['toby_cache']} en cache ; "
        f"Stockfish {delta['stockfish']} analyses, {delta['stockfish_cache']} en cache"
    )
