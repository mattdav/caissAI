"""Cache disque des analyses de Toby et de Stockfish, et compteurs d'appels (CAI-011).

Une entrée par fichier JSON, sous ``<CAISSAI_DATA_DIR>/cache/engines/``. La clé
d'une entrée dit tout ce dont la réponse dépend : position, paramètres de
l'appel et identité du moteur (``id name`` UCI). Le fichier est écrit dans un
fichier temporaire puis renommé : un caissAI interrompu ne laisse jamais de
fichier tronqué relu comme valide.
"""

import hashlib
import json
import logging
import os
import tempfile
import threading
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import chess
import chess.engine
from beartype import beartype

from .paths import resolve_data_dir

_log = logging.getLogger(__name__)

T = TypeVar("T")

_COUNTS: Counter[str] = Counter()
_LOCK = threading.Lock()


@beartype
def count(name: str, number: int = 1) -> None:
    """Ajoute `number` au compteur `name` (sûr entre threads).

    Args:
        name: `toby`, `toby_cache`, `stockfish` ou `stockfish_cache`.
        number: Incrément.
    """
    with _LOCK:
        _COUNTS[name] += number


@beartype
def snapshot() -> dict[str, int]:
    """Valeurs courantes des compteurs d'appels.

    Returns:
        Copie des compteurs ; un compteur jamais incrémenté vaut 0.
    """
    with _LOCK:
        return {
            name: _COUNTS[name]
            for name in ("toby", "toby_cache", "stockfish", "stockfish_cache")
        }


@beartype
def analyse(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    limit: chess.engine.Limit,
    **kwargs: Any,
) -> Any:
    """Analyse une position avec Stockfish en comptant l'appel.

    Args:
        engine: Moteur UCI.
        board: Position à analyser.
        limit: Limite de l'analyse.
        **kwargs: Arguments de `SimpleEngine.analyse` (`multipv`, `root_moves`).

    Returns:
        Le résultat de `SimpleEngine.analyse`.
    """
    count("stockfish")
    return engine.analyse(board, limit, **kwargs)


@beartype
def engine_identity(engine: chess.engine.SimpleEngine) -> str:
    """Identité d'un moteur UCI : son `id name`.

    Args:
        engine: Moteur UCI ouvert.

    Returns:
        Le nom annoncé par le moteur, vide s'il n'en annonce pas.
    """
    return str(engine.id.get("name", ""))


class EngineCache:
    """Cache disque des réponses des moteurs."""

    @beartype
    def __init__(self, root: Path) -> None:
        """Fixe le dossier du cache (créé à la première écriture).

        Args:
            root: Dossier racine du cache.
        """
        self._root = root

    def _path(self, kind: str, key: dict[str, Any]) -> tuple[Path, str]:
        text = json.dumps(key, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return self._root / kind / digest[:2] / f"{digest}.json", text

    @beartype
    def lookup(self, kind: str, key: dict[str, Any]) -> tuple[bool, Any]:
        """Cherche une réponse.

        Args:
            kind: Famille de la réponse (`toby`, `evaluate_position`…).
            key: Clé complète de la réponse.

        Returns:
            `(trouvée, valeur)`. Un fichier illisible ou d'une autre clé est
            un défaut de cache.
        """
        path, text = self._path(kind, key)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False, None
        if not isinstance(entry, dict) or entry.get("cle") != text:
            return False, None
        return True, entry.get("valeur")

    @beartype
    def store(self, kind: str, key: dict[str, Any], value: Any) -> None:
        """Écrit une réponse, de façon atomique.

        Args:
            kind: Famille de la réponse.
            key: Clé complète de la réponse.
            value: Valeur sérialisable en JSON.
        """
        path, text = self._path(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"cle": text, "valeur": value}, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                tmp.write(payload)
            os.replace(tmp_name, path)
        except OSError as exc:
            _log.warning("Cache des moteurs non écrit (%s) : %s", path.name, exc)
            Path(tmp_name).unlink(missing_ok=True)


@beartype
def memoized(
    cache: EngineCache | None,
    kind: str,
    key: dict[str, Any],
    compute: Callable[[], T],
    codec: tuple[Callable[[T], Any], Callable[[Any], T]] | None = None,
) -> T:
    """Rend la réponse en cache, ou la calcule et l'écrit.

    Sans cache (`--no-engine-cache`), ni lecture ni écriture.

    Args:
        cache: Cache, ou None pour l'ignorer.
        kind: Famille de la réponse ; `toby` ou une analyse Stockfish.
        key: Clé complète de la réponse.
        compute: Calcul de la réponse, appelé sur un défaut de cache.
        codec: `(encode, decode)` entre la réponse et sa forme JSON.

    Returns:
        La réponse.
    """
    if cache is None:
        return compute()
    encode, decode = codec or (lambda value: value, lambda value: value)
    found, stored = cache.lookup(kind, key)
    if found:
        count("toby_cache" if kind == "toby" else "stockfish_cache")
        return decode(stored)
    result = compute()
    cache.store(kind, key, encode(result))
    return result


@beartype
def open_engine_cache(disabled: bool) -> EngineCache | None:
    """Ouvre le cache des moteurs, sauf avec `--no-engine-cache`.

    Args:
        disabled: True avec `--no-engine-cache`.

    Returns:
        Le cache sous `<CAISSAI_DATA_DIR>/cache/engines/`, ou None.
    """
    if disabled:
        return None
    return EngineCache(resolve_data_dir() / "cache" / "engines")
