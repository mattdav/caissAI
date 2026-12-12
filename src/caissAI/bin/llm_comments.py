"""Commentaires qualitatifs : un appel LLM par partie, vérifié et mis en cache.

Le LLM rédige à partir des dossiers de faits (`moments.build_moments`) ; il ne
calcule rien. Sa réponse est vérifiée localement avant d'être posée dans le PGN.
"""

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.pgn
from beartype import beartype
from openai import OpenAI

_log = logging.getLogger(__name__)

# À incrémenter à chaque changement du prompt ou du schéma : invalide le cache.
PROMPT_VERSION: str = "5"
REFERENCE_FILE: str = "commentaire_reference.txt"
THEMES: tuple[str, ...] = (
    "pion-isole",
    "echange",
    "cases-faibles",
    "developpement",
    "calcul",
    "structure",
    "espace",
    "activite-des-pieces",
    "securite-du-roi",
    "initiative",
)
# Écart toléré entre une évaluation citée et celles du dossier (en pions).
EVAL_TOLERANCE: float = 0.05
# Bornes de citation d'un commentaire : lignes citées, demi-coups par ligne (CAI-008).
LINES_MAX: int = 2
LINE_PLIES_MAX: int = 6
IDEE_CLE_MAX_WORDS: int = 12
DEEP_COMMENTS_ENV: str = "CAISSAI_DEEP_COMMENTS"
DEEP_COMMENTS_DEFAULT: int = 4
BATCH_POLL_ENV: str = "CAISSAI_BATCH_POLL_SECONDS"
BATCH_POLL_DEFAULT: float = 60.0
_BATCH_DONE = {"completed", "failed", "expired", "cancelled"}

OUTPUT_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "name": "commentaires_partie",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["moments", "resume"],
        "properties": {
            "moments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["ply", "commentaire", "idee_cle", "theme"],
                    "properties": {
                        "ply": {"type": "integer"},
                        "commentaire": {"type": "string"},
                        "idee_cle": {"type": "string"},
                        "theme": {"type": "string", "enum": list(THEMES)},
                    },
                },
            },
            "resume": {"type": "string"},
        },
    },
}

_MARKER = "Dossiers de faits des moments à commenter :\n"
_TO_FRENCH = str.maketrans("KQRBN", "RDTFC")
_TO_ENGLISH = str.maketrans("RDTFC", "KQRBN")
_SAN = r"(?:O-O(?:-O)?|[RDTFC]?[a-h]?[1-8]?x?[a-h][1-8](?:=[DTFC])?)[+#]?[!?]*(?!\w)"
_MARK = r"\d{1,3}(?:\.\.\.|…|\.)"
_SEQUENCE = re.compile(rf"{_MARK}{_SAN}(?:\s+(?:{_MARK})?{_SAN})*")
_EVALUATION = re.compile(r"(?<![\w.,])[+\-−–]\d+(?:[.,]\d+)?(?![\w.,]*\d)(?!\s*%)")

_STYLE = """Rôle : coach d'échecs. Commenter en français quelques moments clés d'une \
partie. Formulation neutre : « les Blancs » et « les Noirs », jamais de seconde \
personne.

Tout ce qui se calcule l'a été avant (Stockfish, python-chess, Maia) et figure dans \
le dossier de faits de chaque moment. Rédiger à partir de ces faits, sans rien \
calculer.

Pour chaque moment sans `question`, 80 à 180 mots, dans cet ordre :
1. une question directrice tirée de la structure (le coup aide-t-il ou gêne-t-il \
le plan ?), jamais un simple chiffre ;
2. ce que demandait la position ;
3. ce que le coup change, en pièces et en cases (pions, défenseurs, cases de retraite, \
cases trouées) ;
4. au plus une ligne citée, après l'argument qu'elle prouve ;
5. une nuance honnête si l'écart est faible : « plus simple » ne veut pas dire \
« bien meilleur ».
Si le dossier contient une `question`, le joueur l'a posée sur ce coup : le \
commentaire y répond explicitement, en 150 à 300 mots. Il dit d'abord, dans \
l'absolu, ce que demandait la position ; puis il répond une à une aux hypothèses \
du joueur contenues dans `texte`, et dit clairement quand elles sont fausses. Chaque \
hypothèse est confirmée ou infirmée par au moins un fait concret du dossier : \
stratégique (pièce et case, structure de pions, case clé et son contrôle, activité \
des pièces, espace) ou tactique (menace, ligne moteur citée avec son évaluation). \
Pas de formule générale (« simplifie la position », « reste solide ») sans le fait \
qui la justifie. Les `lignes_du_joueur` sont celles que le joueur veut voir \
discutées : les citer (coups du dossier, avec leur numéro de départ) et les juger \
avec leur `stockfish` quand elles éclairent la réponse.
Seule `suite_de_la_partie` décrit la partie jouée (les demi-coups réellement \
joués, à partir du coup du moment inclus). `stockfish`, `ligne_jouee`, \
`coup_naturel` et `menace_si_passe` sont des analyses : ne jamais présenter une \
ligne d'analyse comme la suite de la partie.
Si le dossier contient un `coup_naturel`, expliquer ce qu'il néglige avant de dire ce \
que le meilleur coup fait de plus. Si le dossier contient une `punition`, dire si \
l'adversaire l'a jouée.

L'argument d'abord. Le commentaire explique en mots d'échecs : pièces et cases, \
structure de pions, plans de chaque camp, cases clés, coordination, roi. Une ligne \
ne vient qu'après l'argument, comme preuve, et le commentaire dit ce qu'elle montre. \
Une phrase qui se contente d'annoncer ou de paraphraser une ligne (« les lignes \
illustrent… », « l'autre ligne confirme… ») est interdite. Au plus deux lignes citées \
par commentaire, de six demi-coups au plus chacune : mieux vaut un coup clé (`9…Fh5`) \
qu'une ligne entière. Ne jamais parler du moteur, de Stockfish ni des lignes données : \
le lecteur lit un entraîneur.

Règles strictes, vérifiées ensuite par un programme :
- Les coups du dossier sont en notation française (R roi, D dame, T tour, F fou, \
C cavalier). Écris-les tels quels.
- Une ligne citée est une suite de coups du dossier, écrite avec ses numéros collés \
au coup : `11.O-O Fe6 12.Tfd1`, `10…b6`. Ne cite jamais un coup, une ligne ou une \
évaluation absents du dossier. Une pièce ou une case seule (`le Fc5`, `d4`) est libre.
- Une évaluation citée est en pions, avec son signe et une virgule décimale \
(`+0,91`), et figure dans le dossier. Pas de pourcentage.
- `idee_cle` : 12 mots au plus. `theme` : un seul, dans la liste fermée.
- `resume` : trois phrases (moments clés ; blancs : réussites, erreurs, à améliorer ; \
noirs : idem), sans coup ni évaluation chiffrés.
- Un objet de `moments` par moment du dossier, `ply` = son `demi_coup`.

Thèmes autorisés : {themes}.

Exemples de référence : deux réponses à des questions de joueur, validées par un \
entraîneur. Elles montrent le niveau d'argumentation attendu (chaque affirmation \
appuyée sur une pièce, une case, une structure ou une ligne) ; ne pas en reprendre \
le contenu.
{reference}
"""


@dataclass
class PendingGame:
    """Requête Batch d'une partie, en attente de sa réponse."""

    #: Identifiant de la requête dans le lot.
    custom_id: str
    #: Corps de la requête `responses.create`.
    body: dict[str, Any]
    #: Dossiers de faits des moments, pour la vérification.
    dossiers: list[dict[str, Any]]
    #: Fichier de cache de la partie, ou None.
    cache_path: Path | None
    #: Modèle et dossier `config/`, pour relancer une question rejetée.
    model: str = ""
    config_path: Path | None = None


def _norm(san: str) -> str:
    """SAN anglais ou français sans suffixe, en notation française."""
    return san.translate(_TO_FRENCH).rstrip("+#!?")


# Clés du dossier portant des coups en SAN (voir `moments._dossier`).
_SAN_KEYS = {
    "coup",
    "coup_joue",
    "coups",
    "derniers_coups",
    "suite_de_la_partie",
    "pv",
    "ligne_de_refutation",
}


def _french(value: Any, key: str = "") -> Any:
    """Copie de `value` où les SAN du dossier passent en notation française."""
    if isinstance(value, dict):
        return {k: _french(item, k) for k, item in value.items()}
    if key in _SAN_KEYS and isinstance(value, str):
        return value.translate(_TO_FRENCH)
    if isinstance(value, list):
        return [_french(item, key) for item in value]
    return value


@beartype
def resolve_deep_comments(cli_value: int | None = None) -> int:
    """Résout le nombre de moments commentés : CLI > `CAISSAI_DEEP_COMMENTS` > 4.

    Args:
        cli_value: Valeur de `--deep-comments`, ou None.

    Returns:
        Nombre de moments (`0` : comportement historique).

    Raises:
        ValueError: Si la valeur n'est pas un entier positif ou nul.

    Examples:
        >>> resolve_deep_comments(2)
        2
        >>> resolve_deep_comments()
        4
    """
    raw = cli_value if cli_value is not None else os.environ.get(DEEP_COMMENTS_ENV)
    if raw is None or raw == "":
        return DEEP_COMMENTS_DEFAULT
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{DEEP_COMMENTS_ENV} doit être un entier : {raw!r}") from None
    if value < 0:
        raise ValueError("Le nombre de moments commentés doit être >= 0.")
    return value


@beartype
def cache_key(pgn: str, k: int, color: bool | None, model: str) -> str:
    """Clé de cache d'une partie.

    Args:
        pgn: PGN de la partie avant analyse.
        k: Nombre de moments demandés.
        color: Camp analysé (`None` pour les deux) : il change les moments.
        model: Modèle OpenAI : un autre modèle donne d'autres commentaires.

    Returns:
        Hachage hexadécimal du PGN, de K, du camp, du modèle et de `PROMPT_VERSION`.
    """
    raw = json.dumps([pgn, k, color, model, PROMPT_VERSION], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@beartype
def load_cache(path: Path | None) -> dict[str, Any] | None:
    """Lit le résultat mis en cache d'une partie.

    Args:
        path: Fichier de cache, ou None.

    Returns:
        Le résultat, ou None s'il n'existe pas ou est illisible.
    """
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


@beartype
def save_cache(path: Path | None, result: dict[str, Any]) -> None:
    """Écrit le résultat vérifié d'une partie.

    Args:
        path: Fichier de cache, ou None (aucun cache).
        result: Résultat de `parse_response`.
    """
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


@beartype
def build_request(
    game: chess.pgn.Game,
    dossiers: list[dict[str, Any]],
    model: str,
    config_path: Path,
    defect: str | None = None,
) -> dict[str, Any]:
    """Construit le corps de la requête : préfixe stable, puis la partie.

    Args:
        game: Partie nettoyée (sans commentaires).
        dossiers: Dossiers de faits des moments (peut être vide : résumé seul).
        model: Modèle OpenAI.
        config_path: Dossier `config/` (exemples de référence).
        defect: Défaut relevé par la vérification sur un commentaire précédent
            (nouvel essai d'un moment questionné), ou None.

    Returns:
        Arguments de `client.responses.create`, aussi le corps d'une requête Batch.
    """
    reference = (config_path / REFERENCE_FILE).read_text(encoding="utf-8").strip()
    instructions = _STYLE.format(themes=", ".join(THEMES), reference=reference)
    retry = (
        "Le commentaire précédent de ce moment a été rejeté par la vérification : "
        f"{defect}. Le reprendre sans ce défaut : ne citer que des lignes et des "
        "évaluations du dossier.\n\n"
        if defect
        else ""
    )
    entree = (
        f"Partie (notation anglaise, pour le résumé) :\n{game}\n\n{retry}"
        f"{_MARKER}"
        + json.dumps([_french(d) for d in dossiers], ensure_ascii=False, indent=1)
    )
    return {
        "model": model,
        "instructions": instructions,
        "input": entree,
        "text": {"format": OUTPUT_FORMAT},
    }


def _lines(dossier: dict[str, Any]) -> list[tuple[chess.Board | None, list[str]]]:
    """Lignes du dossier avec leur position de départ (`None` : non rejouable)."""
    board = chess.Board(dossier["fen"])
    stock = dossier["stockfish"]
    lines: list[tuple[chess.Board | None, list[str]]] = [
        (board, ligne["pv"]) for ligne in stock["lignes"]
    ]
    lines.append((board, stock["ligne_jouee"]["pv"]))
    natural = dossier["coup_naturel"]
    after = board.copy()
    after.push_san(natural["coup"])
    lines.append((board, [natural["coup"], *natural["ligne_de_refutation"]]))
    lines.append((after, natural["ligne_de_refutation"]))
    if dossier.get("menace_si_passe"):
        passed = board.copy()
        passed.push(chess.Move.null())
        lines.append((passed, dossier["menace_si_passe"]["pv"]))
    if dossier.get("punition"):
        after_played = board.copy()
        after_played.push_san(dossier["coup_joue"])
        lines.append((after_played, [dossier["punition"]["coup"]]))
    lines.append((None, dossier["derniers_coups"]))
    lines.append((board, dossier.get("suite_de_la_partie", [])))
    for player_line in dossier.get("question", {}).get("lignes_du_joueur", []):
        start = chess.Board(player_line["fen_depart"])
        moves = player_line["coups"]
        lines.append((start, moves))
        lines.extend(
            (start, [*moves, *ligne["pv"]])
            for ligne in player_line["stockfish"]["lignes"]
        )
    return lines


def _replay(start: chess.Board | None, before: list[str], cited: list[str]) -> bool:
    """Rejoue `before` puis `cited` (notation française) depuis `start`."""
    if start is None:
        return True
    board = start.copy()
    try:
        for san in before:
            board.push_san(san)
        for token in cited:
            board.push_san(token.translate(_TO_ENGLISH))
    except ValueError:
        return False
    return True


def _line_is_known(cited: list[str], dossier: dict[str, Any]) -> bool:
    """Vrai si `cited` est une suite de coups d'une ligne du dossier, légale."""
    for start, sans in _lines(dossier):
        normed = [_norm(san) for san in sans]
        for i in range(len(normed) - len(cited) + 1):
            if normed[i : i + len(cited)] == cited and _replay(start, sans[:i], cited):
                return True
    return False


def _pawn_evals(value: Any) -> list[float]:
    """Évaluations en pions (`cp` / 100) de tout le dossier."""
    found: list[float] = []
    if isinstance(value, dict):
        if isinstance(value.get("cp"), int):
            found.append(value["cp"] / 100)
        for item in value.values():
            found.extend(_pawn_evals(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_pawn_evals(item))
    return found


def _text_problem(text: str, dossiers: list[dict[str, Any]]) -> str | None:
    """Premier défaut d'un texte : ligne ou évaluation absente des dossiers."""
    for match in _SEQUENCE.finditer(text):
        cited = [
            token.rstrip("+#!?") for token in re.sub(_MARK, " ", match.group()).split()
        ]
        if not any(_line_is_known(cited, d) for d in dossiers):
            return f"ligne absente ou illégale : {match.group()}"
    known = [e for d in dossiers for e in _pawn_evals(d)]
    for match in _EVALUATION.finditer(text):
        value = float(
            match.group().replace(",", ".").replace("−", "-").replace("–", "-")
        )
        if not any(abs(abs(value) - abs(e)) <= EVAL_TOLERANCE for e in known):
            return f"évaluation absente du dossier : {match.group()}"
    return None


def _warn_long_citations(item: dict[str, Any]) -> None:
    """Avertit, sans rejeter, d'un commentaire qui cite trop ou trop long."""
    lines = [
        len(re.sub(_MARK, " ", m.group()).split())
        for m in _SEQUENCE.finditer(str(item.get("commentaire", "")))
    ]
    if len(lines) > LINES_MAX:
        _log.warning(
            "Demi-coup %s : trop de lignes citées (%d)", item.get("ply"), len(lines)
        )
    if any(plies > LINE_PLIES_MAX for plies in lines):
        _log.warning("Demi-coup %s : citation trop longue", item.get("ply"))


def _moment_problem(item: dict[str, Any], dossier: dict[str, Any]) -> str | None:
    """Premier défaut d'un commentaire de moment, ou None s'il est valide."""
    if not item.get("commentaire"):
        return "commentaire vide"
    text = f"{item['commentaire']} {item.get('idee_cle', '')}"
    return _text_problem(text, [dossier])


def _drop_form_defects(item: dict[str, Any]) -> dict[str, Any]:
    """Copie de `item` sans `idee_cle` trop longue ni `theme` hors liste."""
    kept = dict(item)
    if len(str(kept.get("idee_cle", "")).split()) > IDEE_CLE_MAX_WORDS:
        _log.warning("Demi-coup %s : idée clé trop longue, ignorée", kept.get("ply"))
        kept.pop("idee_cle")
    if "theme" in kept and kept["theme"] not in THEMES:
        _log.warning("Demi-coup %s : thème hors liste, ignoré", kept.get("ply"))
        kept.pop("theme")
    return kept


@beartype
def parse_response(text: str, dossiers: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Vérifie la réponse du LLM contre les dossiers de faits.

    Un moment dont une ligne est illégale ou absente du dossier, dont une
    évaluation s'écarte de plus de `EVAL_TOLERANCE`, ou dont le commentaire est
    vide, est rejeté (avertissement) : il garde son commentaire chiffré. Une
    `idee_cle` trop longue ou un `theme` hors liste sont seulement ignorés ; un
    commentaire qui cite plus de `LINES_MAX` lignes, ou une ligne de plus de
    `LINE_PLIES_MAX` demi-coups, est accepté avec un avertissement.

    Args:
        text: Texte JSON de la réponse.
        dossiers: Dossiers de faits envoyés au LLM.

    Returns:
        `{"moments": [...], "resume": str, "rejetes": [...]}` des seuls éléments
        valides (`rejetes` : `{"ply", "defaut"}` des moments rejetés), ou None si
        la réponse est inexploitable.
    """
    try:
        data = json.loads(text)
        items = list(data["moments"])
        resume = str(data["resume"])
    except (ValueError, KeyError, TypeError) as exc:
        _log.warning("Réponse LLM inexploitable : %s", exc)
        return None
    by_ply = {d["demi_coup"]: d for d in dossiers}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for item in items:
        dossier = by_ply.get(item.get("ply") if isinstance(item, dict) else None)
        if dossier is None:
            _log.warning("Commentaire rejeté : demi-coup absent des dossiers")
            continue
        item = _drop_form_defects(item)
        problem = _moment_problem(item, dossier)
        if problem:
            _log.warning(
                "Commentaire du demi-coup %s rejeté : %s", item["ply"], problem
            )
            rejected.append({"ply": item["ply"], "defaut": problem})
            continue
        _warn_long_citations(item)
        best = dossier["stockfish"]["lignes"][0]
        variante = best["pv"] if best["coup"] != dossier["coup_joue"] else None
        accepted.append(
            {
                **item,
                "variante": variante,
            }
        )
    problem = _text_problem(resume, dossiers)
    if problem:
        _log.warning("Résumé rejeté : %s", problem)
        resume = ""
    return {"moments": accepted, "resume": resume, "rejetes": rejected}


@beartype
def missing_moments(
    result: dict[str, Any], dossiers: list[dict[str, Any]]
) -> dict[int, str]:
    """Moments des dossiers sans commentaire accepté, avec le défaut relevé.

    Args:
        result: Résultat de `parse_response`.
        dossiers: Dossiers de faits envoyés au LLM.

    Returns:
        Défaut par demi-coup manquant (rejeté ou absent de la réponse).
    """
    done = {item["ply"] for item in result["moments"]}
    defects = {item["ply"]: item["defaut"] for item in result.get("rejetes", [])}
    return {
        d["demi_coup"]: defects.get(d["demi_coup"], "commentaire absent de la réponse")
        for d in dossiers
        if d["demi_coup"] not in done
    }


def _retry_question(
    client: OpenAI,
    game: chess.pgn.Game,
    dossier: dict[str, Any],
    defect: str,
    model: str,
    config_path: Path,
) -> tuple[dict[str, Any] | None, str]:
    """Second appel pour un seul moment questionné : commentaire accepté et défaut."""
    body = build_request(game, [dossier], model, config_path, defect)
    label = f"nouvel essai du demi-coup {dossier['demi_coup']}"
    retry = parse_response(request_comments(client, body, label), [dossier])
    if retry is None:
        return None, defect
    found = retry["moments"]
    return (found[0] if found else None), missing_moments(retry, [dossier]).get(
        dossier["demi_coup"], defect
    )


@beartype
def complete_result(
    client: OpenAI,
    game: chess.pgn.Game,
    text: str,
    dossiers: list[dict[str, Any]],
    llm: tuple[str, Path, Path | None],
) -> dict[str, Any] | None:
    """Vérifie la réponse, relance une fois chaque question rejetée, met en cache.

    Un moment questionné rejeté ou absent est redemandé seul, avec son défaut.
    S'il échoue encore, il est listé dans `questions_rejetees`. Un résultat où
    un moment manque n'est jamais mis en cache : il serait resservi tel quel.

    Args:
        client: Client OpenAI.
        game: Partie annotée (entrée du nouvel essai).
        text: Texte JSON de la réponse.
        dossiers: Dossiers de faits envoyés au LLM.
        llm: Modèle, dossier `config/` et fichier de cache (ou None).

    Returns:
        Le résultat, ou None si la réponse est inexploitable.
    """
    model, config_path, cache_path = llm
    result = parse_response(text, dossiers)
    if result is None:
        return None
    asked = {d["demi_coup"]: d for d in dossiers if d.get("question")}
    result["questions_rejetees"] = []
    for ply, defect in missing_moments(result, dossiers).items():
        if ply not in asked:
            continue
        item, defect = _retry_question(
            client, game, asked[ply], defect, model, config_path
        )
        if item is not None:
            result["moments"].append(item)
            continue
        _log.warning("Question du demi-coup %s sans réponse : %s", ply, defect)
        result["questions_rejetees"].append({"ply": ply, "defaut": defect})
    if not missing_moments(result, dossiers):
        save_cache(cache_path, result)
    return result


@beartype
def extract_output_text(body: dict[str, Any]) -> str:
    """Texte de sortie d'un corps de réponse de l'API Responses (mode Batch).

    Args:
        body: Corps `response.body` d'une ligne du fichier de résultats.

    Returns:
        Texte concaténé des parties `output_text`.
    """
    return "".join(
        part.get("text", "")
        for item in body.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    )


@beartype
def request_comments(client: OpenAI, body: dict[str, Any], game_label: str = "") -> str:
    """Envoie l'appel unique de la partie.

    Args:
        client: Client OpenAI.
        body: Corps de `build_request`.
        game_label: Libellé de la partie pour le journal.

    Returns:
        Texte JSON de la réponse.
    """
    _log.info("Appel API OpenAI (commentaires qualitatifs) : %s", game_label)
    response = client.responses.create(**body)
    log_usage(response, game_label)
    return str(response.output_text)


@beartype
def log_usage(response: Any, game_label: str) -> None:
    """Journalise les tokens d'une réponse de l'API Responses (`usage`).

    Args:
        response: Réponse du client, ou corps d'une réponse du mode Batch.
        game_label: Libellé de la partie (ou de la requête) pour le journal.
    """
    usage = (
        response.get("usage")
        if isinstance(response, dict)
        else getattr(response, "usage", None)
    )
    if usage is None:
        _log.info("Tokens OpenAI %s : usage absent de la réponse", game_label)
        return

    def field(owner: Any, name: str) -> int:
        value = owner.get(name) if isinstance(owner, dict) else getattr(owner, name, 0)
        return int(value or 0)

    def detail(name: str, sub: str) -> int:
        owner = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, 0)
        return field(owner or {}, sub)

    _log.info(
        "Tokens OpenAI %s : entrée %d (dont %d en cache), "
        "sortie %d (dont %d de raisonnement)",
        game_label,
        field(usage, "input_tokens"),
        detail("input_tokens_details", "cached_tokens"),
        field(usage, "output_tokens"),
        detail("output_tokens_details", "reasoning_tokens"),
    )


@beartype
def apply_comments(game: chess.pgn.Game, result: dict[str, Any]) -> None:
    """Pose les commentaires vérifiés dans la partie annotée.

    Args:
        game: Partie annotée par `df_to_pgn`, modifiée en place.
        result: Résultat de `parse_response`.
    """
    nodes = {node.ply(): node for node in game.mainline()}
    for item in result["moments"]:
        node = nodes.get(item["ply"])
        if node is None or node.parent is None:
            continue
        node.comment = item["commentaire"]
        # Une seule variante : celle que cite le commentaire, pas l'analyse rapide.
        for variation in list(node.parent.variations[1:]):
            node.parent.remove_variation(variation)
        if item.get("variante"):
            board = node.parent.board()
            moves = []
            for san in item["variante"]:
                moves.append(board.push_san(san))
            node.parent.add_line(moves, comment="Meilleure variante.")
    for item in result.get("questions_rejetees", []):
        node = nodes.get(item["ply"])
        if node is not None:
            node.comment = f"Réponse rejetée par la vérification : {item['defaut']}."
    if result["resume"]:
        game.end().comment += f" - {result['resume']}"


@beartype
def batch_line(custom_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Ligne du fichier d'entrée de l'API Batch pour une partie.

    Args:
        custom_id: Identifiant de la requête dans le lot.
        body: Corps de `build_request`.

    Returns:
        Requête au format Batch (`custom_id`, `method`, `url`, `body`).
    """
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": body,
    }


@beartype
def run_batch(client: OpenAI, pendings: list[PendingGame]) -> dict[str, str]:
    """Envoie une requête par partie par l'API Batch et attend les réponses.

    Args:
        client: Client OpenAI.
        pendings: Requêtes en attente, une par partie ; leur `custom_id` est
            numéroté ici pour rester unique dans le lot.

    Returns:
        Texte de réponse par `custom_id` (les requêtes en erreur sont absentes).

    Raises:
        RuntimeError: Si le lot n'aboutit pas.
    """
    for number, pending in enumerate(pendings, 1):
        pending.custom_id = f"partie-{number}"
    payload = "\n".join(
        json.dumps(batch_line(p.custom_id, p.body), ensure_ascii=False)
        for p in pendings
    )
    sent = client.files.create(
        file=("caissai_batch.jsonl", payload.encode("utf-8")), purpose="batch"
    )
    batch = client.batches.create(
        input_file_id=sent.id, endpoint="/v1/responses", completion_window="24h"
    )
    _log.info("Lot OpenAI %s : %d partie(s)", batch.id, len(pendings))
    poll = float(os.environ.get(BATCH_POLL_ENV, BATCH_POLL_DEFAULT))
    while batch.status not in _BATCH_DONE:
        time.sleep(poll)
        batch = client.batches.retrieve(batch.id)
    if batch.status != "completed" or not batch.output_file_id:
        raise RuntimeError(f"Lot OpenAI {batch.id} : statut {batch.status}")
    texts: dict[str, str] = {}
    for line in client.files.content(batch.output_file_id).text.splitlines():
        record = json.loads(line)
        response = record.get("response") or {}
        if response.get("status_code") == 200:
            texts[record["custom_id"]] = extract_output_text(response["body"])
            log_usage(response["body"], record["custom_id"])
        else:
            _log.warning(
                "Requête %s en erreur : %s", record["custom_id"], record.get("error")
            )
    return texts


@beartype
def finish_pending(
    client: OpenAI,
    game: chess.pgn.Game,
    pending: PendingGame,
    text: str | None,
) -> None:
    """Applique la réponse d'un lot à sa partie et la met en cache.

    Une question rejetée est relancée par un appel direct (hors lot).

    Args:
        client: Client OpenAI (nouvel essai des questions rejetées).
        game: Partie annotée, modifiée en place.
        pending: Requête de la partie.
        text: Texte de réponse, ou None si la requête a échoué.
    """
    if text is None or pending.config_path is None:
        return
    result = complete_result(
        client,
        game,
        text,
        pending.dossiers,
        (pending.model, pending.config_path, pending.cache_path),
    )
    if result is not None:
        apply_comments(game, result)
