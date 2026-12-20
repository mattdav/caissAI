"""Revue en aveugle des commentaires de caissAI face à ceux d'un annotateur (CAI-013).

`caissAI-revue` écrit `feuille.md` (deux commentaires anonymes A et B par moment, dans
un ordre tiré au sort, et la grille à remplir) et `cle.json` (qui est A et B) ;
`caissAI-revue --scores` lit la feuille remplie et écrit `scores.md`. Aucun appel LLM :
le PGN de caissAI est produit à part. La feuille et la clé restent hors dépôt.
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from beartype import beartype
from chess.pgn import Game, GameNode

from caissAI.bin.utils import get_folder_path, read_games_from_file

from .__main__ import reference_games
from .comparaison import _notation, move_nag, theory_ply

#: Critères de la grille, notés 0, 1 ou 2 (SPEC-003, CAI-013).
CRITERES: tuple[str, ...] = ("Idée", "Plan", "Alternative", "Leçon", "Sans récitation")
MOMENTS_DEFAUT: int = 12
_SOURCES = ("annotateur", "caissai")
_COMMANDES = re.compile(r"\[%[^\]]*\]|\$\d+")
# Symbole de NAG collé à un coup (`Nf3!?`) : la ponctuation d'une phrase reste.
_SYMBOLE_COUP = re.compile(
    r"(?<=[a-h1-8NBRQKO+#=])(?:!!|\?\?|!\?|\?!|!|\?)(?=\s|$|[.,;:)])"
)
_MOTEUR = re.compile(
    r"ca[iï]ss\s?ai|stockfish|toby|maia|moteur|engine|fritz|komodo|leela|lc0|houdini",
    re.IGNORECASE,
)
_SEPARATEUR = " — "
_MOMENT = re.compile(r"^## Moment (\d+)\s*$")
_COTE = re.compile(r"^### Commentaire ([AB])\s*$")
_NOTE = re.compile(r"^- (" + "|".join(CRITERES) + r") :[ \t]*(\S*)\s*$")


@beartype
def clean_comment(text: str) -> str:
    """Commentaire sur une ligne, sans commande PGN ni symbole de NAG collé à un coup.

    Args:
        text: Commentaire brut d'un nœud.

    Returns:
        Le texte nettoyé, vide s'il ne reste rien.

    Examples:
        >>> clean_comment("[%eval 0.3] Après Nf3!?  le plan\\nest clair. $1")
        'Après Nf3 le plan est clair.'
    """
    text = _SYMBOLE_COUP.sub("", _COMMANDES.sub("", text))
    return " ".join(text.split())


@beartype
def _game_key(game: Game) -> tuple[str, ...]:
    """Identité d'une partie d'un PGN à l'autre : ses en-têtes de rencontre."""
    return tuple(
        game.headers.get(name, "?")
        for name in ("Event", "White", "Black", "Date", "Round")
    )


@beartype
def _caissai_comment(own: str, reference: str) -> str:
    """Commentaire de caissAI seul : retire celui de l'annotateur s'il le précède."""
    own, reference = own.strip(), reference.strip()
    if reference and own.startswith(reference + _SEPARATEUR):
        return own[len(reference) + len(_SEPARATEUR) :]
    return own


@beartype
def _nodes(game: Game) -> dict[int, GameNode]:
    """Nœuds de la ligne principale par demi-coup."""
    return {node.ply(): node for node in game.mainline()}


@beartype
def common_moments(
    game_id: str, reference: Game, caissai: Game, theory: int
) -> list[dict[str, Any]]:
    """Coups de la ligne principale, hors théorie, commentés des deux côtés.

    Un moment dont un commentaire cite un moteur, caissAI ou l'annotateur est écarté :
    il trahirait sa provenance. Les variantes ne comptent pas.

    Args:
        game_id: Identifiant de la partie.
        reference: Partie de l'annotateur.
        caissai: Même partie, produite par caissAI.
        theory: Dernier demi-coup de théorie (voir `theory_ply`).

    Returns:
        Un dictionnaire par moment : `partie`, `demi_coup`, `coup`, `fen`, `nag`
        (un NAG de coup chez l'un ou l'autre), `annotateur`, `caissai`.
    """
    annotator = reference.headers.get("Annotator", "").strip()
    forbidden = (
        re.compile(re.escape(annotator), re.IGNORECASE) if len(annotator) > 1 else None
    )
    theirs = _nodes(caissai)
    moments = []
    for ply, node in _nodes(reference).items():
        other = theirs.get(ply)
        if (
            ply <= theory
            or other is None
            or other.move != node.move
            or node.parent is None
        ):
            continue
        texts = {
            "annotateur": clean_comment(node.comment),
            "caissai": clean_comment(_caissai_comment(other.comment, node.comment)),
        }
        if not all(texts.values()) or any(
            _MOTEUR.search(text) or (forbidden and forbidden.search(text))
            for text in texts.values()
        ):
            continue
        moments.append(
            {
                "partie": game_id,
                "demi_coup": ply,
                "coup": _notation(node),
                "fen": node.parent.board().fen(),
                "nag": move_nag(node.nags) is not None
                or move_nag(other.nags) is not None,
                **texts,
            }
        )
    return moments


@beartype
def select_moments(
    per_game: list[list[dict[str, Any]]], limit: int, rng: random.Random
) -> list[dict[str, Any]]:
    """Au plus `limit` moments, un par partie à tour de rôle, NAGs d'abord.

    Args:
        per_game: Moments communs de chaque partie.
        limit: Nombre maximal de moments.
        rng: Tirage des moments à égalité.

    Returns:
        Les moments retenus, dans l'ordre des parties puis des coups.
    """
    queues = []
    for moments in per_game:
        shuffled = rng.sample(moments, len(moments))
        queues.append(sorted(shuffled, key=lambda m: not m["nag"]))
    chosen: list[dict[str, Any]] = []
    while len(chosen) < limit and any(queues):
        for queue in queues:
            if queue and len(chosen) < limit:
                chosen.append(queue.pop(0))
    order = {id(m): rank for rank, m in enumerate(m for ms in per_game for m in ms)}
    return sorted(chosen, key=lambda m: order[id(m)])


@beartype
def render_sheet(moments: list[dict[str, Any]], order: list[tuple[str, str]]) -> str:
    """Feuille de revue : position, commentaires A et B anonymes, grille vide.

    Args:
        moments: Moments retenus.
        order: Pour chaque moment, les sources de A et de B.

    Returns:
        Le texte de `feuille.md`.
    """
    lines = [
        "# Revue en aveugle des commentaires",
        "",
        "Pour chaque commentaire, noter chaque critère 0, 1 ou 2 après le deux-points.",
        "",
    ]
    for number, (moment, sources) in enumerate(zip(moments, order, strict=True), 1):
        lines += [
            f"## Moment {number}",
            "",
            f"Position : `{moment['fen']}`",
            f"Coup : {moment['coup']}",
            "",
        ]
        for side, source in zip("AB", sources, strict=True):
            lines += [f"### Commentaire {side}", "", f"> {moment[source]}", ""]
            lines += [f"- {criterion} : " for criterion in CRITERES]
            lines.append("")
    return "\n".join(lines)


@beartype
def build_review(
    reference: Path, caissai: Path, output: Path, limit: int, seed: int | None
) -> int:
    """Écrit `feuille.md` et `cle.json` dans `output`.

    Args:
        reference: PGN de l'annotateur.
        caissai: PGN produit par caissAI sur les mêmes parties.
        output: Dossier de sortie (hors dépôt).
        limit: Nombre maximal de moments.
        seed: Graine du tirage ; tirée au hasard si None.

    Returns:
        Le nombre de moments de la feuille.
    """
    seed = random.SystemRandom().randrange(2**32) if seed is None else seed
    rng = random.Random(seed)
    config_path = get_folder_path("config")
    theirs = {_game_key(g): g for g in read_games_from_file(caissai)}
    per_game = []
    for game_id, game in reference_games(reference):
        other = theirs.get(_game_key(game))
        if other is not None:
            per_game.append(
                common_moments(game_id, game, other, theory_ply(game, config_path))
            )
    moments = select_moments(per_game, limit, rng)
    order = [
        _SOURCES if rng.random() < 0.5 else (_SOURCES[1], _SOURCES[0]) for _ in moments
    ]
    key = {
        "graine": seed,
        "moments": [
            {
                "moment": number,
                "partie": moment["partie"],
                "demi_coup": moment["demi_coup"],
                "A": sources[0],
                "B": sources[1],
            }
            for number, (moment, sources) in enumerate(
                zip(moments, order, strict=True), 1
            )
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "feuille.md").write_text(render_sheet(moments, order), encoding="utf-8")
    (output / "cle.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return len(moments)


@beartype
def read_sheet(text: str) -> dict[int, dict[str, list[int | None]]]:
    """Notes d'une feuille remplie, par moment et par commentaire (A ou B).

    Args:
        text: Contenu de `feuille.md`.

    Returns:
        `{moment: {"A": [note ou None par critère], "B": [...]}}` ; None : critère vide.

    Raises:
        ValueError: Une note n'est pas 0, 1 ou 2.
    """
    sheet: dict[int, dict[str, list[int | None]]] = {}
    moment, side = 0, ""
    for line in text.splitlines():
        if match := _MOMENT.match(line):
            moment, side = int(match[1]), ""
            sheet[moment] = {"A": [], "B": []}
        elif match := _COTE.match(line):
            side = match[1]
        elif (match := _NOTE.match(line)) and moment and side:
            if match[2] not in ("", "0", "1", "2"):
                raise ValueError(
                    f"Moment {moment}, {side}, {match[1]} : "
                    f"note « {match[2]} » invalide."
                )
            sheet[moment][side].append(int(match[2]) if match[2] else None)
    return sheet


@beartype
def compute_scores(
    sheet: dict[int, dict[str, list[int | None]]], key: dict[str, Any]
) -> dict[str, Any]:
    """Moyennes par critère et total, annotateur contre caissAI.

    Un moment compte si les dix notes (A et B) sont remplies.

    Args:
        sheet: Notes lues par `read_sheet`.
        key: Contenu de `cle.json`.

    Returns:
        `moments` (comptés), `ignores`, `moyennes` (`{source: {critère: moyenne,
        "Total": moyenne}}`) et `caissai_au_moins_aussi_bon`.
    """
    totals: dict[str, list[list[int]]] = {source: [] for source in _SOURCES}
    for entry in key["moments"]:
        rows = sheet.get(entry["moment"], {})
        notes = {entry[side]: rows.get(side, []) for side in "AB"}
        if all(len(n) == len(CRITERES) and None not in n for n in notes.values()):
            for source, values in notes.items():
                totals[source].append([v for v in values if v is not None])
    counted = len(totals[_SOURCES[0]])
    means = {
        source: {
            **{
                criterion: sum(row[i] for row in rows) / counted
                for i, criterion in enumerate(CRITERES)
            },
            "Total": sum(sum(row) for row in rows) / counted,
        }
        for source, rows in totals.items()
        if counted
    }
    as_good = sum(
        sum(c) >= sum(a)
        for a, c in zip(totals["annotateur"], totals["caissai"], strict=True)
    )
    return {
        "moments": counted,
        "ignores": len(key["moments"]) - counted,
        "moyennes": means,
        "caissai_au_moins_aussi_bon": as_good,
    }


@beartype
def render_scores(scores: dict[str, Any], seed: int) -> str:
    """`scores.md` : moyennes et nombre de moments où caissAI égale l'annotateur.

    Args:
        scores: Résultat de `compute_scores`.
        seed: Graine de la feuille.

    Returns:
        Le texte de `scores.md`.
    """
    lines = [
        "# Scores de la revue en aveugle",
        "",
        f"Graine : {seed}. Moments comptés : {scores['moments']} "
        f"(ignorés, notes manquantes : {scores['ignores']}).",
        "",
    ]
    if scores["moments"]:
        lines += ["| Critère | Annotateur | caissAI |", "| --- | ---: | ---: |"]
        means = scores["moyennes"]
        for criterion in (*CRITERES, "Total"):
            lines.append(
                f"| {criterion} | {means['annotateur'][criterion]:.2f} "
                f"| {means['caissai'][criterion]:.2f} |"
            )
        lines += [
            "",
            f"caissAI est jugé au moins aussi bon (total) sur "
            f"{scores['caissai_au_moins_aussi_bon']} moments sur {scores['moments']}.",
        ]
    return "\n".join(lines) + "\n"


@beartype
def score_review(folder: Path) -> dict[str, Any]:
    """Lit `feuille.md` et `cle.json` de `folder` et écrit `scores.md`.

    Args:
        folder: Dossier de `build_review`.

    Returns:
        Le résultat de `compute_scores`.
    """
    key = json.loads((folder / "cle.json").read_text(encoding="utf-8"))
    sheet = read_sheet((folder / "feuille.md").read_text(encoding="utf-8"))
    scores = compute_scores(sheet, key)
    (folder / "scores.md").write_text(
        render_scores(scores, key["graine"]), encoding="utf-8"
    )
    return scores


@beartype
def main(argv: list[str] | None = None) -> None:
    """Point d'entrée de `caissAI-revue`.

    Args:
        argv: Arguments de la ligne de commande (défaut : `sys.argv`).
    """
    parser = argparse.ArgumentParser(
        prog="caissAI-revue",
        description="Feuille de revue en aveugle des commentaires, et ses scores.",
    )
    parser.add_argument("--reference", help="PGN de l'annotateur.")
    parser.add_argument("--caissai", help="PGN produit par caissAI.")
    parser.add_argument("--sortie", help="Dossier de sortie (feuille.md, cle.json).")
    parser.add_argument("--moments", type=int, default=MOMENTS_DEFAUT)
    parser.add_argument(
        "--graine", type=int, help="Graine du tirage (défaut : aléatoire)."
    )
    parser.add_argument(
        "--scores", help="Dossier d'une feuille remplie : écrit scores.md."
    )
    args = parser.parse_args(argv)
    if args.scores:
        scores = score_review(Path(args.scores))
        print(f"{scores['moments']} moments comptés : scores.md écrit.")
        return
    if not (args.reference and args.caissai and args.sortie):
        parser.error("--reference, --caissai et --sortie sont requis (ou --scores).")
    count = build_review(
        Path(args.reference),
        Path(args.caissai),
        Path(args.sortie),
        args.moments,
        args.graine,
    )
    print(f"{count} moments : feuille.md et cle.json écrits.")


if __name__ == "__main__":
    main()
