"""Rapports du banc : `accord.json`, `accord.md` et `ecarts.md` (CAI-012)."""

import json
from pathlib import Path
from typing import Any

from beartype import beartype

from .comparaison import POSITIFS, SYMBOLES, tally

_COLONNES = ("annotes", "trouves", "manques", "inventes")
_ENTETE = "| annotés | trouvés | manqués | inventés |"


@beartype
def read_results(output: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Relit les parties terminées de `output/parties/`.

    Args:
        output: Dossier de sortie du banc.

    Returns:
        `(parties, coups)` : les métadonnées de chaque partie terminée et les
        enregistrements de tous leurs coups, dans l'ordre des parties.
    """
    games: list[dict[str, Any]] = []
    moves: list[dict[str, Any]] = []
    for meta_path in sorted((output / "parties").glob("*.json")):
        games.append(json.loads(meta_path.read_text(encoding="utf-8")))
        lines = meta_path.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
        moves.extend(json.loads(line) for line in lines if line)
    return games, moves


@beartype
def read_errors(output: Path) -> list[dict[str, str]]:
    """Parties dont l'analyse a échoué (fichiers `.erreur`).

    Args:
        output: Dossier de sortie du banc.

    Returns:
        `[{partie, erreur}]`.
    """
    return [
        {"partie": path.stem, "erreur": path.read_text(encoding="utf-8").strip()}
        for path in sorted((output / "parties").glob("*.erreur"))
    ]


@beartype
def agreement(
    games: list[dict[str, Any]],
    moves: list[dict[str, Any]],
    errors: list[dict[str, str]],
    elo_default: int,
) -> dict[str, Any]:
    """Tableau d'accord : total par NAG, une ligne par partie.

    Args:
        games: Métadonnées des parties (voir `read_results`).
        moves: Enregistrements des coups comparés.
        errors: Parties ignorées (voir `read_errors`).
        elo_default: Elo de repli utilisé pour les parties sans Elo.

    Returns:
        Le contenu de `accord.json`.
    """
    rows = []
    for game in games:
        own = [move for move in moves if move["partie"] == game["partie"]]
        rows.append(
            {
                **game,
                "coups_compares": len(own),
                "nags": tally(own),
            }
        )
    return {
        "elo_defaut": elo_default,
        "total": tally(moves),
        "coups_compares": len(moves),
        "parties": rows,
        "parties_elo_defaut": [
            {"partie": g["partie"], "en_tetes": g["elo_defaut"]}
            for g in games
            if g["elo_defaut"]
        ],
        "parties_ignorees": errors,
    }


@beartype
def _sum(nags: dict[str, dict[str, int]], column: str) -> int:
    return sum(row[column] for row in nags.values())


@beartype
def render_agreement(report: dict[str, Any]) -> str:
    """`accord.md` : le tableau d'accord en Markdown.

    Args:
        report: Le contenu de `accord.json` (voir `agreement`).

    Returns:
        Le texte Markdown.
    """
    lines = [
        "# Accord de caissAI avec l'annotateur",
        "",
        f"{len(report['parties'])} partie(s), {report['coups_compares']} coups "
        "comparés (ligne principale, hors théorie d'ouverture). `trouvés` : même "
        "NAG chez caissAI ; `manqués` : NAG de l'annotateur, autre NAG ou aucun "
        "chez caissAI ; `inventés` : NAG chez caissAI, aucun chez l'annotateur.",
        "",
        "## Par NAG",
        "",
        f"| NAG {_ENTETE}",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for symbol in SYMBOLES.values():
        row = report["total"][symbol]
        lines.append(
            f"| `{symbol}` | " + " | ".join(str(row[c]) for c in _COLONNES) + " |"
        )
    lines += [
        "| **Total** | "
        + " | ".join(str(_sum(report["total"], c)) for c in _COLONNES)
        + " |",
        "",
        "## Par partie",
        "",
        f"| Partie | Joueurs | coups comparés {_ENTETE}",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for game in report["parties"]:
        counts = " | ".join(str(_sum(game["nags"], c)) for c in _COLONNES)
        lines.append(
            f"| {game['partie']} | {game['blancs']} – {game['noirs']} | "
            f"{game['coups_compares']} | {counts} |"
        )
    lines.append(
        f"| **Total** | | {report['coups_compares']} | "
        + " | ".join(str(_sum(report["total"], c)) for c in _COLONNES)
        + " |"
    )
    lines += ["", f"## Parties à l'Elo par défaut ({report['elo_defaut']})", ""]
    if report["parties_elo_defaut"]:
        lines += [
            f"- {g['partie']} : {', '.join(g['en_tetes'])}"
            for g in report["parties_elo_defaut"]
        ]
    else:
        lines.append("Aucune : toutes les parties portent leurs deux Elo.")
    lines += ["", "## Parties ignorées", ""]
    if report["parties_ignorees"]:
        lines += [
            f"- {e['partie']} : {e['erreur']}" for e in report["parties_ignorees"]
        ]
    else:
        lines.append("Aucune.")
    return "\n".join(lines) + "\n"


@beartype
def _criteria_text(criteria: dict[str, bool] | None, absent: str) -> str:
    if criteria is None:
        return absent
    return ", ".join(f"{name} {'✓' if ok else '✗'}" for name, ok in criteria.items())


@beartype
def _gap_lines(move: dict[str, Any], symbol: str) -> list[str]:
    """Fiche d'un écart ; ne reprend aucun commentaire de l'annotateur."""
    author = SYMBOLES.get(move["auteur"], "aucun")
    caissai = SYMBOLES.get(move["caissai"], "aucun")
    return [
        f"- **{move['partie']} — {move['coup']}** : annotateur `{author}`, "
        f"caissAI `{caissai}`",
        f"  - FEN avant le coup : `{move['fen']}`",
        f"  - ES avant {move['es_avant']:.3f}, après {move['es_apres']:.3f} ; "
        f"probabilité Toby {move['proba_toby']:.3f}",
        *(
            [
                "  - `!!` : "
                + _criteria_text(move["criteres_brillant"], "non candidat"),
                "  - `!?` : "
                + _criteria_text(
                    move["criteres_piegeux"],
                    "non évalué (meilleur coup, erreur ou seuils P_err non passés)",
                ),
            ]
            if symbol != "!"
            else [
                f"  - gain d'ES sur deux coups : {move['gain_es_sur_deux_coups']:.3f}"
            ]
        ),
    ]


@beartype
def render_gaps(moves: list[dict[str, Any]]) -> str:
    """`ecarts.md` : coups manqués et inventés pour les NAGs positifs.

    Args:
        moves: Enregistrements des coups comparés.

    Returns:
        Le texte Markdown.
    """
    lines = ["# Écarts sur les NAGs positifs", ""]
    for nag in POSITIFS:
        symbol = SYMBOLES[nag]
        missed = [m for m in moves if m["auteur"] == nag and m["caissai"] != nag]
        invented = [m for m in moves if m["caissai"] == nag and m["auteur"] is None]
        for title, found in (("manqués", missed), ("inventés", invented)):
            lines += [f"## `{symbol}` {title} ({len(found)})", ""]
            for move in found:
                lines += _gap_lines(move, symbol)
            lines.append("")
    return "\n".join(lines)
