---
type: Spec
id: SPEC-005
title: "Banc d'évaluation des NAGs sur parties de référence"
description: "Comparer les NAGs de caissAI à ceux d'un annotateur sur des PGN de référence, et premier rapport sur le corpus."
status: draft
superseded-by:
work-item: CAI-012
tags: [python, chess, nags, evaluation, banc]
timestamp: 2026-12-19
perimeter: project
audience: []
---

# Banc d'évaluation des NAGs sur parties de référence

## Principe

`caissAI-banc --reference <PGN ou dossier> --sortie <dossier> [--elo-defaut 2500]`
compare, coup par coup, les NAGs de coup (`$1` à `$6`) de la **ligne principale**
d'un annotateur à ceux que `process_game` pose sur les mêmes coups (même code, cache
des moteurs, sans commentaire LLM). Les axiomes comparés sont ceux de SPEC-003
(`## Axiomes des NAGs`).

- Les variantes de l'annotateur sont ignorées.
- Les coups avant la sortie de théorie d'ouverture (détection ECO de caissAI) ne comptent pas.
- Pour chaque NAG : **trouvés** (même NAG chez caissAI), **manqués** (NAG de
  l'annotateur, autre ou aucun NAG chez caissAI), **inventés** (NAG chez caissAI,
  aucun chez l'annotateur).
- Sorties : `accord.json`, `accord.md`, `ecarts.md` (NAGs positifs manqués et inventés,
  avec FEN avant le coup, ES avant et après, probabilité Toby et verdict de chaque
  critère de `is_brilliant` et `is_speculative`), plus une ligne JSON par coup comparé
  dans `parties/` (reprise partie par partie). Aucun commentaire de l'annotateur n'est recopié.
- Les PGN de référence et les sorties du banc restent hors dépôt (droit d'auteur) :
  `data/` est ignoré par git, le premier passage est dans `.banc/` (exclu par `.git/info/exclude`).

### Choix de `--elo-defaut`

`--elo-defaut` vaut 2500 : le corpus est fait de parties de maîtres, et Toby, comme la
formule d'ES, a besoin d'un Elo. Les parties sans `WhiteElo`/`BlackElo` l'utilisent et
`accord.md` les liste. Dans ce passage, **20 des 22 parties comparées** sont à 2500 ;
seules les deux parties du championnat du monde portent leurs Elo (2782 pour Sindarov
dans le cas 59.h4). Un Elo fixe écrase la différence de niveau entre les joueurs des
parties de maîtres anciennes : les verdicts `improbable` (probabilité Toby ≤ 0,10) y
sont donc moins fiables que sur les parties avec Elo.

## Premier rapport (corpus AA-272)

Passage du 2026-12-19 sur `/srv/donnees/caissai/references/` (4 fichiers, 220 parties lues).

### Couverture

- **22 parties comparées**, 1 311 coups hors théorie, 102 coups annotés par l'annotateur.
- **198 parties ignorées** : 197 en `AssertionError` (toutes les `s'entrainer aux échecs
  avec Etienne Bacrot`, sauf l'exercice 89), 1 en `ValueError` (`parties_de_maitre-0017`,
  `Cannot set a DataFrame with multiple columns to the single column nag_dict`).
  Les exercices de Bacrot sont des positions de départ en `FEN` de 1 à 3 demi-coups ;
  la cause exacte de l'assertion n'est pas diagnostiquée ici (hors périmètre : aucun
  correctif du pipeline). La partie 0017 est un défaut à corriger séparément.
- Le corpus comparé est donc surtout `parties de maitre.pgn` (16 parties), 3 parties du livre
  « Les échecs expliqués coup par coup » et 2 du championnat du monde, **qui ne portent aucun NAG**.

### Tableau d'accord

| NAG | annotés | trouvés | manqués | inventés |
| --- | ---: | ---: | ---: | ---: |
| `!!` | 1 | 0 | 1 | 0 |
| `!` | 60 | 4 | 56 | 17 |
| `!?` | 4 | 0 | 4 | 17 |
| `?!` | 21 | 5 | 16 | 84 |
| `?` | 14 | 5 | 9 | 9 |
| `??` | 2 | 1 | 1 | 2 |
| **Total** | 102 | 15 | 87 | 129 |

Le détail par partie est dans `accord.md` (hors dépôt).

### Lecture

Constats chiffrés ; aucun seuil n'est modifié par cette fiche.

- **Accord faible : 15 trouvés sur 102** (15 %). Les NAGs négatifs s'accordent mieux
  (`?` 5/14, `??` 1/2, `?!` 5/21) que les positifs (`!` 4/60, `!!` 0/1, `!?` 0/4).
- **`?!` est le NAG que caissAI sur-produit** : 84 inventés pour 21 annotés. Les annotateurs
  en posent peu ; le seuil de delta ES ≤ −0,05 est bien plus bas que ce qu'ils retiennent.
- **`!`** : 56 manqués sur 60. Une partie des `!` du livre portent sur le choix d'un plan ou
  d'un coup naturel, sans gain d'ES mesurable (`gain_es_sur_deux_coups` est souvent < 0,10 dans
  `ecarts.md`). Le critère `+ES ≥ 0,10 sur 2 coups` est à ce stade plus étroit que l'usage
  de l'annotateur ; c'est une mesure, pas une preuve que l'annotateur a raison.
- **`!?`** : 4 manqués, 17 inventés. Dans `ecarts.md`, les verdicts `!?` des coups manqués
  sont tous « non évalué » : `criteres_piegeux` n'est calculé que si le coup passe d'abord
  `passes_p_err_thresholds`, et les coups de l'annotateur ne le passaient pas. Le banc
  ne dit donc pas lequel des critères de `is_speculative` a bloqué ; les verdicts de `!!`
  sont, eux, complets.
- **`!!`** : le seul `!!` de l'annotateur (`15...Nxf4`, parties_de_maitre-0007) passe
  `proche_du_meilleur`, `coup_quasi_unique` et `resultat` mais échoue sur `difficile` et
  `improbable` (Toby 0,768).

Propositions pour la fiche suivante (décision de Matthieu) :

1. Mesurer `?!` avec un seuil de delta ES plus haut, ou exiger un delta d'avantage plus grand,
   sur ce même corpus, avant de toucher à l'axiome.
2. Faire calculer `criteres_piegeux` pour tous les coups non meilleurs qu'annote l'auteur, afin
   de voir quel critère de `!?` bloque.
3. Relancer le banc sur des parties avec Elo (le seul corpus qui en porte est le championnat du
   monde, sans NAG) pour juger `improbable` sans l'artefact du 2500 par défaut.
4. Traiter à part les exercices de Bacrot (positions de départ en FEN courtes) et le
   `ValueError` de la partie 0017.

## Cas de référence

### 59.h4 (Sindarov–Gukesh, championnat du monde 2026, ronde 13)

Jugé `!!` par tous les observateurs : seul coup qui garde la nulle, prévu dès 57.f3, coup
tranquille très dur à trouver. Le PGN de Matthieu ne porte pas ce NAG : c'est un cas imposé.
Partie `championnats_du_monde_2027-0001`, demi-coup 117, Elo 2782 (en-tête), FEN avant
le coup : `8/6b1/7k/p5p1/P2q2P1/1P3P1P/2Q3K1/8 w - - 3 59`.

- **NAG de caissAI : aucun.** `h4` est bien le meilleur coup de Stockfish (profondeur 16), mais `is_brilliant` est faux.
- **Probabilité Toby du coup : 0,706** (à 2782). Toby juge `h4` probable pour un joueur de ce niveau.
- **Écart avec le 2e meilleur coup** (MultiPV 2) : ES du meilleur coup 0,420, ES de la meilleure
  alternative 0,235, soit **0,185**.
- Critères de `is_brilliant` :

| Critère | Constante | Verdict |
| --- | --- | --- |
| `proche_du_meilleur` | `BRILLIANT_BEST_TOLERANCE` = 0,02 | ✓ |
| `coup_quasi_unique` | `BRILLIANT_UNIQUE_GAP_MIN` = 0,15 (écart 0,185) | ✓ |
| `resultat` | `BRILLIANT_RESULT_MIN` = 0,5 ou `BRILLIANT_RESCUE_GAIN_MIN` = 0,20 | ✓ (ES après 0,455 < 0,5, mais gain de 0,220 sur la 2e alternative) |
| `difficile` | sacrifice, coup tranquille ou trouvé tard | ✓ (sacrifice et coup tranquille) |
| `improbable` | `BRILLIANT_HUMAN_PROBA_MAX` = 0,10 | **✗** (0,706) |

Un seul critère échoue : `improbable`. Les quatre critères de Stockfish reconnaissent le
coup que les observateurs jugent `!!` ; c'est le filtre de Toby qui le refuse, parce que
Toby, à 2782, trouve `h4` naturel. Les ES de la position (0,447 avant, 0,455 après dans
le banc) viennent de l'analyse de profondeur adaptative ; ceux du tableau, de l'analyse
de profondeur 16 des candidats : d'où l'écart avec 0,420.

Proposition, sans modification : le désaccord est à trancher par Matthieu entre
(a) garder `improbable` tel quel (un coup que Toby juge à 70 % n'est pas un `!!` pour
ce niveau, même s'il est difficile pour les observateurs), (b) relever
`BRILLIANT_HUMAN_PROBA_MAX` (le cas 59.h4 demande au moins 0,71), ou (c) ne pas appliquer
`improbable` quand `coup_quasi_unique` et `difficile` passent et que le coup est seul à tenir
la position. Le corpus ne contient qu'un `!!` d'annotateur et un cas imposé : trop peu pour
calibrer un seuil.

## Revue des commentaires

`caissAI-revue` (CAI-013) compare en aveugle les commentaires de l'annotateur et ceux
de caissAI. Le LLM n'est pas appelé par l'outil : le PGN de caissAI est produit à part
(`caissAI --pgn <référence copiée> --output <PGN>`), sur le poste qui détient la clé.

```bash
caissAI-revue --reference <PGN> --caissai <PGN caissAI> --sortie <dossier> [--moments 12] [--graine N]
caissAI-revue --scores <dossier>
```

- **Parties appariées** par leurs en-têtes `Event`, `White`, `Black`, `Date`, `Round`.
- **Moments** : coups de la ligne principale, après la sortie de théorie (même règle que
  le banc), commentés des deux côtés ; variantes ignorées. Si le PGN de caissAI reprend le
  commentaire de l'annotateur suivi de ` — `, celui-ci est retiré. Au plus `--moments`,
  une partie après l'autre à tour de rôle, les coups portant un NAG chez l'un ou l'autre
  d'abord, à égalité par tirage.
- **Anonymat** : sont retirés des commentaires les commandes PGN, les `$n` et les symboles
  de NAG collés à un coup ; un moment dont un commentaire cite caissAI, un moteur ou l'en-tête
  `Annotator` est écarté. La langue (français ou anglais) et le style restent des indices.
- **`feuille.md`** : par moment, FEN avant le coup et coup, puis les commentaires A et B
  (ordre tiré au sort par moment) et la grille de SPEC-003 à remplir (`- Idée : 2`).
- **`cle.json`** : la graine et, par moment, qui est A et B. `--graine` fixe le tirage :
  mêmes entrées et même graine, mêmes feuille et clé.
- **`scores.md`** : moyenne par critère et du total, annotateur contre caissAI, et nombre
  de moments où caissAI est jugé au moins aussi bon (total). Un moment dont une note manque
  est ignoré et compté ; une note hors 0, 1, 2 est une erreur.
- Feuille, clé et scores restent hors dépôt, comme les PGN de référence.
