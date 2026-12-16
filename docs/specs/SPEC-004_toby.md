---
type: Spec
id: SPEC-004
title: "Diagnostic de Toby sur des parties réelles"
description: "Mesurer si Toby, appelé en UCI, tourne sur CPU sous Linux et prédit mieux que Maia2 les coups d'un joueur de club."
status: draft
superseded-by:
work-item:
tags: [python, chess, toby, maia2, diagnostic]
timestamp: 2026-11-25
perimeter: project
audience: []
---

# Diagnostic de Toby sur des parties réelles

## Objectif

SPEC-003 retient Toby, appelé comme un moteur UCI séparé, pour désigner le
coup naturel d'une position et estimer la probabilité d'erreur adverse du NAG
`!?`. Cette Spec vérifie la prémisse avant d'écrire du code : Toby tourne-t-il
sur CPU sous Linux, à quel coût, comment lire sa sortie, et prédit-il mieux que
Maia2 sur de vraies parties de club ? Elle ne modifie ni le code ni les
dépendances de caissAI.

## Périmètre

### Inclus

- Installation d'essai de Toby 1.0 sur CPU, pilotage en UCI par python-chess.
- Mesures M1 à M4 pour Maia2 `blitz`, Maia-3 brut et Toby.
- Valeurs de départ pour les seuils de `!?` de SPEC-003.

### Non-objectifs

- Aucune intégration dans caissAI (c'est l'objet de CAI-002).
- Aucune mesure de Toby 2.0 dans les sections ci-dessus : elles valent pour
  Toby 1.0. Toby 2.0 est mesuré dans `## Mesures — Toby 2.0 et Stockfish 19`.

## Constats

### Versions essayées

- Toby 1.0, dépôt `Yosha87/Toby`, commit `b3b4e0f`, `toby_uci.py`.
- Toby 2.0 (HEAD du 2026-11-23) : **non mesurable**, voir Non-objectifs. Les
  conclusions ne s'étendent pas à cette version.
- Maia-3 : `CSSLab/maia3` au commit `1e13597c42d4858b7cfd7cfdae01e297263364b2`,
  poids `UofTCSSLab/Maia3-79M` (Hugging Face).
- `lc0` v0.32.1 compilé depuis les sources, backend BLAS (CPU), réseau
  `BT3-768x15x24h-swa-2790000`.
- Stockfish 17.1 (paquet Debian). Toby est validé avec Stockfish 19 et émet un
  avertissement (`info string Toby: WARNING Stockfish 'Stockfish 17.1' is older
  than the tested version`). Les chiffres de Toby ne sont donc pas ceux
  d'une installation validée.
- Maia2 0.9, modèle `blitz`, avec le décalage `MAIA2_ELO_OFFSET = 200` de caissAI.

### Installation sur CPU

Le calculateur Stockfish de Toby est utilisé : `lc0` est compilé mais n'est pas
lancé pendant l'analyse, ce qui évite tout GPU. Variables d'environnement
nécessaires (chemins propres à l'installation) :

```text
TOBY_LC0=<lc0 compilé>  TOBY_NET=<BT3 .pb.gz>  TOBY_MAIA_REPO=<clone de maia3>
TOBY_MAIA_WEIGHTS=<maia3-79m.pt>  TOBY_DEVICE=cpu  TOBY_BACKEND=blas
TOBY_STOCKFISH=<stockfish>  HF_HOME=<cache>  HF_HUB_OFFLINE=1
```

Un environnement Python séparé porte Maia-3 ; un autre porte Maia2 (dépendances
`gdown`, `pyzstd` ajoutées, poids récupérés par `gdown`). Un premier clone de
Maia-3 a échoué et a dû être refait.

### Appel UCI avec python-chess

- `engine.configure({"MultiPV": …})` est **refusé** par python-chess (l'option
  est gérée par la bibliothèque). Il faut passer `analyse(board, limit,
  multipv=500)`.
- Options utilisées : `White Rating`, `Black Rating` (Elo réels des deux
  joueurs), `Rating Source` = `FIDE`, `Time Control` = `Classical`, précision
  `Accurate`. Le moteur reste ouvert d'une position à l'autre.

### Sortie brute, affichage `Nibbler`

Le premier appel dure environ 9 s (chargement). Chaque position émet plusieurs
blocs ; on garde le **dernier**. `N` est la probabilité de Toby en
cent-millièmes (÷ 100 000), `P` la probabilité de Maia-3 avant correction.
Seuls 7 à 12 coups sont listés ; les autres sont négligeables.

```text
g1f3  (1   ) N:   37049 (+ 0) (P: 38.49%) (WL:  0.39697) (D: 0.255) (M:  60.0) (Q:  0.39697) (U: 0.01000) (S:  0.40697) (V:  0.3970)
b1c3  (2   ) N:   24969 (+ 0) (P: 26.02%) (WL:  0.35030) (D: 0.268) (M:  60.0) (Q:  0.35030) (U: 0.01000) (S:  0.36030) (V:  0.3503)
f1c4  (3   ) N:   12793 (+ 0) (P: 12.84%) (WL:  0.35205) (D: 0.248) (M:  60.0) (Q:  0.35205) (U: 0.01000) (S:  0.36205) (V:  0.3520)
node  (  1) N:  100000 (+ 0) (P:  0.00%) (WL:  0.35788) (D: 0.262) (M:  60.0) (Q:  0.35788) (V:  0.3579)
```

(Position initiale, extrait de 3 des 13 lignes.) Ici, Toby et Maia-3 diffèrent
déjà : `c2c4` passe de 0,44 % (P) à 1 381 / 100 000 de visites.

### Sortie brute, affichage `ChessBase`

Lignes `info … multipv` ; `score cp` porte le **pourcentage** de probabilité
(et non des centipions) :

```text
info depth 10 seldepth 10 multipv 1 score cp 65 nodes 1 nps 10 time 100 pv f3a8
info depth 10 seldepth 10 multipv 2 score cp 34 nodes 1 nps 10 time 100 pv f1e1
info depth 10 seldepth 10 multipv 3 score cp 0 nodes 1 nps 10 time 100 pv c1g5
info string Toby (provisional): Qxa8 65.3% Re1 33.6% Bg5 0.4% Nc3 0.3%
```

(Position du milieu de jeu, premier bloc « provisoire » ; la distribution
finale arrive dans le dernier bloc.)

### Effet des options

Mesuré sur une seule position (blancs 1199, noirs 1099), donc indicatif :

| Option | Valeur | Qxa8 | Re1 | Autres | Temps |
| --- | --- | ---: | ---: | --- | ---: |
| Classement (les deux joueurs) | 1000 | 44 % | 52 % | Bg5 2 % | 0,9 s |
| | 1500 | 68 % | 32 % | | 0,5 s |
| | 2000 | 69 % | 30 % | | 0,6 s |
| | 2500 | 70 % | 30 % | | 0,5 s |
| Cadence | Classical | 52 % | 46 % | Bg5 1 % | 0,0 s |
| | Rapid | 36 % | 50 % | Bg5 8 %, Bf4 2 % | 0,9 s |
| | Blitz | 32 % | 44 % | Bg5 13 %, Bf4 3 % | 1,0 s |
| Source du classement | FIDE | 52 % | 46 % | | 0,0 s |
| | Lichess Blitz | 62 % | 37 % | | 0,5 s |

Le classement et la cadence déplacent nettement la distribution : plus la
cadence est rapide, plus Toby spread vers des coups moins bons. Les temps de
ce tableau sont des mesures de latence sur une position déjà vue (mise en
cache possible), à ne pas confondre avec M4.

La précision `Fast` rend en 0,01 s (contre 2,02 s en `Accurate`) : ce temps
est trop court pour qu'un calculateur ait évalué les coups ; on la tient pour
non exploitable sans vérification supplémentaire, et on ne l'a pas utilisée.

### Lecture recommandée pour caissAI

1. Piloter Toby avec python-chess, `analyse(..., multipv=500)`.
2. Lire le **dernier** bloc `info string` (affichage `Nibbler`), pas le
   premier.
3. Probabilité de Toby = `N / 100000` ; probabilité de Maia-3 brut = `P / 100`.
   Le coup naturel est le coup de plus forte `N`.
4. Renseigner les deux classements (Elo de chaque joueur), la source `FIDE` et
   la cadence `Classical`, et documenter ce choix : il change les résultats.
5. Traiter les coups absents de la liste comme de probabilité nulle (liste
   tronquée à 7–12 coups).

## Jeu de données

- **Origine** : PGN personnel de parties de club (324 parties), copié hors du
  dépôt ; aucun nom de joueur ni liste de parties ici.
- **Tirage** : 60 parties tirées parmi les 322 ayant les deux Elo, graine
  `20261125`.
- **Positions** : 3 693 positions (un coup joué par position). Toby, plus coûteux, est mesuré sur un sous-ensemble de
  **1 200 positions** tiré avec la même graine ; **tous les tableaux de
  Mesures portent sur ces 1 200 positions** et les trois modèles y sont
  évalués sur les mêmes.
- **Référence** : Stockfish 17.1, profondeur 14, MultiPV égal au nombre de coups
  légaux, 1 thread, 128 Mo de hash. Les mats valent 10 000 centipions. ES via
  `utils.get_es` avec l'Elo du joueur au trait.
- **Positions compliquées** (définition imposée : le 2e meilleur coup perd
  ≥ 0,10 d'ES) : 106 sur 1 200 (8,8 %).
- **Erreur grave** (≥ 0,20 d'ES perdu) ; **coup naturel** = coup le plus
  probable du modèle.
- **Répartition des 1 200 positions par tranche d'Elo** (3 693 au total entre
  parenthèses) : 1000-1199 : 95 (304) ; 1200-1399 : 26 (77) ;
  1400-1599 : 326 (935) ; 1600-1799 : 596 (1 824) ; 1800-1999 : 132 (452) ;
  2000-2199 : 22 (76) ; 2200-2399 : 3 (25).
- **Cadence** : les en-têtes ne la donnent que pour 175 positions (`3000+10` :
  107, `600+5` : 68) ; 3 518 n'en ont pas. La répartition par cadence n'est donc
  pas exploitable, et Toby a été lancé en `Classical` pour toutes.

## Mesures

M1 : part des positions où le coup naturel est le coup joué. M2 : part où le
coup naturel est une erreur grave, à comparer à la part des coups joués qui
sont des erreurs graves. M3 (« loufoques ») : parmi les positions où le coup
naturel est une erreur grave, part où le joueur l'a jouée. M4 : temps.
La dernière colonne est la somme moyenne des probabilités du modèle sur les
erreurs graves.

Les tranches ont des effectifs très faibles ; les lignes avec peu de
positions compliquées ne se lisent pas individuellement.

### Maia2 blitz

| Sous-ensemble | n | M1 coup naturel = coup joué | M2 coup naturel = erreur grave | coups joués = erreur grave | n erreurs graves naturelles | M3 « loufoques » | P(erreur grave) moyenne du modèle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Toutes positions | 1200 | 49.9 % | 3.2 % | 1.2 % | 38 | 8 % (3/38) | 5.5 % |
| Positions compliquées | 106 | 81.1 % | 9.4 % | 1.9 % | 10 | 0 % (0/10) | 17.0 % |
| Elo 1000-1199 | 95 | 50.5 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 3.0 % |
| Elo 1200-1399 | 26 | 61.5 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 1.2 % |
| Elo 1400-1599 | 326 | 46.0 % | 2.5 % | 1.2 % | 8 | 0 % (0/8) | 4.3 % |
| Elo 1600-1799 | 596 | 50.7 % | 4.2 % | 1.5 % | 25 | 8 % (2/25) | 6.2 % |
| Elo 1800-1999 | 132 | 52.3 % | 3.0 % | 0.8 % | 4 | 25 % (1/4) | 6.6 % |
| Elo 2000-2199 | 22 | 50.0 % | 4.5 % | 0.0 % | 1 | 0 % (0/1) | 12.4 % |
| Elo 2200-2399 | 3 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 0.3 % |
| Compliquées, Elo 1000-1199 | 6 | 66.7 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 11.7 % |
| Compliquées, Elo 1200-1399 | 1 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 0.9 % |
| Compliquées, Elo 1400-1599 | 26 | 88.5 % | 7.7 % | 0.0 % | 2 | 0 % (0/2) | 12.7 % |
| Compliquées, Elo 1600-1799 | 54 | 75.9 % | 13.0 % | 3.7 % | 7 | 0 % (0/7) | 18.9 % |
| Compliquées, Elo 1800-1999 | 17 | 88.2 % | 5.9 % | 0.0 % | 1 | 0 % (0/1) | 19.6 % |
| Compliquées, Elo 2000-2199 | 2 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 25.2 % |
| Compliquées, Elo 2200-2399 | 0 | - | - | - | - | - | - |

### Maia-3 brut

| Sous-ensemble | n | M1 coup naturel = coup joué | M2 coup naturel = erreur grave | coups joués = erreur grave | n erreurs graves naturelles | M3 « loufoques » | P(erreur grave) moyenne du modèle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Toutes positions | 1200 | 57.7 % | 1.4 % | 1.2 % | 17 | 6 % (1/17) | 2.7 % |
| Positions compliquées | 106 | 82.1 % | 5.7 % | 1.9 % | 6 | 0 % (0/6) | 10.8 % |
| Elo 1000-1199 | 95 | 60.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 1.6 % |
| Elo 1200-1399 | 26 | 73.1 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 0.4 % |
| Elo 1400-1599 | 326 | 52.5 % | 0.9 % | 1.2 % | 3 | 0 % (0/3) | 1.9 % |
| Elo 1600-1799 | 596 | 58.7 % | 1.3 % | 1.5 % | 8 | 0 % (0/8) | 3.1 % |
| Elo 1800-1999 | 132 | 61.4 % | 3.0 % | 0.8 % | 4 | 25 % (1/4) | 2.7 % |
| Elo 2000-2199 | 22 | 50.0 % | 9.1 % | 0.0 % | 2 | 0 % (0/2) | 9.1 % |
| Elo 2200-2399 | 3 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 0.3 % |
| Compliquées, Elo 1000-1199 | 6 | 83.3 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 9.2 % |
| Compliquées, Elo 1200-1399 | 1 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 1.8 % |
| Compliquées, Elo 1400-1599 | 26 | 84.6 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 5.4 % |
| Compliquées, Elo 1600-1799 | 54 | 81.5 % | 5.6 % | 3.7 % | 3 | 0 % (0/3) | 12.0 % |
| Compliquées, Elo 1800-1999 | 17 | 82.4 % | 11.8 % | 0.0 % | 2 | 0 % (0/2) | 11.6 % |
| Compliquées, Elo 2000-2199 | 2 | 50.0 % | 50.0 % | 0.0 % | 1 | 0 % (0/1) | 49.6 % |
| Compliquées, Elo 2200-2399 | 0 | - | - | - | - | - | - |

### Toby

| Sous-ensemble | n | M1 coup naturel = coup joué | M2 coup naturel = erreur grave | coups joués = erreur grave | n erreurs graves naturelles | M3 « loufoques » | P(erreur grave) moyenne du modèle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Toutes positions | 1200 | 58.3 % | 0.2 % | 1.2 % | 3 | 33 % (1/3) | 1.5 % |
| Positions compliquées | 106 | 91.5 % | 1.9 % | 1.9 % | 2 | 50 % (1/2) | 6.3 % |
| Elo 1000-1199 | 95 | 57.9 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 1.2 % |
| Elo 1200-1399 | 26 | 65.4 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 0.3 % |
| Elo 1400-1599 | 326 | 52.1 % | 0.0 % | 1.2 % | 0 | nan % (0/0) | 1.2 % |
| Elo 1600-1799 | 596 | 60.6 % | 0.5 % | 1.5 % | 3 | 33 % (1/3) | 1.8 % |
| Elo 1800-1999 | 132 | 62.1 % | 0.0 % | 0.8 % | 0 | nan % (0/0) | 1.0 % |
| Elo 2000-2199 | 22 | 54.5 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 2.2 % |
| Elo 2200-2399 | 3 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 0.3 % |
| Compliquées, Elo 1000-1199 | 6 | 83.3 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 7.9 % |
| Compliquées, Elo 1200-1399 | 1 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 2.1 % |
| Compliquées, Elo 1400-1599 | 26 | 88.5 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 3.1 % |
| Compliquées, Elo 1600-1799 | 54 | 92.6 % | 3.7 % | 3.7 % | 2 | 50 % (1/2) | 8.2 % |
| Compliquées, Elo 1800-1999 | 17 | 94.1 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 3.8 % |
| Compliquées, Elo 2000-2199 | 2 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 14.6 % |
| Compliquées, Elo 2200-2399 | 0 | - | - | - | - | - | - |

### M4 — temps

- **Toby** : 2,38 s en moyenne par position (médiane 1,72 s, p90 4,72 s, max
  9,6 s), hors chargement initial. Une partie de 40 coups, soit 40 positions
  du joueur analysé, coûte environ **95 s** ; avec les 80 demi-coups des deux
  camps, environ **190 s**.
- **Maia2** : 16,9 ms par position (2 threads), soit environ 0,7 s pour 40
  positions.
- **Maia-3 brut** : pas de temps séparé, c'est un sous-produit de Toby.
- La machine était partagée (charge 4 à 14) : les temps sont bruités et
  plutôt pessimistes.

### Lecture

- **M1** : Toby 58,3 % contre 49,9 % pour Maia2 sur toutes les positions ;
  91,5 % contre 81,1 % sur les compliquées. Maia-3 brut est entre les deux
  (57,7 % ; 82,1 %). Sur les compliquées, la correction de Toby apporte
  environ dix points sur Maia-3 brut ; l'écart avec Maia2 est cohérent d'une
  tranche à l'autre. Ces chiffres dépendent du jeu de référence : Toby est
  construit sur Stockfish, et les coups de ce joueur sont souvent proches de
  ceux de Stockfish.
- **M2** : le coup naturel de Maia2 est une erreur grave dans 3,2 % des
  positions (38 cas), contre 1,2 % de coups réellement joués qui en sont :
  Maia2 **surestime** les erreurs. Toby descend à 0,2 % (3 cas), sous le
  taux réel : il les **sous-estime** légèrement.
- **M3** : 3 cas sur 38 pour Maia2, 1 sur 17 pour Maia-3 brut, 1 sur 3 pour
  Toby, et 0 sur 10 / 6 / 2 sur les compliquées. Ces effectifs sont trop
  faibles pour conclure quoi que ce soit : aucun écart entre modèles n'est
  établi sur M3.

## Mesures — Toby 2.0 et Stockfish 19

Reprise de M1 à M4 avec Toby 2.0 (paquet `Toby-linux-light-2.0-2026-11-22`,
produit `Standard`, seul proposé sur CPU) et la référence Stockfish 19 livrée
dans ce paquet (`Toby/stockfish/stockfish`), profondeur 14, MultiPV égal au
nombre de coups légaux, 1 thread, 128 Mo de hash, python-chess 1.11.2. Les
valeurs de Maia2, de Maia-3 brut et de Toby 1.0 ci-dessus restent celles
mesurées avec Stockfish 17.1.

### Écarts avec les mesures de Toby 1.0

- **Référence** : Stockfish 19 au lieu de 17.1. Elle change la définition des
  sous-ensembles : 159 positions compliquées au lieu de 106, et 2,1 % de coups
  joués en erreur grave au lieu de 1,2 %. Les colonnes « coups joués = erreur
  grave » et les lignes « compliquées » ne se comparent donc pas ligne à ligne
  avec Toby 1.0.
- **Échantillon** : le script d'échantillonnage de SPEC-004 n'a pas été
  conservé, et les 1 200 positions mesurées ne sont **pas identiques** à celles
  de Toby 1.0, malgré la même graine. Le script ci-dessous (graine `20261125`,
  60 parties sur les 322 ayant les deux Elo) donne 3 718 positions, dont 25 à
  coup unique, contre 3 693 dans SPEC-004 : sans les 25 positions à coup unique,
  on retrouve exactement les 3 693 et la répartition par Elo de la population
  (304 / 77 / 935 / 1 824 / 452 / 76 / 25). Le tirage des 1 200 diffère
  encore (Elo 1000-1199 : 81 positions ici, 95 avant ; 1800-1999 : 159 contre
  132), et aucune variante essayée (`random.sample` continu ou à neuf, mélange,
  numpy) ne retrouve la répartition de SPEC-004. Les 1 200 positions de cette
  section sont tirées des 3 718 et comptent 10 positions à coup unique.
- **Comparaison** : les écarts avec Toby 1.0 mêlent donc le modèle, la
  référence et l'échantillon ; seule la tendance se lit.

```python
import random, json, chess.pgn, io
txt=open('/srv/donnees/caissai/mes parties.pgn',encoding='utf-8',errors='replace').read()
f=io.StringIO(txt); games=[]
while (g:=chess.pgn.read_game(f)): games.append(g)
elig=[g for g in games if g.headers.get("WhiteElo","?").isdigit() and g.headers.get("BlackElo","?").isdigit()]
print(len(games),len(elig))
rng=random.Random(20261125)
sel=rng.sample(elig,60)
pos=[]
for g in sel:
    b=g.board()
    for m in g.mainline_moves():
        w=b.turn
        pos.append(dict(fen=b.fen(),move=m.uci(),elo=int(g.headers["WhiteElo" if w else "BlackElo"]),we=int(g.headers["WhiteElo"]),be=int(g.headers["BlackElo"])))
        b.push(m)
print(len(pos))
sub=sorted(rng.sample(range(len(pos)),1200))
json.dump([pos[i] for i in sub],open('positions.json','w'))
```

Les scripts de mesure ne sont pas conservés dans le dépôt : ils écrivent une
ligne JSON par position et reprennent après les positions déjà écrites.

### Toby 2.0 (Standard)

| Sous-ensemble | n | M1 coup naturel = coup joué | M2 coup naturel = erreur grave | coups joués = erreur grave | n erreurs graves naturelles | M3 « loufoques » | P(erreur grave) moyenne du modèle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Toutes positions | 1200 | 61.5 % | 1.2 % | 2.1 % | 15 | 13 % (2/15) | 3.6 % |
| Positions compliquées | 159 | 84.3 % | 2.5 % | 5.7 % | 4 | 25 % (1/4) | 12.1 % |
| Elo 1000-1199 | 81 | 50.6 % | 2.5 % | 1.2 % | 2 | 50 % (1/2) | 3.8 % |
| Elo 1200-1399 | 25 | 48.0 % | 0.0 % | 4.0 % | 0 | nan % (0/0) | 5.2 % |
| Elo 1400-1599 | 315 | 59.0 % | 1.0 % | 1.9 % | 3 | 33 % (1/3) | 3.4 % |
| Elo 1600-1799 | 593 | 64.8 % | 1.2 % | 1.7 % | 7 | 0 % (0/7) | 3.2 % |
| Elo 1800-1999 | 159 | 59.7 % | 1.9 % | 3.8 % | 3 | 0 % (0/3) | 5.4 % |
| Elo 2000-2199 | 20 | 70.0 % | 0.0 % | 5.0 % | 0 | nan % (0/0) | 2.0 % |
| Elo 2200-2399 | 7 | 85.7 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 0.0 % |
| Compliquées, Elo 1000-1199 | 7 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 18.6 % |
| Compliquées, Elo 1200-1399 | 2 | 50.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 15.8 % |
| Compliquées, Elo 1400-1599 | 34 | 91.2 % | 2.9 % | 5.9 % | 1 | 100 % (1/1) | 16.1 % |
| Compliquées, Elo 1600-1799 | 79 | 81.0 % | 0.0 % | 6.3 % | 0 | nan % (0/0) | 7.4 % |
| Compliquées, Elo 1800-1999 | 29 | 79.3 % | 10.3 % | 6.9 % | 3 | 0 % (0/3) | 20.9 % |
| Compliquées, Elo 2000-2199 | 6 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 4.2 % |
| Compliquées, Elo 2200-2399 | 2 | 100.0 % | 0.0 % | 0.0 % | 0 | nan % (0/0) | 0.1 % |

### Lecture des mesures de Toby 2.0

- **M1** : 61,5 % sur toutes les positions (Toby 1.0 : 58,3 % ; Maia2 : 49,9 %),
  mais 84,3 % sur les compliquées contre 91,5 % pour Toby 1.0 (Maia2 : 81,1 %).
- **M2** : le coup naturel est une erreur grave dans 1,2 % des positions
  (15 cas) contre 0,2 % (3 cas) pour Toby 1.0 ; sur les compliquées, 2,5 %
  (4 cas) contre 1,9 % (2 cas). Les coups réellement joués sont des erreurs
  graves dans 2,1 % des positions avec Stockfish 19 : Toby 2.0 reste sous ce
  taux, comme Toby 1.0 l'était sous le sien.
- **M3** : 2 cas sur 15, 1 sur 4 sur les compliquées : trop peu pour conclure.
- **Critère de la fiche** : Toby 2.0 fait moins bien que Toby 1.0 sur M1 des
  compliquées (84,3 % contre 91,5 %) et sur M2 (1,2 % contre 0,2 %), mais avec
  une référence et un échantillon différents (voir plus haut) : ces deux écarts
  ne sont pas attribuables au modèle. Ils sont signalés pour décision.

### M4 — temps (produit Standard)

- **Mesure complète** (1 200 positions, machine partagée, charge 7 à 15) :
  3,04 s en moyenne par position (médiane 2,01 s, p90 6,74 s, max 17,03 s),
  hors première position (11,04 s : chargement du réseau compris).
- **Mesure sur 60 positions** (positions 100 à 159, une position d'échauffement
  écartée, charge de la machine de 5 à 6) : 2,27 s en moyenne (médiane 1,82 s,
  p90 3,56 s, max 7,05 s) avec `Deepening` activé (défaut).
- **Coût d'une partie de 40 coups** : environ **90 s** (2,3 s × 40) pour les
  40 positions du joueur analysé, 120 s sur machine chargée ; environ
  180 à 240 s avec les 80 demi-coups des deux camps. Le README de Toby annonce
  environ 1 s par position sur CPU : cette valeur n'est pas atteinte ici
  (8 cœurs partagés).
- **`Deepening`** : sans effet sur l'appel de caissAI (`analysis` limité à
  un nœud, `multipv=500`). Activé ou non, les 60 distributions sont
  identiques ; le temps moyen passe de 2,27 s à 1,95 s, écart non établi à cette
  charge. Réglage laissé à sa valeur par défaut.
- **Threads** : `Stockfish Threads` et `Network Threads` restent à 0
  (automatique) : Toby occupe alors environ 4 à 5 cœurs. Aucun gain à
  plusieurs processus Toby en parallèle n'a été mesuré, et la machine de
  mesure n'a pas de cœur libre : l'appel reste séquentiel.

### Réglage retenu pour caissAI

- Produit `Standard` (seul proposé sur CPU), `Display` = `Nibbler`,
  `Rating Source` = `FIDE`, `Time Control` = `Classical` (remplacé par
  l'en-tête PGN `TimeControl` quand il est lisible), `White Rating` et
  `Black Rating` = Elo de chaque camp.
- Appel : `analysis(board, Limit(nodes=1), multipv=500)`. Une limite de temps
  couperait la sortie au bloc provisoire.
- Délai de commande de python-chess porté à 120 s : Toby charge son réseau en
  9,3 s avant le premier `readyok`, ce qui frôle les 10 s par défaut (première
  position à 11,04 s dans la mesure complète ; un essai sur machine chargée a
  dépassé le délai).
- Coût : environ 90 s pour une partie de 40 coups du joueur.
- À `quit`, python-chess ferme Toby sans erreur : le message
  `terminate called without an active exception` n'est pas traité comme un
  échec (aucune exception en fin de mesure).

### Sortie brute de Toby 2.0 (`Display` = `Nibbler`)

Position après 1.e4 e5 (Elo 1199 / 1099, FIDE, Classical). Le moteur émet un
bloc provisoire puis un bloc final, chacun terminé par `node`, la masse des
coups non listés (`toby others <masse> <nombre>`) et un résumé. Les colonnes
après `P` sont omises ; `N` est en cent-millièmes, un coup absent vaut 0.

```text
f1b5  (10  ) N:     138 (+ 0) (P:  0.14%)
c2c3  (9   ) N:     157 (+ 0) (P:  0.16%)
f2f4  (8   ) N:     305 (+ 0) (P:  0.31%)
d1f3  (7   ) N:     316 (+ 0) (P:  0.32%)
d2d3  (6   ) N:     862 (+ 0) (P:  0.86%)
d2d4  (5   ) N:    2679 (+ 0) (P:  2.68%)
d1h5  (4   ) N:    2714 (+ 0) (P:  2.71%)
b1c3  (3   ) N:    7203 (+ 0) (P:  7.20%)
f1c4  (2   ) N:   14103 (+ 0) (P: 14.10%)
g1f3  (1   ) N:   70827 (+ 0) (P: 70.83%)
node  (  1) N:  100000 (+ 0) (P:  0.00%)
toby others 0.0069 19
Toby (provisional): Nf3 70.8% Bc4 14.1% Nc3 7.2% Qh5 2.7% d4 2.7% d3 0.9%
f2f4  (8   ) N:     287 (+ 0) (P:  0.31%)
d1f3  (7   ) N:     291 (+ 0) (P:  0.32%)
d2d3  (6   ) N:     835 (+ 0) (P:  0.86%)
d1h5  (5   ) N:    2540 (+ 0) (P:  2.71%)
d2d4  (4   ) N:    2593 (+ 0) (P:  2.68%)
b1c3  (3   ) N:    7047 (+ 0) (P:  7.20%)
f1c4  (2   ) N:   13767 (+ 0) (P: 14.10%)
g1f3  (1   ) N:   71718 (+ 0) (P: 70.83%)
node  (  1) N:  100000 (+ 0) (P:  0.00%)
toby others 0.0092 21
Toby: Nf3 71.7% Bc4 13.8% Nc3 7.0% d4 2.6% Qh5 2.5% d3 0.8%
```

Ces lignes servent à `test_toby_lecture_probabilites`
(`tests/unit/test_toby.py`).

### Seuils de `!?` recalés sur Toby 2.0

`P_err` (somme des probabilités de Toby des coups perdant au moins 0,20 d'ES,
définition de SPEC-004), sur les 1 200 positions : médiane 0,000, p75 0,016,
p90 0,106, p95 0,206, p99 0,517 ; sur les compliquées : médiane 0,034,
p75 0,150, p90 0,366, p95 0,517. Part des positions au-dessus d'un seuil :
≥ 0,10 : 10,1 % ; ≥ 0,20 : 5,2 % ; ≥ 0,25 : 4,1 % ; ≥ 0,30 : 3,5 % ;
≥ 0,40 : 1,9 %.

- La valeur de départ **0,10** (Toby 1.0 : 4,2 % des positions) sélectionnerait
  10,1 % des positions avec Toby 2.0, soit plus du double. Pour retrouver la
  sélectivité de Maia2 à 0,40 (3,8 %) : **`P_err` ≥ 0,25** (4,1 %).
- Avec la définition de `bin/nags.py` (CAI-004 : coups perdant de 0,10 à
  moins de 0,30 d'ES), le seuil actuel de 0,40 retient 4,8 % des positions
  (≥ 0,45 : 3,5 %) : il reste adapté et n'est pas modifié ici.
- `ΔP_err` (0,25 dans `bin/nags.py`) et le filtre de plausibilité de 0,30 :
  non mesurés. Leur application dans le code reste à CAI-004.

## Conclusion

**Prémisse confirmée**, avec réserves : Toby 1.0 tourne sur CPU sous Linux
sans GPU, à environ 2,4 s par position, et prédit mieux que Maia2 le coup joué
(M1) tout en proposant bien moins de coups naturels qui sont des erreurs graves
(M2). Les réserves sont Toby 2.0 non mesuré, Stockfish 17.1 au lieu de 19,
un sous-ensemble de 1 200 positions de 60 parties d'un même fonds personnel, 106
positions compliquées seulement, et un M3 inexploitable (1 à 3 cas).

### Ce que CAI-002 devra faire

- Appeler Toby en UCI comme décrit dans Constats, avec Stockfish ≥ 19 si
  possible pour retrouver la version validée, et refaire une mesure de contrôle.
- Prévoir environ 95 s par partie de 40 coups pour Toby seul, et le dire à
  l'utilisateur .
- Ne pas supposer que Toby remplace entièrement Maia2 pour les NAGs `?`/`??`
  tant que M3 n'est pas mesuré sur plus de cas : le mesurer sur davantage de
  parties avant de s'en servir comme filtre de « coups loufoques ».
- Rendre configurables (variables d'environnement, jamais en dur) le chemin de
  Toby, du réseau et du clone de Maia-3, et signaler l'avertissement de version
  Stockfish.

### Valeurs de départ pour les seuils de `!?` (SPEC-003)

Les probabilités de Toby sont bien plus basses que celles de Maia2 : la somme
des probabilités d'erreurs graves, `P_err`, dépasse 0,40 dans 46 positions sur
1 200 pour Maia2 mais dans 4 seulement pour Toby (3 sur 106 compliquées).
Le seuil absolu de SPEC-003 (`P_err` ≥ 0,40) serait quasi jamais atteint avec
Toby. Quantiles de `P_err` de Toby (toutes positions) : médiane 0,000,
p75 0,005, p90 0,031, p95 0,077, p99 0,279 ; sur les compliquées : médiane
0,009, p75 0,046, p90 0,181, p95 0,302.

- `P_err(après le coup)` : partir de **0,10** (atteint dans 50 positions sur
  1 200, soit 4,2 %, proche de la sélectivité de 0,40 avec Maia2 : 3,8 %).
- `ΔP_err` et ratio ≥ 2 : non mesurés ici ; garder le ratio de SPEC-003 et
  fixer `ΔP_err` à **0,05** comme valeur provisoire, à recaler sur CAI-002.
- Filtre de plausibilité de 0,30 : non mesuré ; à conserver provisoirement.

## Choix et contraintes

- Version 1.0 mesurée, par cohérence avec la fiche ; la 2.0 n'est pas
  téléchargeable dans ce cadre.
- Référence Stockfish à profondeur fixe 14, pour que les trois modèles soient
  comparés au même jeu de pertes d'ES.
- Aucune donnée personnelle : seuls des agrégats sont publiés.

## Critères d'acceptation

- [ ] Les trois modèles ont M1 à M4 dans `## Mesures`, ou la raison d'un
  manque (M4 de Maia-3 brut).
- [ ] La Conclusion dit « prémisse confirmée » ou « prémisse infirmée » et le
  coût par partie.
- [ ] Aucun fichier de `src`, `tests`, `pyproject.toml` ni `uv.lock` n'a changé.

## Durée d'exécution (CAI-011)

Parties 315 (Daviaud - Talbot) et 316 (Darrigan - Daviaud) de `mes parties.pgn`,
Toby 2.0 et Stockfish 19 du poste de mesure, 4 workers, `--no-comment`. L'en-tête
`Annotator "CaïssAI"` de ces deux parties a été retiré de la copie mesurée, sinon
elles sont ignorées. Les durées sont celles de `process_game`, en secondes.

### Mesure avant (`main`, sans modification)

| Étape | Partie 315 | Partie 316 | Total |
| --- | --- | --- | --- |
| ouverture | 0,7 | 0,6 | 1,3 |
| `get_move_probs` (Toby, 60 + 66 appels) | 110,6 | 146,1 | 256,7 |
| `evaluate_game` (Stockfish, 249 + 282 analyses) | 58,8 | 75,4 | 134,2 |
| `evaluate_candidates` (Toby 16 + 28 appels, Stockfish 55 + 70 analyses) | 192,9 | 630,5 | 823,3 |
| **Partie** | 363,0 | 852,8 | **1 215,8** |

`evaluate_candidates` représente 68 % du temps.

### Mesure après (première exécution, cache vide)

Même commande par le CLI, cache des moteurs vide : 544 s de bout en bout
(−55 % ; 1 217 s avant).

| Étape | Partie 315 | Partie 316 | Total |
| --- | --- | --- | --- |
| ouverture | 1,1 | 0,6 | 1,7 |
| `get_move_probs` (Toby, 60 + 66 appels) | 104,5 | 144,9 | 249,4 |
| `evaluate_game` (Stockfish, 249 + 282 analyses) | 77,8 | 69,6 | 147,4 |
| `evaluate_candidates` (Toby 0 appel, Stockfish 72 + 87 analyses) | 41,8 | 99,8 | 141,6 |
| **Partie** | 225,2 | 315,0 | **540,2** |

Aucun des 44 appels Toby de `evaluate_candidates` n'était nécessaire : aucun coup
joué ne passait les seuils de `P_err`.

### Mesure après (relance, cache plein)

31 s de bout en bout. Toby : 0 appel (60 + 66 réponses lues dans le cache). Stockfish :
0 analyse (94 + 83 positions et 55 + 63 candidats lus dans le cache). Les 31 s restantes
sont le lancement des moteurs, la lecture des fichiers et l'écriture du PGN.

### Annotations

- Première exécution et relance : NAGs identiques, coup par coup (vérifié sur les PGN produits).
- Avant et après : partie 315 identique ; partie 316 identique, sauf un `?!` de plus au
  coup 30 après les modifications. Les causes possibles sont la limitation de `reply_es`
  aux réponses de Toby (changement voulu, signalé dans `CHANGELOG.md` et `log.md`) et la
  profondeur de `get_position_depth`, fondée sur des analyses limitées en temps, donc non
  déterministe d'une exécution à l'autre ; la mesure ne les sépare pas.
- Les NAGs ne varient plus d'une relance à l'autre une fois le cache rempli.

## Seuils des NAGs recalés sur Toby 2.0 (CAI-010)

Mesure sur les 1 200 positions de SPEC-004 (graine `20261125`, 60 parties tirées parmi
322 éligibles), Toby 2.0 (`Rating Source` FIDE, `Time Control` Classical) et Stockfish 19,
profondeur 16, code de CAI-011, un seul processus. 10 positions n'ont qu'un coup légal
(écartées) ; 1 190 mesurées. Les critères sont ceux de `bin/nags.py` ; seule la
probabilité Toby du `!!` est mise de côté.

### `!!` — probabilité Toby du coup joué

17 coups sur 1 190 passent tous les critères Stockfish du `!!`. Leur probabilité Toby,
triée : 0,006 ; 0,031 ; 0,087 ; 0,563 ; 0,609 ; 0,650 ; 0,694 ; 0,701 ; 0,740 ; 0,740 ;
0,744 ; 0,779 ; 0,784 ; 0,844 ; 0,920 ; 0,929 ; 0,955.

| Seuil | `!!` retenus |
| --- | --- |
| 5 % | 2 |
| 10 % | 3 |
| 15 % | 3 |
| 20 % | 3 |

Les 14 autres sont tous au-dessus de 56 % : la répartition est bimodale, rien entre 8,7 %
et 56,3 %. Retenu : `BRILLIANT_HUMAN_PROBA_MAX` = 0,10 (cible de Matthieu ; il reste 3
`!!`, la règle de repli n'a pas à jouer).

Les sept `!!` de la recette (probabilité Toby du coup joué) : 8.Fb3 88,9 %, 23…Dd8 74,5 %,
33…Cf3+ 95,3 %, 25.Dg4 80,2 %, 22.f4 69,4 %, 25.Cf3 98,4 %, 29.Ch4 90,3 %. Tous
perdent leur `!!` (33…Cf3+ compris : faux positif de la fiche). Dans cette mesure,
seuls 33…Cf3+, 22.f4, 25.Cf3 et 29.Ch4 passaient déjà les critères Stockfish.

### `!?` — `P_err`

453 candidats (coup non meilleur, perte ≤ 0,05 d'ES) sur 1 190 positions.

| Quantile | 50 % | 75 % | 90 % | 95 % | 99 % | max |
| --- | --- | --- | --- | --- | --- | --- |
| `P_err` après le coup | 0 | 0,013 | 0,092 | 0,196 | 0,657 | 0,851 |
| `P_err(coup) − P_err(meilleur)` | 0 | 0,001 | 0,045 | 0,140 | 0,630 | |

`!?` retenus (conditions 3 et 4 : seuil absolu, seuil relatif, et écart), sur 453 candidats :

| `P_err` min | écart min | Retenus | Part |
| --- | --- | --- | --- |
| 0,40 (avant) | 0,25 (avant) | 6 | 1,3 % |
| 0,25 | 0,25 | 7 | 1,5 % |
| 0,20 | 0,20 | 9 | 2,0 % |
| 0,15 | 0,15 | 15 | 3,3 % |
| 0,10 | 0,10 | 25 | 5,5 % |
| 0,10 | 0,05 | > 27 | > 6 % |
| 0,05 | 0,05 | > 27 | > 6 % |

Règle (réponse à Q4 de CAI-010) : le couple le plus bas, sur une grille de pas 0,05, qui
retient au plus 6 % des candidats (27 sur 453). Retenu : `SPECULATIVE_P_ERR_MIN` = 0,10 et
`SPECULATIVE_P_ERR_DELTA_MIN` = 0,10 (25 retenus, 5,5 %). `REPLY_LOSS_MIN`, `REPLY_LOSS_SILLY`
et `SPECULATIVE_RATIO_MIN` sont inchangés. Avec Toby, les probabilités se concentrent
sur peu de coups : le seuil de 0,40 de Maia2 ne retenait presque rien.

24.Dg3 : mesuré à 40,4 % de probabilité Toby, il n'est pas candidat `!?` dans cette
mesure (Stockfish le juge meilleur coup ou perdant plus de 0,05 d'ES à profondeur 16) :
il n'est pas `!?` avec les seuils retenus.
