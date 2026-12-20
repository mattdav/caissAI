---
type: ProjectDescription
project: caissAI
updated: 2026-06-28
tags: [python, chess, ai]
---

# CaïssAI

> Annotation automatique de parties d'échecs — ouvertures ECO, NAGs, commentaires en français, résumé GPT.

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3670A0?logo=python&logoColor=ffdd54)](https://www.python.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

---

## Ce que fait CaïssAI

CaïssAI prend un fichier PGN en entrée et produit une version annotée qui :

1. **Identifie l'ouverture** — code ECO et nom depuis la base Lichess (~3 500 ouvertures)
2. **Évalue chaque coup** — Stockfish adapte sa profondeur à la complexité de la position
3. **Mesure la probabilité humaine** — Toby 2.0 (moteur UCI) estime la probabilité qu'un joueur de même niveau joue chaque coup
4. **Attribue des NAGs** — `!!` brillant · `!` bon · `?!` douteux · `?` erreur · `??` gaffe · `!?` intéressant
5. **Commente les coups annotés** — texte en français avec espérances de gain et alternatives
6. **Résume la partie** *(optionnel)* — synthèse en 3 phrases générée par GPT

---

## Prérequis

| Outil | Rôle |
| --- | --- |
| [uv](https://docs.astral.sh/uv/) | Gestionnaire d'environnements Python |
| [Stockfish](https://stockfishchess.org/download/) | Moteur d'analyse UCI |
| Clé API OpenAI | Résumé GPT *(optionnel)* |

---

## Installation

```bash
git clone https://github.com/mattdav/caissAI.git
cd caissAI
uv sync
```

### Configurer

```bash
cp .env.example .env
# Éditer .env
```

| Variable | Obligatoire | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | Oui | Clé API OpenAI |
| `STOCKFISH_PATH` | Oui | Chemin absolu vers l'exécutable Stockfish |
| `CAISSAI_TOBY_PATH` | Oui | Chemin de l'exécutable de Toby 2.0 (moteur UCI, lancé en processus séparé) |
| `CAISSAI_RATING_SOURCE` | Non | `Rating Source` de Toby (défaut : `FIDE`) |
| `CAISSAI_TIME_CONTROL` | Non | Cadence de Toby : `Classical`, `Rapid` ou `Blitz` (défaut : `Classical`). L'en-tête PGN `TimeControl` la remplace quand il est lisible |
| `CAISSAI_OPENAI_MODEL` | Non | Modèle GPT pour le résumé (défaut : `gpt-4.1`) |
| `OPENAI_MODEL` | Non *(dépréciée)* | Ancien nom de `CAISSAI_OPENAI_MODEL`, encore lu en repli avec un avertissement dans les logs |
| `CAISSAI_PGN` | Non | Fichier PGN par défaut, équivaut à `--pgn` |
| `CAISSAI_DATA_DIR` | Non | Dossier `data/` (mode classique). Défaut : `%LOCALAPPDATA%/caissAI/data` |
| `CAISSAI_LOG_DIR` | Non | Dossier des journaux applicatifs. Défaut : `%LOCALAPPDATA%/caissAI/log` |
| `CAISSAI_DEEP_COMMENTS` | Non | Nombre de moments clés commentés par le LLM (défaut : 4 ; 0 = résumé seul, comportement historique). Équivaut à `--deep-comments` |
| `CAISSAI_BATCH_POLL_SECONDS` | Non | Délai entre deux interrogations de l'API Batch avec `--batch` (défaut : 60) |

> `.env` est ignoré par git — ne jamais y committer une vraie clé.

---

## Utilisation

### Mode classique — dossier `input/output`

Déposez vos PGN dans `<CAISSAI_DATA_DIR>/input/` (par défaut
`%LOCALAPPDATA%/caissAI/data/input/` sous Windows), puis :

```bash
uv run caissAI
```

Les parties annotées sont écrites dans `<CAISSAI_DATA_DIR>/output/` sous `<fichier>_vCaïssAI.pgn`.

---

### Mode fichier — sélection précise dans un PGN multi-parties

```bash
# Lister toutes les parties avec leur index
uv run caissAI --pgn "C:/ChessBase/mes parties.pgn" --list

# Annoter la 3ème partie
uv run caissAI --pgn "C:/ChessBase/mes parties.pgn" --games 3

# Annoter plusieurs parties
uv run caissAI --pgn "C:/ChessBase/mes parties.pgn" --games 1 5 12

# Annoter une plage de parties (bornes incluses)
uv run caissAI --pgn "C:/ChessBase/mes parties.pgn" --games 250:266

# Filtrer par joueur (correspondance partielle, insensible à la casse)
uv run caissAI --pgn "C:/ChessBase/mes parties.pgn" --player Dupont

# Choisir le fichier de sortie
uv run caissAI --pgn "C:/ChessBase/mes parties.pgn" --games 3 --output "C:/annotee.pgn"

# Sans résumé GPT (plus rapide)
uv run caissAI --pgn "C:/ChessBase/mes parties.pgn" --games 3 --no-comment

# Écrire les dossiers de faits des moments clés (sans modifier le PGN produit)
uv run caissAI --pgn "C:/ChessBase/mes parties.pgn" --games 3 --moments-json "C:/moments.json"
```

Par défaut, les parties annotées sont **écrites dans le fichier source** (mode append). Utilisez `--output` pour choisir un fichier séparé.

### Toutes les options

| Option | Description |
| --- | --- |
| `--pgn CHEMIN` | Fichier PGN source |
| `--output CHEMIN` | Fichier de sortie (défaut : fichier source) |
| `--games N [N …]` | Indices 1-basés des parties à annoter, isolés ou en plage (`250:266`) |
| `--player NOM` | Filtre par nom de joueur |
| `--list` | Liste numérotée des parties et quitte |
| `--no-comment` | Désactive tout appel GPT (résumé et commentaires qualitatifs) |
| `--deep-comments K` | Nombre de moments clés commentés par le LLM en un seul appel par partie, résumé compris (défaut 4, `CAISSAI_DEEP_COMMENTS` ; 0 = comportement historique) |
| `--batch` | Envoie les parties par l'API Batch d'OpenAI (tarif réduit, réponse sous 24 h) ; exige K > 0 et pas de `--no-comment` ; les parties sont écrites une fois le lot terminé |
| `--moments-json FICHIER` | Écrit en JSON les dossiers de faits des moments clés (6 au plus par partie, K avec les commentaires qualitatifs, voir ci-dessous) ; le PGN produit est inchangé |
| `--no-engine-cache` | Ne lit ni n'écrit le cache disque des moteurs (`<CAISSAI_DATA_DIR>/cache/engines/` : réponses de Toby et analyses de Stockfish, par position, réglages et version du moteur) |
| `--workers N` | Workers CPU (défaut : moitié des CPUs) |

### Banc d'évaluation (`caissAI-banc`)

Compare les NAGs de caissAI à ceux d'un annotateur, sur la ligne principale et hors théorie d'ouverture (SPEC-005) :

```bash
uv run caissAI-banc --reference <PGN ou dossier> --sortie <dossier> [--elo-defaut 2500]
```

Écrit `accord.json`, `accord.md` (trouvés, manqués, inventés par NAG) et `ecarts.md` dans `--sortie`. Reprenable partie par partie. Les PGN de référence restent hors du dépôt (`data/` est ignoré par git).

### Revue en aveugle des commentaires (`caissAI-revue`)

Prépare la comparaison, en aveugle, des commentaires d'un annotateur et de ceux de caissAI (SPEC-005) :

```bash
uv run caissAI-revue --reference <PGN> --caissai <PGN produit par caissAI> --sortie <dossier> [--moments 12] [--graine N]
uv run caissAI-revue --scores <dossier>
```

La première commande écrit `feuille.md` (commentaires A et B anonymes, grille de SPEC-003) et `cle.json` ; la seconde lit la feuille remplie et écrit `scores.md`. Aucun appel au LLM.

---

## Exemple de sortie

```pgn
[ECO "C50"]
[Opening "Italian Game"]
[Annotator "CaïssAI"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 { C50 Italian Game }
4. d3?! { Espérance de gain pour les blancs : -5.32%. }
  ( 4. c3 { Meilleure variante. } )
4... Nf6 5. O-O!! { Un coup brillant qui n'avait que 4.20% de probabilité
d'être joué… }
*  { Espérance de gain pour les blancs : 62.14% - Les blancs ont bien géré
l'ouverture… }
```

---

## Pipeline d'analyse

```text
PGN brut
  │
  ▼  classify_opening()       → ECO + nom dans les headers, commentaire du dernier coup théorique
  ▼  extract_game_data()      → DataFrame : nœud, coup, ELO, coup forcé, coup zéro
  ▼  get_move_probs()         → Toby : probabilité de chaque coup pour ce niveau ELO
  ▼  evaluate_game()          → Stockfish en parallèle (ThreadPoolExecutor)
       └─ get_position_depth() → 2 analyses rapides pour mesurer la complexité
       └─ get_eval()           → analyse finale à la profondeur calculée
  ▼  _build_analysis_columns() → alignement contexte : coup précédent (shift+1), adversaire (shift-1)
  ▼  get_nags()               → classification par delta ES et magnitude d'avantage
  ▼  get_comment()            → commentaire textuel en français
  ▼  df_to_pgn()              → reconstruction du Game avec NAGs, commentaires, variantes
  ▼  moments.build_moments() (--moments-json) → dossiers de faits des moments clés
  ▼  llm_comments (opt)       → un appel LLM : commentaires des K moments + résumé en 3 phrases
  ▼  summarise_game() (opt)   → résumé seul si --deep-comments 0
  │
  ▼
PGN annoté
```

### Formule Oracle — Espérance de gain

```text
coefficient = elo × −0.00000274 + 0.00048
ES = 0.5 + 0.5 × (2 / (1 + exp(coefficient × centipawns)) − 1)
```

Plus l'ELO est élevé, plus la courbe est abrupte.

### Classification des coups

| Condition | NAG |
| --- | --- |
| Delta ES ≤ −0.20 **et** delta avantage ≥ 3 | `??` Gaffe |
| Delta ES ≤ −0.20 **ou** (≤ −0.10 et delta ≥ 2) | `?` Erreur |
| Delta ES ≤ −0.05 et delta ≥ 1 | `?!` Douteux |
| ES > 0.5, proba ≤ 20 %, coup zéro, +ES ≥ 0.20 vs likeliest | `!!` Brillant |
| +ES ≥ 0.10 sur 2 coups, delta ≥ 2 | `!` Bon coup |
| ES > 0.5, prochain coup adverse probable et mauvais | `!?` Intéressant |

### Moments clés (`--moments-json`)

Pour chaque partie, caissAI retient au plus 6 moments (`MOMENTS_K` dans
`bin/moments.py`), un par fenêtre de 3 coups du même joueur (fenêtre désactivée en ouverture,
coups 1 à 15), selon cinq signaux : annotation (`?!` `?` `??` déjà présents dans le PGN source, toujours candidats), erreur (`?!` `?` `??` calculés), choix de reprise entre un pion et une pièce,
coup naturel (le coup le plus probable selon Toby perd au moins 0,10 d'espérance
de gain), tournant (plus forte variation de la partie). Les erreurs tactiques
(écart de matériel sur les 6 premiers demi-coups de la variante de Stockfish ; un échange n'est pas une tactique) et les positions pliées
(espérance de gain du meilleur coup ≥ 0,80 ou ≤ 0,20) sont écartées ; les erreurs
positionnelles et l'ouverture sont favorisées, et le dossier d'une erreur donne la
punition adverse. Avec `--player`, seul le
camp du joueur est examiné. Chaque moment reçoit un dossier de faits calculé
localement (Stockfish MultiPV 3, structure de pions, avantage d'espace et échange en avantage d'espace, cases clés, pièces qui perdent
un défenseur ou une retraite, menace adverse, coup naturel et sa réfutation) ;
aucun appel à un LLM pour ce fichier. Sans l'option, rien n'est calculé en plus.

### Commentaires qualitatifs (`--deep-comments`)

Par défaut (K = 4), un seul appel LLM par partie rédige le commentaire des K moments clés
et le résumé en 3 phrases, à partir des dossiers de faits. La réponse suit un schéma JSON
strict, puis est vérifiée localement : un commentaire qui cite une séquence de coups
illégale ou absente du dossier, ou une évaluation à plus de ±0,05 du dossier, est rejeté
(avertissement dans les logs) et le commentaire chiffré est conservé. Un commentaire est
placé sur le coup (il remplace alors le commentaire chiffré) ou dans une variante.
Chaque réponse valide est mise en cache dans `<CAISSAI_DATA_DIR>/cache/` (un JSON par
partie, clé : PGN, K, camp analysé, version du prompt) : relancer ne rappelle pas l'API.
`--no-comment` supprime tout appel, `--deep-comments 0` rétablit le résumé seul.
Une réponse inexploitable donne l'annotation chiffrée sans résumé, sans cache.

Le PGN produit part de la partie du joueur : ses commentaires, NAGs et variantes
sont conservés, caissAI y ajoute les siens (son commentaire suit celui du joueur,
séparé par ` — ` ; son NAG et sa variante ne sont posés que si le joueur n'a pas
annoté le coup ou n'a pas écrit de variante qui commence par le même coup). Une
partie dont l'en-tête `Annotator` vaut `CaïssAI` est ignorée avec un avertissement.

### Poser ses questions

Une question écrite par le joueur dit ce qu'il croyait et où sa compréhension
décroche : caissAI y répond toujours. Dans ChessBase, écrire en commentaire du coup,
après la balise `Q:`, la question ; la balise doit ouvrir le commentaire (espaces en
tête ignorés) et porter sur un coup de la ligne principale. Exemple, partie 315 :

```text
7.h3 {Q: j'ai joué 7.h3 pour éviter 7.c3 Fg4, pourquoi Fg4 n'était-il pas une vraie
menace ici ?} (7.c3 Fg4)
```

La variante `7.c3 Fg4` est la ligne que le joueur veut voir discutée : caissAI
l'analyse (Stockfish MultiPV 3 sur sa position finale) et le LLM peut la citer et la
juger. Au plus 3 lignes par question (variantes du coup, ou de la réponse adverse) ;
les suivantes sont ignorées avec un avertissement. La réponse dit d'abord ce que
demandait la position, puis répond aux hypothèses du joueur et dit quand elles sont
fausses ; elle est ajoutée après la question dans le commentaire du coup, séparée
par ` — ` (150 à 300 mots). Une réponse rejetée par la vérification est
redemandée une fois ; sinon le coup garde la question suivie de « Réponse rejetée
par la vérification ».

Un coup questionné est toujours commenté, même tactique ou dans une partie pliée, quel
que soit le camp (même avec `--player`). Les questions ne comptent pas dans K : avec
au moins K questions, seules elles sont commentées ; sinon la sélection automatique
complète jusqu'à K moments. Avec `--deep-comments 0`, seules les questions sont
commentées. Avec `--no-comment`, aucun appel : les questions restent dans le PGN, sans
réponse. Une balise `Q:` dans une variante est ignorée (avertissement). Modifier une
question invalide le cache de la partie.

---

## Architecture

```text
src/caissAI/
├── __main__.py              # CLI argparse — modes input/output et --pgn
├── bin/
│   ├── game_analyzer.py     # Pipeline complet (process_game et sous-fonctions)
│   ├── questions.py         # Questions du joueur (balise Q:) et lignes à discuter
│   ├── moments.py           # Sélection des moments clés et dossiers de faits
│   ├── paths.py             # Résolution CAISSAI_DATA_DIR / CAISSAI_LOG_DIR / CAISSAI_PGN
│   ├── position_facts.py    # Faits de position purs (pions, cases, pièces)
│   └── utils.py             # I/O PGN, helpers (get_es, get_advantage…)
└── config/
    └── lichess_eco.parquet  # Base ECO Lichess (~3 500 ouvertures, packagée)
```

`data/` (`input/`/`output/`) et les journaux applicatifs vivent hors du
package installé, sous `%LOCALAPPDATA%/caissAI/` par défaut (voir
`CAISSAI_DATA_DIR`/`CAISSAI_LOG_DIR` ci-dessus) : une réinstallation ne les
efface jamais.

Toby 2.0 (<https://toby.tribychess.org>) est installé à part et lancé en
processus séparé (AGPL v3, aucun de ses codes n'est embarqué) :
`CAISSAI_TOBY_PATH` désigne son exécutable. Il prédit les coups pour le
classement de chaque camp, la source de classement (`CAISSAI_RATING_SOURCE`,
défaut `FIDE`) et la cadence (`CAISSAI_TIME_CONTROL`, défaut `Classical` ;
l'en-tête PGN `TimeControl` la remplace quand il est lisible). Sur CPU, compter
environ 90 s de Toby pour une partie de 40 coups du joueur (SPEC-004).

---

## Utilisation conjointe avec chess_coach

[chess_coach](https://github.com/mattdav/chess_coach) consomme les PGN
**déjà annotés par CaïssAI** (NAGs, variations) pour générer un plan
d'entraînement — il ne relance ni Toby ni Stockfish.

- Flux typique : `caissAI --pgn parties.pgn` (annotation) puis
  `chess_coach --pgn parties.pgn` (coaching) sur le même fichier.
- chess_coach résout la base d'ouvertures Lichess (`lichess_eco.parquet`)
  directement dans le dossier `config/` de CaïssAI via
  `CAISSAI_CONFIG_PATH` (détection automatique par défaut si les deux
  projets sont clonés côte à côte) — ne pas dupliquer ce fichier dans
  chess_coach.
- Les deux projets peuvent partager un même `.env` : leurs préfixes ne
  se recouvrent pas (`CAISSAI_*` ici, `CHESS_COACH_*`/`ANTHROPIC_*`/
  `LICHESS_TOKEN`/`PLAYER_*` côté chess_coach).

---

## Développement

```bash
uv run pytest                 # Tests + couverture (seuil 80 %)
uv run mypy src/              # Vérification des types (strict)
uv run ruff check src/        # Linting
uv run ruff format src/       # Formatage
```

---

## Auteur

[@mattdav](https://github.com/mattdav)

---

## Changelog

### [Unreleased]

#### Ajouts

- **CLI `--no-engine-cache`**, cache disque des moteurs sous `<CAISSAI_DATA_DIR>/cache/engines/` (réponses de Toby, analyses de Stockfish) : une relance sur les mêmes parties ne rappelle aucun moteur ; durées par étape et tokens LLM journalisés en INFO ; Toby n'est plus appelé après le meilleur coup que si le coup joué passe les seuils de `P_err` (CAI-011). **Changement d'annotation** : `reply_es` n'évalue plus que les réponses de Toby et la meilleure réponse de Stockfish, ce qui peut déplacer à la marge un `P_err` ou un `!?`.
- **CLI `--deep-comments K` / `--batch`**, variable `CAISSAI_DEEP_COMMENTS` : un appel LLM par partie rédige les commentaires des K moments clés et le résumé (remplace `summarise_game` par défaut), sortie JSON vérifiée localement, cache par partie, API Batch en option. Seconde moitié de SPEC-003 (CAI-006). **Changement de comportement d'annotation** : avec K = 4 par défaut, le commentaire de certains coups est remplacé (toujours sur le coup joué, en formulation neutre « les Blancs »/« les Noirs ») et, pour ces coups, la variante chiffrée est remplacée par la ligne citée par le commentaire (une seule variante) ; `--deep-comments 0` rétablit l'ancien résultat.

- **CLI `--moments-json`** : sélection des moments clés d'une partie (erreur, choix de reprise, coup naturel, tournant) et dossier de faits par moment, écrits en JSON ; le PGN produit est inchangé. Première moitié de SPEC-003 (CAI-005), sans appel LLM.
- **CLI `--pgn` / `--games` / `--player` / `--list` / `--no-comment`** : annotation directe dans n'importe quel fichier PGN multi-parties, sans passer par `data/input/`. `--list` affiche la liste numérotée sans nécessiter de clé API ; `--games` sélectionne les parties par index 1-basé, isolé ou en plage inclusive (`--games 250:266`) ; `--player` filtre par nom de joueur ; `--output` choisit le fichier de sortie (défaut : fichier source en mode append).
- **`python-dotenv`** : dépendance runtime ajoutée ; `types-python-dotenv` ajouté dans les stubs de lint.

#### Modifications

- **`OPENAI_MODEL` → `CAISSAI_OPENAI_MODEL`** : convention de préfixage `CAISSAI_` pour les variables propres au projet (cohérence avec `CAISSAI_PGN`/`CAISSAI_DATA_DIR`/`CAISSAI_LOG_DIR`). `OPENAI_MODEL` reste lue en repli (avec avertissement dans les logs) pour ne pas casser les `.env` existants.
- **Migration `config.cfg` → `.env`** : `configparser` supprimé ; `OPENAI_API_KEY`, `STOCKFISH_PATH` et `OPENAI_MODEL` lus via `os.environ` après `load_dotenv()`. Le chemin du `.env` est résolu par `find_dotenv(usecwd=True)` puis fallback sur la racine du package.
- **`OPENAI_MODEL` externalisé** : la constante `_OPENAI_MODEL` retirée de `game_analyzer.py` ; le modèle est propagé par injection dans `process_game()` et `summarise_game()`.
- **Corrections beartype** : `get_nags()` — `next_likeliest_move_score: PovScore | None` ; `get_comment()` — `next_likeliest_move: Move | None` avec guard sur `NAG_SPECULATIVE_MOVE`.
