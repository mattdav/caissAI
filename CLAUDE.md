---
type: ProjectStandards
project: caissAI
updated: 2026-08-24
tags: [python, chess, ai]
---

# CLAUDE.md

Ce fichier guide Claude Code lors du travail sur ce dépôt.

## Ce que fait caissAI

CaïssAI prend un fichier PGN en entrée et produit une version annotée qui :

1. Identifie l'ouverture (code ECO + nom) depuis la base Lichess (~3 500 ouvertures)
2. Évalue chaque coup avec Stockfish (profondeur adaptée à la complexité de la position)
3. Mesure la probabilité humaine de chaque coup avec Toby 2.0 (moteur UCI imitant un joueur du même niveau, lancé en processus séparé)
4. Attribue des NAGs (`!!` `!` `?!` `?` `??` `!?`) selon la formule d'espérance de gain d'Oracle
5. Commente les coups annotés en français (espérance de gain, alternatives)
6. Un seul appel LLM par partie rédige les commentaires des K moments clés (`--deep-comments`, défaut 4) et le résumé en 3 phrases, vérifiés localement, mis en cache *(optionnel, désactivable avec `--no-comment`)*

## Commandes CLI

```bash
uv run caissAI                                    # mode data/input -> data/output
uv run caissAI --pgn "parties.pgn" --list         # liste numérotée, sans clé API/Stockfish requis
uv run caissAI --pgn "parties.pgn" --games 3
uv run caissAI --pgn "parties.pgn" --games 1 5 12
uv run caissAI --pgn "parties.pgn" --games 250:266    # plage inclusive
uv run caissAI --pgn "parties.pgn" --player Dupont
uv run caissAI --pgn "parties.pgn" --output "annotee.pgn"
uv run caissAI --pgn "parties.pgn" --no-comment
uv run caissAI --pgn "parties.pgn" --games 3 --moments-json moments.json
uv run caissAI --pgn "parties.pgn" --deep-comments 3   # 0 = résumé seul
uv run caissAI --pgn "parties.pgn" --batch               # API Batch
uv run caissAI --pgn "parties.pgn" --no-engine-cache    # ni lecture ni écriture du cache des moteurs
```

Sans `--pgn` (ni `CAISSAI_PGN`) : mode classique, traite tous les PGN de
`<CAISSAI_DATA_DIR>/input/`, écrit dans `<CAISSAI_DATA_DIR>/output/`.
Avec `--pgn` : traite les parties sélectionnées du fichier indiqué, écrit en
mode append dans le fichier source sauf `--output` explicite.

`--list` sort avant toute validation des variables d'environnement — ne
nécessite ni `OPENAI_API_KEY` ni `STOCKFISH_PATH`.

## Architecture

```text
src/caissAI/
├── __main__.py              # CLI argparse, résolution env, deux modes d'exécution
├── bin/
│   ├── annotator.py         # Orchestration haut niveau (les 2 modes d'exécution)
│   ├── game_analyzer.py     # Pipeline d'analyse (process_game et sous-fonctions)
│   ├── engine_cache.py      # Cache disque des moteurs (<CAISSAI_DATA_DIR>/cache/engines/) et compteurs d'appels
│   ├── durees.py            # Durées par étape de process_game (INFO)
│   ├── nags.py              # Critères `!?` (P_err) et `!!` (Stockfish seul), seuils nommés
│   ├── llm_comments.py      # Commentaires qualitatifs : requête, vérification, cache, Batch
│   ├── moments.py           # Moments clés (score, sélection, dossiers de faits)
│   ├── paths.py             # Résolution CAISSAI_DATA_DIR / CAISSAI_LOG_DIR / CAISSAI_PGN
│   ├── position_facts.py    # Faits de position purs (FEN/coups en entrée)
│   ├── questions.py         # Questions du joueur (balise Q:) et leurs lignes
│   └── utils.py             # I/O PGN, parsing --games, helpers (get_es, get_advantage…)
├── banc/                    # Commande `caissAI-banc` : accord des NAGs avec un annotateur (SPEC-005)
└── config/
    └── lichess_eco.parquet  # Base ECO Lichess, ressource packagée (jamais écrite)
```

`data/` (`input/`/`output/`) et les journaux applicatifs vivent hors du
package installé, sous `%LOCALAPPDATA%/caissAI/` par défaut (voir
`CAISSAI_DATA_DIR`/`CAISSAI_LOG_DIR` plus bas) : une réinstallation ou un
`uv tool upgrade` ne les efface jamais. `config/lichess_eco.parquet` reste
packagé via `utils.get_folder_path("config")` — c'est une ressource de
référence livrée avec le code, jamais écrite à l'exécution.

## Pipeline d'exécution

```text
annotator.comment_games_from_file() / comment_game_from_input_dir()
  │  questions.read_questions()  (balise Q:, avant clean_game) ; l'analyse travaille sur
  │  une copie nettoyée de la partie du joueur (utils.copy_game + clean_game)
  │
  ▼  game_analyzer.classify_opening()       -> Game   (headers ECO/Opening, commentaire dernier coup théorique)
  ▼  game_analyzer.extract_game_data()      -> DataFrame  (nœud, coup, ELO, coup forcé)
  ▼  game_analyzer.get_move_probs()         -> DataFrame  (Toby : proba du coup joué vs coup le plus probable)
  ▼  game_analyzer.evaluate_game()          -> DataFrame  (Stockfish en parallèle, ThreadPoolExecutor)
       └─ get_position_depth()              -> int        (2 analyses rapides pour mesurer la complexité)
       └─ get_eval()                        -> PovScore    (analyse finale à la profondeur calculée)
  ▼  _build_analysis_columns()              -> DataFrame  (alignement contexte : shift+1 coup précédent, shift-1 adversaire)
  ▼  game_analyzer.get_nags()               -> list[int]  (classification par delta ES + magnitude d'avantage)
  ▼  moments.build_moments() (--moments-json) -> list[dict] (dossiers de faits ; PGN inchangé)
  ▼  game_analyzer.get_comment()            -> str        (commentaire textuel en français)
  ▼  game_analyzer.df_to_pgn()              -> Game       (reconstruction : NAGs, commentaires, variations)
       └─ comment_end()                     -> str        (commentaire sur le dernier nœud)
  ▼  llm_comments (K>0 ou questions, opt.)  -> Game       (1 appel : commentaires des K moments + questions + résumé ; cache)
  ▼  game_analyzer.summarise_game() (K=0)   -> Game       (appel GPT, synthèse 3 phrases en commentaire final)
  ▼  utils.merge_annotations()              -> Game       (annotations de caissAI ajoutées à la partie du joueur)
  │
  ▼
PGN du joueur annoté
```

### Formule Oracle — Espérance de gain (`utils.get_es`)

```text
coefficient = elo × −0.00000274 + 0.00048
ES = 0.5 + 0.5 × (2 / (1 + exp(coefficient × centipawns)) − 1)
```

Plus l'ELO est élevé, plus la courbe est abrupte.

### Classification des coups (`game_analyzer.get_nags`)

| Condition | NAG |
| --- | --- |
| Delta ES ≤ −0.20 **et** delta avantage ≥ 3 | `??` Gaffe |
| Delta ES ≤ −0.20 **ou** (≤ −0.10 et delta ≥ 2) | `?` Erreur |
| Delta ES ≤ −0.05 et delta ≥ 1 | `?!` Douteux |
| Stockfish seul (`nags.is_brilliant`) : coup à ≤ 0.02 d'ES du meilleur, écart ≥ 0.15 avec le 2e coup (MultiPV 2), probabilité Toby du coup joué ≤ 0.10 (CAI-010), ES ≥ 0.5 (ou gain ≥ 0.20 sur le 2e coup), et sacrifice, coup tranquille ou coup absent de l'analyse rapide | `!!` Brillant |
| +ES ≥ 0.10 sur 2 coups, delta ≥ 2 | `!` Bon coup |
| `P_err` (`nags.is_speculative`) : coup à ≤ 0.05 d'ES du meilleur, `P_err` après le coup − `P_err` après le meilleur coup ≥ 0.10, `P_err` ≥ 0.10 (CAI-010), réponse adverse la plus probable perdante ⇒ ≥ 2× la 2e, réponses perdant ≥ 0.30 d'ES écartées | `!?` Piégeux |

`P_err` est la somme des probabilités Toby des réponses adverses qui perdent au
moins 0.10 d'ES (et moins de 0.30) par rapport à la meilleure réponse. Les seuils
sont des constantes nommées de `bin/nags.py`. La colonne `move_probs` (distribution
complète de Toby ; un coup absent vaut 0) doit être conservée par `get_move_probs`.

## Modules — détail

### `__main__.py`

- `main()` — parse les arguments, charge `.env` (`find_dotenv(usecwd=True)`,
  repli sur la racine du package), résout `config/`, `CAISSAI_LOG_DIR`,
  `CAISSAI_TOBY_PATH`, puis bascule entre mode `--pgn` et mode dossier
  `input/output`.
- `--list` sort avant toute validation d'env (ni clé API ni Stockfish requis).
- Résolution `OPENAI_MODEL` → `CAISSAI_OPENAI_MODEL` : si la variable
  historique `OPENAI_MODEL` est renseignée, un `logger.warning` est émis ;
  `CAISSAI_OPENAI_MODEL` est prioritaire, défaut `"gpt-4.1"`.

### `bin/paths.py`

- `default_state_dir() -> Path` — `%LOCALAPPDATA%/caissAI` (Windows) ou
  `~/.local/share/caissAI` ailleurs.
- `resolve_path(cli_value, env_var, default) -> Path` — précédence
  CLI > variable d'environnement > défaut ; ne crée ni ne vérifie rien.
- `resolve_data_dir()`, `resolve_log_dir()`, `resolve_pgn_path()` —
  spécialisations pour `CAISSAI_DATA_DIR`, `CAISSAI_LOG_DIR`, `CAISSAI_PGN`.
  `resolve_pgn_path()` seul peut renvoyer `None` (mode dossier classique).
- `resolve_toby_path(cli_value=None) -> str` — `CAISSAI_TOBY_PATH`, sans
  défaut (obligatoire hors `--list`) ; chemin d'exécutable ou commande de
  lancement, ni développé ni vérifié ici.

### `bin/toby.py`

- `TobyEngine` — Toby 2.0 ouvert comme moteur UCI (`launch`, `move_probs`,
  `close`, usage en `with`), réutilisé d'une position à l'autre. Il fixe
  `Display=Nibbler`, `Rating Source`, puis par position `White Rating`,
  `Black Rating` (selon le camp, pas selon le trait) et `Time Control`.
  Aucun code de Toby n'entre dans caissAI (AGPL v3) : seulement le protocole UCI.
- `read_distribution(lines)` — lit le **dernier** bloc `info string` (le
  premier est provisoire) ; un coup absent a une probabilité nulle.
- `time_control_from_header` — `TimeControl` PGN → `Classical`/`Rapid`/`Blitz`,
  `None` si illisible. `launch_command` — résout `CAISSAI_TOBY_PATH`.
- Limite `nodes=1` + `multipv=500` : une limite de temps couperait la sortie
  au bloc provisoire. `launch` porte le délai de commande à `ENGINE_TIMEOUT_SECONDS`
  (Toby charge son réseau en ~10 s avant le premier `readyok`).

### `banc/` (commande `caissAI-banc`)

- `caissAI-banc --reference <PGN ou dossier> --sortie <dossier> [--elo-defaut 2500]` : NAGs
  de la ligne principale de l'auteur (`comparaison.author_nags`), hors théorie
  (`theory_ply`), contre ceux de `process_game(facts_out=...)`, sans commentaire LLM.
  Sorties `accord.json`, `accord.md`, `ecarts.md` ; une ligne JSON par coup, reprenable par partie.
- `nags.brilliant_criteria` et `nags.speculative_criteria` exposent les critères un à un ;
  `is_brilliant` et `is_speculative` en sont le `all(...)`.
- `caissAI-revue --reference <PGN> --caissai <PGN caissAI> --sortie <dossier> [--moments 12] [--graine N]`
  (`banc/revue.py`, SPEC-005) : `feuille.md` (commentaires A/B anonymes, grille de SPEC-003) et
  `cle.json` ; `caissAI-revue --scores <dossier>` écrit `scores.md`. Aucun appel LLM ; feuille, clé et
  extraits d'annotateur restent hors dépôt.
- **Les PGN de référence ne sont jamais copiés dans le dépôt**, ni en entier ni en extrait
  (droit d'auteur) : les tests utilisent des PGN synthétiques, `data/` est ignoré par git.

### `bin/engine_cache.py` et `bin/durees.py`

- `EngineCache(root)` — un JSON par entrée, écriture atomique (fichier temporaire puis
  `os.replace`), fichier illisible ou clé différente = défaut de cache. `memoized` l'applique ;
  `open_engine_cache(disabled)` vise `resolve_data_dir()/cache/engines` (`--no-engine-cache` : `None`).
  Clé Toby : FEN, White/Black Rating, Rating Source, Time Control, `id name`. Clé Stockfish
  (`evaluate_position`, `reply_es`, `brilliance_facts`) : FEN, paramètres, identité du moteur.
- `analyse(engine, board, limit, **kw)` compte les appels ; `GameTimer.step(nom)` journalise
  durée et appels par étape, `summary()` la synthèse de la partie.
- `reply_es` : `multipv=1` pour la meilleure réponse, puis `searchmoves` limité aux réponses de Toby.
  Toby n'est appelé après le meilleur coup que si le coup joué passe `passes_p_err_thresholds`.

### `bin/utils.py`

- `read_pgn`, `write_game_to_pgn` — I/O bas niveau sur fichiers PGN.
- `read_games_from_file(pgn_path) -> list[Game]` — lit toutes les parties
  d'un fichier PGN multi-parties (tolérant aux erreurs d'encodage).
- `parse_game_indices(tokens) -> list[int]` — parse `--games`, accepte
  indices isolés (`"184"`) et plages inclusives (`"250:266"`), mélangeables ;
  lève `ValueError` sur token invalide ou plage décroissante. Résultat trié
  et dédupliqué. Pattern identique à
  `chess_coach/bin/pgn_collector.py::parse_game_indices` (dupliqué
  volontairement, pas de package partagé pour l'instant — voir Points
  d'attention).
- `select_games(games, indices, player) -> list[tuple[int, Game]]` — filtre
  par indices 1-basés et/ou nom de joueur (correspondance partielle,
  insensible à la casse, White ou Black).
- `list_games(games) -> None` — affiche la liste numérotée (`--list`).
- `get_es`, `get_advantage`, `get_nag_advantage`, `classify_epd` —
  helpers de classification, décorés `@cached` (mémoïsation via `memoization`).
- `get_folder_path(folder_name) -> Path` — résout un sous-dossier packagé
  via `__file__` ; réservé aux ressources jamais écrites à l'exécution
  (`config/`). Les dossiers d'état runtime (`data/`, `log/`) passent par
  `bin/paths.py`, pas par cette fonction.
- `clean_game`, `clean_previous_variations`, `set_game_length` — helpers
  de manipulation de `chess.pgn.Game`/`GameNode`.

### `bin/game_analyzer.py`

- `process_game(...)` — orchestre le pipeline complet décrit ci-dessus.
- `classify_opening`, `extract_game_data`, `get_move_probs`, `evaluate_game`,
  `get_position_depth`, `get_eval`, `get_nags`, `get_comment`, `df_to_pgn`,
  `comment_end`, `summarise_game` — voir le diagramme de pipeline.
- Évaluation Stockfish parallélisée via `ThreadPoolExecutor` : chaque worker
  ouvre sa propre instance moteur.
- Commentaires numérotés (`#4`–`#19`) dans le fichier : renvoient à des
  correctifs/issues résolus historiquement — utile pour comprendre le
  "pourquoi" d'un choix d'implémentation avant de le modifier.

### `bin/position_facts.py`

Fonctions pures (FEN et coups UCI en entrée, dictionnaires en sortie) :
`pawn_structure` (isolés, doublés, arriérés, passés, îlots, colonnes ouvertes et
semi-ouvertes, cases trouées), `square_control` (attaquants/défenseurs),
`recapture_choice` (choix de reprise), `lost_support` (défenseurs et cases de
retraite perdus après un coup), `piece_facts` (fous bloqués, pièces non défendues), `space` (cases de la moitié
adverse contrôlées par chaque camp, avantage d'espace).

### `bin/questions.py`

- `read_questions(game) -> list[Question]` — commentaires de la ligne principale
  qui commencent par `Q:` ; `Q:` hors ligne principale ignoré (avertissement).
  Chaque `Question` porte ses `lignes` (`PlayerLine`) : variantes du coup et de la
  réponse adverse, ligne principale seule, `PLAYER_LINES_MAX = 3`.
- `moments.build_moments(..., questions=)` — un coup questionné est toujours un
  moment (tous camps, même tactique ou plié), hors quota K ; `question` dans le
  dossier (`texte`, `lignes_du_joueur` analysées en MultiPV 3). `process_game` remonte
  le départ de l'analyse jusqu'au coup questionné si l'ouverture théorique le couvre.
- `utils.merge_annotations` — le PGN produit part de la partie du joueur (commentaire
  suivi de celui de caissAI par ` — `, NAG et variantes du joueur prioritaires).

### `bin/llm_comments.py`

- `resolve_deep_comments(cli_value)` — CLI > `CAISSAI_DEEP_COMMENTS` > 4 ; `ValueError` si invalide.
- `build_request`, `parse_response`, `request_comments` — requête Responses (schéma JSON strict,
  préfixe stable en `instructions`) ; `parse_response` rejette ligne illégale ou absente du dossier,
  évaluation hors ±0,05, commentaire vide ; `idee_cle` trop longue et `theme` hors liste sont ignorés.
- `complete_result` — vérifie, redemande une fois chaque moment questionné rejeté ou absent
  (appel direct, aussi en Batch), puis met en cache seulement un résultat sans moment manquant ;
  un second échec donne `Réponse rejetée par la vérification : <défaut>.` sur le coup.
- Dossier : `suite_de_la_partie` (coups réellement joués) est la seule description de la partie ;
  le reste est de l'analyse. `PROMPT_VERSION` 4.
- `cache_key` (PGN, K, camp, modèle, version du prompt), `load_cache`, `save_cache` — un JSON par partie sous `<CAISSAI_DATA_DIR>/cache/`.
- `apply_comments` — commentaire sur le coup joué, une seule variante (`lignes[0].pv`,
  remplace la chiffrée), résumé en fin de partie.
- `run_batch`, `finish_pending` — API Batch (`--batch`).
- Exemples de référence (deux réponses à des questions) : `config/commentaire_reference.txt` (ressource packagée).

### `bin/moments.py`

- `MOMENTS_K = 6` ; `annotated_plies` (NAGs `?!` `?` `??` du PGN source, lus avant
  `clean_game`, signal `annotation`) ; `score_plies` (signaux : annotation, erreur,
  choix de reprise, coup naturel, tournant ; erreurs tactiques `is_tactical` et parties pliées
  `is_decided` écartées, bonus d'ouverture, de structure et d'espace `is_space_exchange`), `select_moments` (au
  plus K, un par fenêtre de 3 coups du même joueur, sauf en ouverture),
  `build_moments` (3K candidats, `punition` dans le dossier d'une erreur) (dossiers de faits ; Stockfish MultiPV 3 et menace
  par coup nul uniquement sur les moments retenus), `write_moments_json`.
  **Modifie la sélection des moments, pas l'annotation du PGN.**
- Le coup naturel est `likeliest_move`, sa réfutation `likeliest_move_eval` :
  aucune évaluation supplémentaire. `process_game(moments_out=...)` ne modifie
  pas le PGN produit.

### `bin/annotator.py`

- `comment_games_from_file(pgn_path, output_path, config_path, engine_path,
  toby, n_workers, openai_client, comment, openai_model, indices,
  player)` — mode `--pgn` : lit un PGN multi-parties, filtre via
  `select_games`, traite chaque partie retenue avec un `try/except` par
  partie (avertissement et passage à la suivante en cas d'échec), écrit en
  mode append.
- `comment_game_from_input_dir(data_path, config_path, engine_path,
  toby, n_workers, openai_client, comment, openai_model)` — mode
  classique `data/input/` → `data/output/`, sans filtrage, sans gestion
  d'exception par partie.
- `__all__ = ["comment_game_from_input_dir", "comment_games_from_file",
  "list_games"]`.
- Les deux fonctions sont décorées `@beartype` et `@time_logger`
  (profilage cProfile loggé en debug, voir `utils.time_logger`).

## Variables d'environnement

| Variable | Obligatoire | Usage |
| --- | --- | --- |
| `OPENAI_API_KEY` | Oui (sauf `--list`) | Clé API OpenAI |
| `STOCKFISH_PATH` | Oui (sauf `--list`) | Chemin absolu vers l'exécutable Stockfish |
| `CAISSAI_TOBY_PATH` | Oui (sauf `--list`) | Chemin de l'exécutable de Toby 2.0 (moteur UCI, lancé en processus séparé) |
| `CAISSAI_RATING_SOURCE` | Non | `Rating Source` de Toby (défaut : `FIDE`) |
| `CAISSAI_TIME_CONTROL` | Non | Cadence de Toby : `Classical`, `Rapid` ou `Blitz` (défaut : `Classical`). L'en-tête PGN `TimeControl` la remplace quand il est lisible |
| `CAISSAI_OPENAI_MODEL` | Non | Modèle GPT pour le résumé (défaut : `gpt-4.1`) |
| `OPENAI_MODEL` | Non *(dépréciée)* | Ancien nom de `CAISSAI_OPENAI_MODEL`, lue en repli avec `logger.warning` |
| `CAISSAI_PGN` | Non | Fichier PGN par défaut, équivaut à `--pgn` |
| `CAISSAI_DATA_DIR` | Non | Dossier `data/` (mode classique). Défaut : `%LOCALAPPDATA%/caissAI/data` |
| `CAISSAI_LOG_DIR` | Non | Dossier des journaux applicatifs. Défaut : `%LOCALAPPDATA%/caissAI/log` |
| `CAISSAI_DEEP_COMMENTS` | Non | Moments commentés par le LLM (défaut 4 ; 0 = résumé seul) |
| `CAISSAI_BATCH_POLL_SECONDS` | Non | Délai de polling de l'API Batch (défaut 60) |

`.env` est chargé via `find_dotenv(usecwd=True)` avec repli sur la racine du
package ; il est ignoré par git — ne jamais y committer une vraie clé.

## Points d'attention

1. **`parse_game_indices` dupliqué avec chess_coach** — même fonction dans
   les deux dépôts, sans package partagé. Décision explicite (voir
   `.claude/DECISIONS.md`) : à reconsidérer seulement si un troisième cas
   d'usage apparaît.
2. **`data/`/`log/` hors du package** — ne jamais résoudre ces chemins via
   `get_folder_path`/`__file__` ; toujours passer par `bin/paths.py`. Une
   régression ici efface les PGN traités et les logs à la prochaine
   réinstallation.
3. **`--list` doit rester utilisable sans configuration** — ne pas déplacer
   la validation `OPENAI_API_KEY`/`STOCKFISH_PATH` avant le bloc `--list` de
   `__main__.py`.
4. **`.env.example` non synchronisé avec le code** — n'a pas encore été mis
   à jour pour refléter `CAISSAI_OPENAI_MODEL`/`CAISSAI_PGN`/
   `CAISSAI_DATA_DIR`/`CAISSAI_LOG_DIR`. À corriger manuellement.
5. **Pas de rotation des logs** — un fichier horodaté par exécution dans
   `CAISSAI_LOG_DIR`, comportement conservé intentionnellement.
6. **Intégration chess_coach** — chess_coach lit les PGN déjà annotés par
   caissAI et résout `config/lichess_eco.parquet` via `CAISSAI_CONFIG_PATH`
   côté chess_coach ; ne pas dupliquer ce fichier.

## Standards de qualité

- `uv run inv lint` délègue entièrement à `pre-commit run --all-files`
  (ruff, mypy strict, markdownlint, okflint) → objectif 0 erreur.
- `beartype` actif sur toutes les fonctions publiques.
- Docstrings Google sur toutes les fonctions publiques ; doctests exécutés
  via `--doctest-modules` (comptent dans la couverture).
- Couverture mesurée au dernier réalignement : 65,86 % ; seuil configuré
  `fail_under = 60`.
- Commentaires et résumés générés par le pipeline sont en **français**.

## Règles importantes pour Claude Code

1. Ne jamais modifier `.env` ou `src/caissAI/config/`
   sans demande explicite.
2. Ne jamais committer `.env` ni une clé API en clair.
3. Avant de toucher `bin/paths.py` ou la résolution `CAISSAI_DATA_DIR`/
   `CAISSAI_LOG_DIR`, relire le point d'attention 2 ci-dessus.
4. En cas de duplication constatée avec chess_coach (au-delà de
   `parse_game_indices`), signaler plutôt que de créer un package partagé
   sans accord préalable.
5. Toute modification du comportement d'annotation (NAGs, ES, pipeline)
   doit être signalée explicitement, jamais silencieuse.
