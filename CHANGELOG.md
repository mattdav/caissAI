---
type: ProjectLifeCycle
project: caissAI
status: active
updated: 2026-08-24
tags: [python, chess, ai]
---

# Changelog

All notable changes to caissAI are documented in this file.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/).

This file is maintained automatically by [commitizen](https://commitizen-tools.github.io/commitizen/).
Do not manually edit the generated sections.

---

## [Unreleased]

### Feat

- `caissAI-revue` : feuille de revue en aveugle des commentaires de caissAI face à ceux d'un annotateur, clé séparée et `scores.md` ; grille dans SPEC-003, protocole dans SPEC-005 (CAI-013). Aucun NAG ni commentaire produit modifié.
- `caissAI-banc` : banc d'évaluation des NAGs contre des PGN annotés (accord par NAG, écarts, Elo par défaut, hors théorie) ; section « Axiomes des NAGs » dans SPEC-003 ; `data/` ignoré par git (SPEC-005, CAI-012). Aucun critère de NAG modifié.
- NAGs recalés sur Toby 2.0 : `!!` exige une probabilité Toby du coup joué ≤ 0,10 (`BRILLIANT_HUMAN_PROBA_MAX`) et son commentaire la cite ; `!?` à `P_err` ≥ 0,10 et écart avec le meilleur coup ≥ 0,10 (0,40 et 0,25 avant), mesurés sur 1 200 positions (SPEC-004, CAI-010). Change les annotations produites.
- cache disque des moteurs (`--no-engine-cache`), durées par étape et tokens LLM journalisés, Toby appelé après le meilleur coup seulement si le coup joué passe les seuils de `P_err`, `reply_es` limité aux réponses de Toby plus la meilleure réponse de Stockfish (SPEC-004, CAI-011). Change les annotations produites (à la marge).
- Toby 2.0 (moteur UCI, processus séparé) remplace Maia2 pour `move_probs`, `likeliest_move`, `likeliest_move_proba` et `played_move_proba` ; un coup absent de sa sortie vaut 0 ; réglages `CAISSAI_TOBY_PATH` (obligatoire hors `--list`), `CAISSAI_RATING_SOURCE` (défaut FIDE), `CAISSAI_TIME_CONTROL` (défaut Classical, remplacé par l'en-tête PGN `TimeControl` quand il est lisible) ; Maia2 et `CAISSAI_MAIA2_DIR` supprimés (CAI-002)
- NAG `!!` : la fuite d'une pièce en prise n'est plus un « coup tranquille » (`nags.en_prise`, `Brilliance.is_evasion`) ; sacrifice et coup trouvé tard inchangés (SPEC-003, CAI-009). Change les annotations produites.
- commentaires qualitatifs : la consigne demande l'argument d'abord (une ligne n'est qu'une preuve, deux au plus, six demi-coups au plus, jamais « le moteur »), avertissement non bloquant `trop de lignes citées` / `citation trop longue`, `PROMPT_VERSION` 5 (SPEC-003, CAI-008)
- questions du joueur : balise `Q:` en commentaire d'un coup, réponse du LLM sur ce coup (hors quota K), lignes du joueur (variantes) analysées et citables ; **changement de comportement : le PGN produit part de la partie du joueur et conserve ses commentaires, NAGs et variantes** ; une partie dont l'en-tête `Annotator` vaut `CaïssAI` est ignorée (CAI-007)
- NAG `!?` (coup piégeux) fondé sur `P_err`, la somme des probabilités des réponses adverses perdantes, avec ses cinq conditions ; `!!` (coup brillant) fondé sur Stockfish seul (coup quasi unique, sacrifice, coup tranquille ou trouvé tard), sans probabilité Maia ni condition sur les prises et coups de pion ; le commentaire de `!?` et de `!!` affiche les nouveaux chiffres (SPEC-003, CAI-004). Change les annotations produites.
- `get_move_probs` ajoute la colonne `move_probs` (distribution complète de Maia2) (CAI-004)
- commentaires qualitatifs : un appel LLM par partie (K moments + résumé), sortie vérifiée, cache, `--deep-comments`, `--batch`, `CAISSAI_DEEP_COMMENTS` (SPEC-003, CAI-006)
- commentaires qualitatifs : commentaire toujours sur le coup joué, une seule variante (celle du commentaire), formulation neutre, modèle dans la clé de cache (CAI-006)
- option `--moments-json` : sélection des moments clés et dossiers de faits (SPEC-003, CAI-005)
- moments clés : signal `annotation` (NAG du PGN source), tactique mesurée sur 6 demi-coups, fait d'espace et `echange_en_avantage_d_espace` dans le dossier, K = 6 (CAI-005)
- sélection des moments : écarte les erreurs tactiques et les parties pliées, favorise l'ouverture et la structure, dossier d'erreur avec `punition` (CAI-005)

### Fix

- questions du joueur : `suite_de_la_partie` dans le dossier (coups réellement joués, citables, distincts des lignes d'analyse) ; `idee_cle` trop longue et `theme` hors liste ne rejettent plus un commentaire ; une question rejetée est redemandée une fois, puis garde la question et « Réponse rejetée par la vérification » ; un résultat incomplet n'est plus mis en cache ; réponses plus concrètes (150 à 300 mots) et deux exemples de référence, `PROMPT_VERSION` 4 (CAI-007)
- NAG `!?` : l'ancien critère comparait l'ES après le coup le plus probable du joueur à l'ES avant son coup, ne regardait pas la réponse adverse et déclenchait aussi pour une réponse qui améliore la position adverse ; les chiffres du commentaire étaient faux (CAI-004)
