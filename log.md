# Journal

Journal du projet. Chaque entrée est un titre de niveau 2 au format
`## AAAA-MM-JJ` (fichier réservé OKF, cf. `okf-base.yaml`).

## 2026-11-18

- CAI-001 : diagnostic d'intégration de Maia-3, `docs/specs/SPEC-002_maia3.md` (prémisse confirmée, adaptateur maison nécessaire, décision de licence AGPL-3.0 à trancher).

## 2026-11-25

- CAI-003 : diagnostic de Toby sur des parties réelles, `docs/specs/SPEC-004_toby.md` (prémisse confirmée avec réserves : Toby 1.0 mesuré, 2.0 non mesurable ; CPU ≈ 2,4 s par position ; M3 inexploitable faute de cas).

## 2026-11-20

- CAI-005 : sélection des moments clés et dossiers de faits (`bin/position_facts.py`, `bin/moments.py`, option `--moments-json`), sans appel LLM. Première moitié de SPEC-003. Sélection révisée : erreurs tactiques et parties pliées écartées, bonus positionnels, `punition`. Révision 2026-11-26 : signal `annotation`, horizon tactique de 6 demi-coups, fait d'espace, K = 6.

## 2026-11-26

- CAI-004 : NAGs `!?` (`P_err`) et `!!` (Stockfish seul) selon SPEC-003, nouveau module `bin/nags.py`, colonne `move_probs`. Condition 4 du `!?` précisée dans SPEC-003 (ne joue que si la réponse la plus probable est perdante). Change les annotations produites.
- CAI-006 : commentaires qualitatifs en un appel LLM par partie (`bin/llm_comments.py`, options `--deep-comments` et `--batch`, variable `CAISSAI_DEEP_COMMENTS`), sortie vérifiée localement, cache par partie. Seconde moitié de SPEC-003, passée en `implemented`.

## 2026-12-02

- CAI-006 : retour de recette R1 : commentaire sur le coup joué (champ `placement` supprimé), une seule variante par moment, consigne et exemple de référence neutres (`PROMPT_VERSION` 2), modèle ajouté à la clé de cache. SPEC-003 § 3 mise à jour.
- CAI-007 : réponses aux questions du joueur (`bin/questions.py`, balise `Q:`, lignes du joueur analysées au dossier, `PROMPT_VERSION` 3) ; le PGN produit part de la partie du joueur et conserve ses commentaires, NAGs et variantes (`utils.merge_annotations`). SPEC-003 § Questions du joueur.

## 2026-12-04

- CAI-007 : retour de recette R1 : `suite_de_la_partie` au dossier, défauts de forme non bloquants, question rejetée redemandée une fois, cache sans moment manquant, consigne plus concrète et deux exemples de référence (`PROMPT_VERSION` 4). Fusion de `main` (CAI-004) dans la branche.

## 2026-12-07

- CAI-002 : Toby 2.0 remplace Maia2 (`bin/toby.py`, `CAISSAI_TOBY_PATH`, `CAISSAI_RATING_SOURCE`, `CAISSAI_TIME_CONTROL`), SPEC-002 passée en `superseded` (remplacée par SPEC-004), mesures M1–M4 refaites avec Toby 2.0 et Stockfish 19 dans SPEC-004. Change les probabilités humaines, donc les annotations `!?`.

## 2026-12-08

- CAI-009 : `!!` — la fuite d'une pièce en prise n'est plus un coup tranquille (`nags.en_prise`, `Brilliance.is_evasion`), SPEC-003 mise à jour. Change les annotations produites.
- CAI-008 : consigne « l'argument d'abord » (deux lignes citées au plus, six demi-coups au plus, jamais « le moteur »), avertissement non bloquant `trop de lignes citées` / `citation trop longue` dans `parse_response` (`PROMPT_VERSION` 5). SPEC-003 § Questions du joueur. Recettes R1 (`gpt-6-luna`) et R2 (modèle plus fort) à la charge de Matthieu.

## 2026-12-10

- CAI-011 : durées par étape et tokens LLM journalisés, cache disque des moteurs (`--no-engine-cache`), Toby paresseux, `reply_es` limité aux réponses de Toby plus la meilleure de Stockfish (SPEC-004). Change les annotations produites (à la marge).

## 2026-12-16

- CAI-010 : `!!` réservé aux coups que Toby donne à 10 % au plus (`BRILLIANT_HUMAN_PROBA_MAX`, commentaire citant la probabilité) ; seuils du `!?` recalés sur Toby (`P_err` ≥ 0,10, écart ≥ 0,10) d'après les mesures de SPEC-004. Change les annotations produites.

## 2026-12-18

- CAI-012 : axiomes des NAGs (SPEC-003), commande `caissAI-banc` (accord par NAG, écarts, Elo par défaut), SPEC-005, `data/` ignoré par git. Aucun seuil modifié.

## 2026-12-20

- CAI-013 : commande `caissAI-revue` (feuille en aveugle, clé, scores), grille dans SPEC-003, protocole dans SPEC-005. Aucun appel LLM, aucune annotation modifiée.
