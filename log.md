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

- CAI-006 : commentaires qualitatifs en un appel LLM par partie (`bin/llm_comments.py`, options `--deep-comments` et `--batch`, variable `CAISSAI_DEEP_COMMENTS`), sortie vérifiée localement, cache par partie. Seconde moitié de SPEC-003, passée en `implemented`.

## 2026-12-02

- CAI-006 : retour de recette R1 : commentaire sur le coup joué (champ `placement` supprimé), une seule variante par moment, consigne et exemple de référence neutres (`PROMPT_VERSION` 2), modèle ajouté à la clé de cache. SPEC-003 § 3 mise à jour.
- CAI-007 : réponses aux questions du joueur (`bin/questions.py`, balise `Q:`, lignes du joueur analysées au dossier, `PROMPT_VERSION` 3) ; le PGN produit part de la partie du joueur et conserve ses commentaires, NAGs et variantes (`utils.merge_annotations`). SPEC-003 § Questions du joueur.
