---
type: Spec
id: SPEC-003
title: "Commentaires qualitatifs sur les moments clés d'une partie"
description: "Produire, pour 3 à 5 moments choisis par partie, un commentaire explicatif du niveau de ceux de la partie 316, en un seul appel LLM par partie."
status: implemented
superseded-by:
work-item:
tags: [python, chess, llm, commentaires, maia3]
timestamp: 2026-11-19
perimeter: project
audience: []
---

# Commentaires qualitatifs sur les moments clés d'une partie

## Objectif

Les commentaires de la partie 316 sur 9…Cxd5 et 10…b6 ont été jugés excellents par
le professeur de Matthieu. Ils ne viennent pas de caissAI, dont `get_comment` produit
des gabarits chiffrés (« Espérance de gain pour les noirs : -8.49% »). Ils ont été
écrits par un LLM (Fable 2) à qui Matthieu a donné les FEN en disant ne pas comprendre
ces coups : le LLM a rejoué les lignes avec Stockfish 16, puis reconstruit
l'explication à partir des FEN et des évaluations. Pour 9…Cxd5, le seul appui était
la phrase du cours Chessable « L'échange des cavaliers est avantageux pour les
noirs ». Ce procédé est reproductible dans caissAI : Stockfish y tourne déjà. caissAI DOIT produire des commentaires de cette nature sur
quelques moments par partie, sans multiplier les appels API : le budget visé est
**le même nombre d'appels qu'aujourd'hui, soit un par partie**.

## Ce qui fait la qualité des commentaires de la partie 316

Analyse des deux commentaires de référence (variante 9…Cxd5, coup 10…b6 et
variante 10…De7) :

1. **Une question directrice** tirée de la structure : « est-ce que le coup aide ou
   gêne …d4 ? », « qui contrôle d4, et qui attaque d5 ? ». Le coup est jugé contre
   le plan, pas contre un chiffre.
2. **Des faits concrets de pièces et de cases** : le Cc6 perd son soutien b7, le Fc5
   perd sa retraite b6, les cases a6/b5/c6 sont trouées, Ca4 revient dans toutes les
   lignes. Ce sont des faits calculables (défenseurs, cases de retraite, trous).
3. **Des lignes moteur vérifiées**, citées avec leur évaluation, pour le coup joué et
   pour l'alternative.
4. **Le contexte personnel** : la note de répertoire (Schandorff), une partie
   antérieure (#274, même forme d'erreur), et le lieu réel de la défaite
   (« ta partie s'est perdue aux coups 10 et 13, pas au coup 9 »).
5. **Des nuances honnêtes** : « plus simple » ne veut pas dire « bien meilleur »
   (+0,14 contre +0,32).
6. **Un commentaire sur un coup non fautif** : 9…exd5 n'a reçu aucun NAG ; le moment
   instructif était un choix de structure entre deux coups jouables. Les critères
   actuels (`get_nags`) ne le détectent pas.

Un LLM sait rédiger 1, 4 et 5 ; il calcule mal 2 et 3. Pour la partie 316, c'est
Stockfish qui a fourni 2 et 3, à la demande du LLM. Le principe de la feature est de
faire ce travail à l'avance : **tout ce qui se calcule est calculé localement
(Stockfish, python-chess, Maia), le LLM ne fait que rédiger à partir de faits
fournis.** Un seul appel suffit alors, au lieu des allers-retours d'une conversation.

## Périmètre

### Inclus

- Sélection déterministe de K moments clés par partie (défaut 4).
- Un « dossier de faits » par moment, calculé localement, sans appel API.
- Un appel LLM unique par partie, qui rédige les K commentaires et le résumé actuel.
- Une vérification locale des coups et évaluations cités par le LLM.
- Un commentaire posé sur le coup joué ou sur la variante alternative.

### Non-objectifs

Modifier les NAGs ou leurs seuils ; remplacer les commentaires chiffrés existants
(ils restent sur les autres coups) ; boucle d'agent avec le moteur (plusieurs
allers-retours LLM). Une passe de vérification par le LLM reste une évolution
ultérieure possible, hors de ce périmètre.

## Spécification fonctionnelle

### 1. Sélection des moments (local, gratuit)

Chaque demi-coup du joueur analysé (`--player`, sinon les deux camps) reçoit un score.
Signaux, tous disponibles après `evaluate_game` et `get_move_probs` :

| Signal | Définition | Exemple 316 |
| --- | --- | --- |
| Annotation | Le coup porte déjà `?!`, `?` ou `??` dans le PGN source : toujours candidat, même sans écart d'ES | 12…Tc8 |
| Erreur | NAG `?!`, `?`, `??` calculé ; poids maximal pour `?!`, décroissant au-delà | 10…b6, 13…Fd6 |
| Choix de reprise | L'adversaire vient de prendre en s ; le joueur a au moins deux reprises légales en s, dont une de pion et une de pièce | 9…exd5 (choix entre exd5, Cxd5, Dxd5) |
| Écart de niveau (Toby, à valider) | Le meilleur coup Stockfish devient nettement plus probable quand l'Elo donné au modèle monte de 400 : coup « de connaissance » | à mesurer |
| Coup naturel | Le coup le plus probable selon le modèle de coups humains à l'Elo du joueur perd ≥ 0,10 d'ES (voir « Coup naturel ») | 10…b6 si c'est le coup le plus probable |
| Tournant | Plus forte variation d'ES de la partie, même sans NAG | — |

Pourquoi des signaux sans évaluation : 9…exd5 coûte environ 0,2 pion (+0,32 contre
+0,14 selon Stockfish 16), soit un écart d'ES trop faible pour une règle fondée sur
l'évaluation. Ce qui le rend instructif est un choix de plan (liquider le pion isolé
par …d4), invisible dans le chiffre. Il faut donc repérer la *nature* de la décision.

Mesure du signal « choix de reprise » sur `mes parties.pgn` (300 parties de
Matthieu, 2026-11-19) : 1,55 occurrence par partie en moyenne, dont 0,82 avec un
choix entre pion et pièce. La partie 316 est détectée au coup 9 (choix entre Dxd5,
Cxd5 et exd5). Le volume est compatible avec K = 6. Le signal est déterministe et ne dépend pas de
Maia.

Écarté (2026-11-19) : un signal « sortie du répertoire personnel ». caissAI doit
rester un annotateur générique, utilisable par n'importe quel joueur ; le répertoire
reste l'affaire de chess_coach.

- Le sélecteur DOIT écarter, quels que soient les signaux (`choix_de_reprise`
  compris), les erreurs tactiques : bilan matériel au bout de la variante complète de
  Stockfish (prises en suspens résolues), comparé à longueur égale entre meilleure
  ligne et ligne jouée sur au plus 6 demi-coups (`TACTICAL_HORIZON`) ; écart ≥ 2
  points ou mat (`TACTICAL_GAP`). Un échange (prise suivie de la reprise à valeur
  égale) n'est pas une tactique : 14.Bxd6 est retenu. Il DOIT écarter
  les parties pliées : ES du meilleur coup ≥ 0,80 ou ≤ 0,20 (`DECIDED_WIN`,
  `DECIDED_LOSS`).
- Il DOIT privilégier le positionnel : poids de l'erreur maximal pour `?!` puis
  décroissant avec \|ΔES\| ; bonus d'ouverture (coups 1 à 15) ; bonus de structure
  quand coup joué et meilleur coup donnent des structures de pions ou des pièces
  différentes ; bonus d'espace quand le camp qui a l'avantage d'espace (cases de la
  moitié adverse contrôlées, écart ≥ `SPACE_MARGIN`) échange une pièce. Il analyse au plus 3K positions candidates, applique filtres et
  bonus, et garde les K meilleures.
- Il DOIT retenir au plus K moments, et au plus un par fenêtre de 3 coups du même
  joueur, sauf en ouverture (coups 1 à 15) où la fenêtre est désactivée (sinon
  12…Tc8 et 13…Fd6 mangent tout le budget hors ouverture).
- Le dossier DOIT contenir l'avantage d'espace de chaque camp et le fait
  `echange_en_avantage_d_espace`.
- Le dossier d'un moment `erreur` DOIT contenir `punition` : meilleure réponse
  adverse (`ligne_jouee.pv[1]`), son évaluation, et si l'adversaire l'a jouée.
  Aucun appel Stockfish supplémentaire.
- La MultiPV 2 et l'analyse « menace » (coup nul) NE DOIVENT être lancées que sur les
  positions candidates, pas sur toute la partie (coût Stockfish).
- K DOIT être réglable : `--deep-comments K` et `CAISSAI_DEEP_COMMENTS`, `0`
  désactive la feature.

### 2. Dossier de faits par moment (local, gratuit)

Pour chaque moment retenu, un bloc compact (cible : 600 à 900 jetons) :

- FEN, trait, coup joué, historique des 4 derniers coups en SAN.
- Stockfish MultiPV 3 sur la position avant le coup : coup, évaluation, PV en SAN
  (8 demi-coups), profondeur. Évaluation de la ligne réellement jouée.
- Maia : probabilité du coup joué, 3 coups les plus probables à l'Elo du joueur, et
  le plus probable à Elo + 400 (« ce que jouerait un joueur plus fort »).
- Structure, coup joué contre meilleur coup : pions isolés, doublés, arriérés,
  passés, îlots, colonnes ouvertes et semi-ouvertes, cases trouées (non attaquables
  par un pion du camp) dans le camp du joueur.
- Cases clés : pour la case devant chaque pion isolé ou passé et pour les cases de
  rupture (ex. d4), nombre d'attaquants et de défenseurs après le coup joué et après
  le meilleur coup, puis au bout de la PV.
- Pièces : pièces qui perdent un défenseur, cases de retraite perdues, fou bloqué
  par ses propres pions, pièces non défendues.
- Menace adverse : meilleur coup adverse si le joueur passait (coup nul).
- Position du moment dans la courbe d'ES (« la partie s'est perdue aux coups N et
  M »).

Ces fonctions DOIVENT être pures, testées par doctests ou tests unitaires, dans un
module dédié (`bin/position_facts.py`).

### 3. Appel LLM unique par partie

- Un seul appel `client.responses.create` par partie, contenant toutes les positions
  à commenter de la partie, qui remplace l'appel actuel de
  `summarise_game` et produit à la fois les K commentaires et le résumé en 3 phrases.
- Sortie structurée (JSON imposé par schéma) : pour chaque moment, `ply`,
  `commentaire`, `idee_cle` (12 mots maximum),
  `theme` (étiquette parmi une liste fermée, ex. `pion-isole`, `echange`,
  `cases-faibles`, `developpement`, `calcul`) ; puis `resume`.
- Le préfixe du prompt (consignes, guide de style, exemple de référence tiré de la
  partie 316, liste des thèmes) DOIT être stable d'une partie à l'autre et placé en
  tête, pour bénéficier du cache de prompt automatique de l'API.
- Consignes de rédaction imposées : question directrice d'abord ; ce que demandait la
  position ; ce que le coup change, en pièces et en cases ; une ligne moteur citée ;
  une nuance si l'écart est faible. Français, formulation neutre (« les Blancs », « les Noirs », jamais « tu »), 80 à 180 mots par moment.
- Placement : le commentaire est toujours posé sur le coup joué. Si le meilleur coup du
  dossier diffère du coup joué, la seule variante posée après ce coup est sa ligne
  (`stockfish.lignes[0].pv`, commentaire « Meilleure variante. »), qui remplace la
  variante chiffrée de l'analyse rapide.
- Cache : la clé tient compte du PGN, de K, du camp, du modèle et de la version du prompt.
- Interdiction explicite : citer un coup, une ligne ou une évaluation absents du
  dossier de faits.
- Option `--batch`, indépendante du point précédent : au lieu d'un appel immédiat par
  partie, toutes les parties sélectionnées sont envoyées par l'API Batch (tarif réduit,
  résultat sous 24 h). Utile pour annoter un tournoi entier ; le mode par défaut reste
  l'appel immédiat.

### 4. Vérification locale (gratuit)

- Chaque séquence de coups citée DOIT être rejouée avec python-chess depuis la
  position du moment ; une séquence illégale ou absente du dossier entraîne le rejet
  du commentaire, remplacé par le commentaire chiffré actuel, avec un
  `logger.warning`.
- Chaque évaluation citée DOIT correspondre (±0,05) à une évaluation du dossier.
- Les commentaires générés DOIVENT être mis en cache par hachage (PGN de la partie +
  K + version du prompt) : relancer caissAI sur une partie déjà traitée ne rappelle
  pas l'API.

### Questions du joueur

Décision de Matthieu du 2026-12-02 (CAI-007) : une question écrite par le joueur dit
où sa compréhension décroche, ce qu'aucune sélection automatique ne devine.

- Une question est le commentaire d'un coup de la ligne principale qui commence par
  `Q:` (espaces en tête ignorés) ; son texte va de `Q:` exclu à la fin du commentaire.
  Une balise hors de la ligne principale est ignorée, avec un avertissement.
  Les questions sont relevées avant `clean_game`.
- Les lignes du joueur sont les variantes attachées au coup questionné (alternatives
  au coup, puis à la réponse adverse), ligne principale seule, `PLAYER_LINES_MAX = 3`.
  Stockfish analyse leur position finale (MultiPV 3, `DOSSIER_DEPTH`). Le dossier porte
  `question` : `{"texte", "lignes_du_joueur": [{"depart", "fen_depart", "coups",
  "fen_finale", "stockfish"}]}`. La vérification accepte chaque ligne du joueur et
  chaque ligne prolongée par un PV de sa position finale.
- Un coup questionné est toujours un moment (tous camps, même tactique ou dans une
  partie pliée). Les questions ne comptent pas dans K : au moins K questions, seules
  elles sont commentées ; sinon la sélection complète jusqu'à K. `--deep-comments 0` :
  seules les questions. `--no-comment` : aucun appel, questions conservées sans réponse.
- Le commentaire d'un moment questionné répond explicitement (150 à 300 mots) : ce que
  demandait la position, puis les hypothèses du joueur une à une, chacune confirmée ou
  infirmée par un fait concret du dossier (pièce et case, structure, contrôle d'une case
  clé, menace, ligne moteur chiffrée), sans formule générale. Il est ajouté à la
  question, séparé par ` — `. Deux exemples de référence validés par un entraîneur
  ouvrent le préfixe stable. `PROMPT_VERSION` 5.
- L'argument d'abord (CAI-008) : la consigne demande un commentaire argumenté en mots
  d'échecs (pièces et cases, structure de pions, plans, cases clés, coordination, roi) ;
  une ligne ne vient qu'après l'argument, comme preuve, et le commentaire dit ce qu'elle
  montre. Une phrase qui annonce ou paraphrase une ligne est interdite, de même que parler
  « du moteur », de Stockfish ou des lignes données. Au plus deux lignes citées par
  commentaire (`LINES_MAX`), de six demi-coups au plus (`LINE_PLIES_MAX`) ; au plus une
  ligne citée pour un moment sans question. `PROMPT_VERSION` 5 invalide le cache.
- Contrôle non bloquant (CAI-008) : un commentaire qui cite plus de deux lignes, ou une
  ligne de plus de six demi-coups, est accepté ; `parse_response` écrit un avertissement
  (`trop de lignes citées` ou `citation trop longue`, avec le demi-coup du moment). Un
  rejet ferait perdre la réponse.
- Le dossier porte `suite_de_la_partie` : les `PV_PLIES` demi-coups réellement joués à
  partir du coup du moment inclus, rejouables depuis `fen`. Elle est citable ; `stockfish`,
  `ligne_jouee`, `coup_naturel` et `menace_si_passe` sont des analyses, jamais la partie.
- Défauts de forme non bloquants : une `idee_cle` trop longue ou un `theme` hors liste
  sont ignorés (avertissement). Seuls une ligne ou une évaluation absente du dossier, ou
  un commentaire vide, rejettent un commentaire.
- Une question toujours répondue : un commentaire de coup questionné rejeté ou absent est
  redemandé une fois, pour ce moment seul, avec le défaut relevé (en mode Batch, par un
  appel direct). Si l'essai échoue, le coup porte la question suivie de
  `— Réponse rejetée par la vérification : <défaut>.` et un avertissement est écrit.
- Un résultat dont un moment manque n'est pas mis en cache : la prochaine exécution
  redemande tout, elle ne ressert jamais un trou.
- Le PGN produit part de la partie du joueur : ses commentaires, NAGs et variantes sont
  conservés, ceux de caissAI s'y ajoutent (commentaire après celui du joueur, NAG sur un
  coup non annoté, variante si aucune ne commence par le même coup). Une sortie de
  caissAI (`Annotator` = `CaïssAI`) n'est pas réannotée.
- Le cache est calculé sur le PGN source avec ses commentaires et variantes : une
  question modifiée l'invalide.

## NAGs positifs : critères proposés

Les NAGs négatifs reposent sur des règles d'évaluation fiables. Les NAGs positifs
(`!!`, `!?`) dépendent de la probabilité Maia, aujourd'hui le point faible. Ce
chapitre propose des critères qui s'appuient sur la distribution complète des coups
et sur des signaux indépendants de Maia, pour moins dépendre de sa calibration. Les
seuils sont des valeurs de départ, à calibrer sur `mes parties.pgn`.

### `!?` — coup piégeux

Définition retenue : un coup pas forcément le meilleur ni le plus évident, qui rend la
position adverse périlleuse parce qu'il est piégeux.

- `P_err(position)` = somme des probabilités Maia (à l'Elo de l'adversaire) des
  réponses adverses qui perdent ≥ 0,10 d'ES par rapport à la meilleure réponse.
  C'est la probabilité que l'adversaire se trompe. Aujourd'hui seule la réponse la
  plus probable est regardée : trois réponses perdantes à 25 % chacune (75 % de
  risque d'erreur) passent inaperçues si la réponse la plus probable, à 30 %, est
  bonne.
- Conditions :
  1. Le coup n'est pas une erreur : perte d'ES ≤ 0,05 par rapport au meilleur coup.
  2. Le piège vient du coup : `P_err(après le coup) − P_err(après le meilleur coup)`
     ≥ 0,10 (0,25 avant CAI-010). Sans cette comparaison, un coup quelconque dans une position déjà
     difficile serait noté `!?`. La différence neutralise aussi en partie le biais
     de Maia, qui prédit trop d'erreurs (voir Toby ci-dessous).
  3. `P_err(après le coup)` ≥ 0,10 (seuil absolu ; 0,40 avec Maia2, recalé sur Toby 2.0
     par CAI-010, voir SPEC-004).
  4. Seuil relatif, décidé le 2026-11-19 et précisé le 2026-11-26 (CAI-004) : la
     condition ne joue que si la réponse adverse la plus probable est perdante ;
     sa probabilité doit alors valoir au moins 2 fois celle de la 2e réponse. Si la
     plus probable est une bonne réponse, elle ne contraint rien (c'est le cas des
     trois réponses perdantes à 25 % contre une bonne à 30 %, voir ci-dessus). Le
     modèle doit être net, pas seulement au-dessus d'un seuil.
  5. Filtre de plausibilité : une réponse qui perd ≥ 0,30 d'ES en un coup (pièce en
     prise, mat en un) n'entre pas dans `P_err`. Ce sont les coups « loufoques »
     hérités du blitz.
- Signal complémentaire, sans Maia : nombre de réponses adverses qui tiennent (à
  moins de 0,05 d'ES de la meilleure). 1 ou 2 réponses = position étroite.
- Précisions d'implémentation (CAI-004, 2026-11-26) : une réponse est perdante si
  elle perd au moins 0,10 d'ES et strictement moins de 0,30 ; `!?` n'est jamais le
  meilleur coup (c'est un coup alternatif piégeux, `P_err` est alors identique des
  deux côtés) ; les réponses après le meilleur coup ne sont évaluées que si les
  conditions 3 et 4 sont déjà remplies.
- Coût : une évaluation Stockfish de toutes les réponses légales sur deux positions,
  seulement pour les coups candidats (condition 1 remplie).

### `!!` — coup brillant

Définition retenue : un coup très bon et particulièrement difficile à voir ou à jouer.

- Très bon (toutes requises) :
  1. Le coup joué est le meilleur, ou à ≤ 0,02 d'ES du meilleur.
  2. C'est presque un coup unique : écart d'ES ≥ 0,15 avec le 2e meilleur coup
     (MultiPV 2). Un coup brillant n'a pas d'équivalent.
  3. Résultat : ES ≥ 0,5 après le coup, ou gain ≥ 0,20 sur le 2e meilleur coup (un
     coup unique qui sauve une position perdue compte aussi).
- Difficile (au moins une condition) :
  4. sacrifice (le matériel baisse après le coup et
     l'échange statique sur la case est perdant) ; coup tranquille (ni prise ni échec)
     alors que des prises ou échecs existent ; coup trouvé tard par le moteur (absent
     en tête de l'analyse rapide à 0,3 s que `get_position_depth` fait déjà, donc
     gratuit).
- La fuite d'une pièce en prise n'est pas un coup tranquille (CAI-009, 2026-12-08) :
  une pièce est en prise si l'adversaire peut la prendre avec un échange statique
  qui lui est favorable ; si la pièce jouée l'était sur sa case de départ
  (`is_evasion`), le coup n'est plus « tranquille ». Sacrifice et coup trouvé tard
  sont inchangés.
- Critère humain (CAI-010, 2026-12-16) : la probabilité Toby du coup joué doit être
  ≤ 0,10 (`BRILLIANT_HUMAN_PROBA_MAX`). Un coup que Toby juge probable est à la portée
  d'un joueur de ce niveau. Les sept `!!` de la recette de CAI-010 sont tous le premier
  choix de Toby (69 à 98 %) et perdent leur `!!`. Le commentaire cite la probabilité.
  Mesure et justification : SPEC-004.
- Le sacrifice se mesure par l'échange statique sur la case d'arrivée du coup
  (CAI-004, 2026-11-26) : bilan matériel négatif du joueur.
- Cette règle remplace la condition actuelle `is_zeroing` (prise ou coup de pion),
  qui exclut les coups tranquilles et ne mesure pas la difficulté.
- Décision du 2026-11-19 : pas de critère Maia pour `!!`. La probabilité Maia2 n'est
  pas assez fiable pour mesurer la difficulté ; le critère humain (probabilité ≤ 0,10)
  sera réévalué après la comparaison des modèles.

### Défaut constaté dans le `!?` actuel (2026-11-19)

Dans `get_nags`, `es_next_likeliest_before_delta` vaut `es_after_likeliest_move −
es_before_move` : il compare l'ES après le coup le plus probable *du joueur* à l'ES
avant son coup, et ne regarde pas la réponse adverse. `es_next_likeliest_move` est
calculée (à partir de `after_likeliest_move_score`, pas de `next_likeliest_move_score`)
puis jamais utilisée. Seule la condition sur l'avantage regarde la réponse adverse,
mais en valeur absolue : une réponse probable qui *améliore* la position adverse
déclenche aussi le `!?`. Le chiffre affiché par `get_comment` pour un `!?` est donc
faux. Le nouveau critère remplace cette règle ; le défaut est à signaler (règle 5 de
`CLAUDE.md`).

Le seul garde-fou actuel contre une probabilité aberrante est le seuil absolu de
0,33 sur la réponse la plus probable. Il n'y a pas de seuil relatif aux autres coups.
Le nouveau critère ajoute un seuil relatif et un filtre de plausibilité (conditions 4
et 5 ci-dessus).

### `!?` sans Maia (variante de repli)

Le critère `!?` ci-dessus, validé le 2026-11-19, reste le seul NAG qui dépend de
Maia (`P_err`). Si la comparaison des modèles montre que les probabilités ne sont pas
fiables, la variante de repli est la seule mesure Stockfish : nombre de réponses
adverses qui tiennent ≤ 2 et part des réponses légales perdantes ≥ 0,5. Elle est
moins juste : elle ne dit pas si les réponses perdantes sont *tentantes*, ce qui est
précisément ce que mesure Maia.

### Coup naturel : rôle principal du modèle de coups humains

Hors `!?`, le modèle de coups humains (Maia2 aujourd'hui, Toby ensuite) ne sert plus aux NAGs.
Son rôle devient d'identifier le **coup naturel** dans une position compliquée : le
meilleur coup de Stockfish y est souvent sophistiqué, et l'explication utile au joueur
est « pourquoi le coup qui vient à l'esprit est moins bon ».

- Coup naturel : coup le plus probable selon le modèle à l'Elo du joueur.
- Position compliquée (toutes requises) :
  1. Le coup naturel perd ≥ 0,10 d'ES par rapport au meilleur coup.
  2. Le meilleur coup n'est pas le coup naturel.
- Ce signal alimente la sélection des moments (ligne « Coup naturel »). Il
  s'applique que le joueur ait joué le coup naturel (erreur à expliquer) ou non.
- Dossier de faits : coup naturel, sa ligne de réfutation et son évaluation. caissAI
  évalue déjà le coup le plus probable à chaque demi-coup (`likeliest_move_eval` dans
  `process_row`) : la ligne de réfutation est disponible sans calcul supplémentaire.
- Consigne de rédaction : expliquer ce que le coup naturel néglige (menace, case,
  pièce), en s'appuyant sur la ligne de réfutation, puis ce que le meilleur coup fait
  de plus.

### Modèle de coups humains : Toby, appelé en UCI

Décision de Matthieu du 2026-11-19 : abandonner Maia-3 et utiliser **Toby**
(MF Yosha Iglesias, AGPL v3, `github.com/Yosha87/Toby`), appelé comme un **moteur UCI
séparé**, comme Stockfish. Raisons :

- **Le coup naturel est la promesse de Toby.** Stockfish donne le meilleur coup
  intrinsèque, Leela s'en rapproche sans le viser ; Toby prédit le coup humain pour un
  niveau et une cadence donnés.
- **Il corrige le défaut reproché à Maia.** Maia2 est entraîné sur des parties Lichess
  en ligne, surtout en blitz (le modèle `rapid` est moins pertinent : moins de
  parties, et un même Elo rapide y vaut moins). Toby prend en entrée les Elo des deux
  joueurs, leur source (FIDE, Lichess, Chess.com) et la cadence (lente, rapide,
  blitz). Selon `docs/METHOD.md` de son dépôt, Maia-3 prédit 7,1 % d'erreurs graves
  en partie lente contre 2,9 % chez les vrais joueurs, Toby « Fast » 3,2 % : c'est ce
  biais qui gonflerait `P_err`.
- **La voie UCI règle la licence.** caissAI ne contient alors aucun code AGPL : il
  envoie des positions à un exécutable et lit du texte, comme avec Stockfish (GPL).
  caissAI reste sous MIT. L'adaptateur Python de SPEC-002 n'a plus lieu d'être.
- **La sortie UCI de Toby suffit** (lecture de `toby_uci.py`, 2026-11-19) :
  - affichage `Nibbler` : une ligne `info string` par coup, avec la probabilité de
    Toby (`N`, en cent-millièmes) et celle de Maia-3 avant correction (`P`, en %) ;
  - affichage `ChessBase` : une ligne MultiPV par coup, le champ `score cp` portant la
    probabilité en pourcentage entier, lisible directement par python-chess ;
  - seuls les coups d'au moins 0,1 % sont listés, `MultiPV` jusqu'à 500. Un coup absent
    vaut 0 : sans effet depuis que `!!` n'utilise plus la probabilité humaine ;
  - options : `White Rating`, `Black Rating`, `Rating Source`, `Time Control` ;
    périphérique par la variable `TOBY_DEVICE` (défaut `cpu`), backend de Leela par
    `TOBY_BACKEND` (défaut `cuda`).

Points ouverts, tranchés par CAI-003 sur de vraies parties :

- fonctionnement sur CPU seul, avec un `lc0` construit pour un backend CPU (non testé
  par l'auteur) ;
- coût par position : le mode « Fast » évalue chaque coup légal avec Stockfish à
  150 000 nœuds, soit plusieurs secondes par position, à multiplier par le nombre de
  demi-coups d'une partie ;
- qualité mesurée, contre Maia2 `blitz` (actuel) et Maia-3 brut (champ `P`, gratuit
  dans la même sortie) :
  - coup naturel : part des positions où le coup le plus probable est le coup joué,
    en particulier dans les positions compliquées ;
  - `!?` : taux d'erreurs graves prédit contre taux réel ;
  - coups « loufoques » : parmi les positions où le coup le plus probable perd ≥ 0,20
    d'ES, part où le joueur l'a réellement joué.

## Axiomes des NAGs

Cette section écrit en un seul endroit ce que caissAI appelle `!!`, `!`, `!?`,
`?!`, `?` et `??`, tel que le code le décide après CAI-010 (`bin/nags.py` et
`game_analyzer.get_nags`). Elle ne change aucun critère (CAI-012). Les NAGs
négatifs se définissent objectivement, par la perte d'espérance de gain (ES, formule
d'Oracle, `utils.get_es`, selon l'Elo du joueur) et par l'écart de magnitude
d'avantage (`utils.get_advantage`, valeur absolue). Les NAGs positifs reposent sur
des **axiomes** : des choix assumés et contestables, listés ci-dessous avec ce
qu'ils écartent. Les seuils sans nom (`!` et NAGs négatifs) sont des littéraux de
`get_nags`.

Un coup forcé (un seul coup légal) reçoit `$8` et aucun autre NAG de coup.
Un `!!` de grand maître n'est pas un `!!` de joueur de club : la difficulté humaine
passe par Toby, la probabilité du coup au niveau du joueur (CAI-010).

### `!!` — coup brillant (`nags.is_brilliant`)

- Définition opérationnelle : un coup à au plus `BRILLIANT_BEST_TOLERANCE` (0,02)
  d'ES du meilleur coup, **quasi unique** (écart d'ES avec le 2e meilleur coup, MultiPV 2,
  d'au moins `BRILLIANT_UNIQUE_GAP_MIN` = 0,15), au résultat bon (ES après le coup
  ≥ `BRILLIANT_RESULT_MIN` = 0,5, ou gain ≥ `BRILLIANT_RESCUE_GAIN_MIN` = 0,20 sur le 2e
  coup), **difficile** (sacrifice, coup tranquille ou coup trouvé tard par l'analyse
  rapide) et **improbable** pour le joueur (probabilité Toby du coup joué ≤
  `BRILLIANT_HUMAN_PROBA_MAX` = 0,10). Analyses à `CANDIDATE_DEPTH` (16).
- Décision de Matthieu : `!!` n'exige pas de sacrifice. La difficulté peut venir d'un
  sacrifice, d'un coup tranquille ou d'un coup trouvé tard (`is_brilliant`) ; le
  critère humain passe par Toby (CAI-010). La fuite d'une pièce en prise n'est pas un
  coup tranquille (`Brilliance.is_evasion`, CAI-009).
- **Ce que l'axiome écarte** : le coup que Toby juge probable pour ce niveau, même
  unique et gagnant ; le coup presque équivalent à une alternative (écart < 0,15) ; le
  coup qui perd plus de 0,02 d'ES ; le coup évident (prise ou échec, en tête de
  l'analyse rapide, sans sacrifice).

### `!` — bon coup (`get_nags`)

- Définition opérationnelle : l'ES du joueur après son coup dépasse de 0,10 au moins
  l'ES qu'il avait après son coup précédent, et l'avantage a varié d'au moins 2 crans de
  magnitude sur la même durée (littéraux `0.1` et `2` de `get_nags`, colonnes
  `two_moves_before_score`).
- Décision de Matthieu : `!` est le NAG positif le plus objectif : il ne dépend ni de
  Toby ni du coup alternatif, seulement de l'évolution de l'évaluation.
- **Ce que l'axiome écarte** : le coup qui se contente de garder l'avantage ; tout coup
  qui perd de l'ES par rapport au meilleur (déjà classé `?!`, `?` ou `??`). Le gain est
  mesuré depuis le dernier coup du joueur : il inclut donc une erreur adverse
  intervenue entre les deux, et ne dit pas si le coup était le meilleur.

### `!?` — coup piégeux (`nags.is_speculative`)

- Définition opérationnelle : un coup qui n'est pas le meilleur coup de l'analyse, perd
  au plus `SPECULATIVE_LOSS_MAX` (0,05) d'ES, et rend l'adversaire susceptible de se
  tromper : `P_err` (somme des probabilités Toby des réponses perdant au moins
  `REPLY_LOSS_MIN` = 0,10 d'ES et moins de `REPLY_LOSS_SILLY` = 0,30) après le coup est
  ≥ `SPECULATIVE_P_ERR_MIN` (0,10), dépasse de `SPECULATIVE_P_ERR_DELTA_MIN` (0,10) celle
  après le meilleur coup, et, si la réponse la plus probable est perdante, vaut
  `SPECULATIVE_RATIO_MIN` (2) fois la probabilité de la 2e.
- Décision de Matthieu : `!?` n'est jamais le meilleur coup (décision du 2026-11-26,
  maintenue le 2026-12-12). La question d'un `!?` sur un meilleur coup clivant reste
  ouverte : à rouvrir avec des exemples du banc (SPEC-005).
- **Ce que l'axiome écarte** : le meilleur coup, même s'il pose un piège ; le coup
  quelconque dans une position déjà difficile (le piège doit venir du coup) ; les
  réponses « loufoques » (perte ≥ 0,30 d'ES) ; le piège dont la réponse la plus
  probable est perdante mais pas nettement dominante.

### `?!` — coup douteux (`get_nags`)

- Définition opérationnelle : l'ES baisse d'au moins 0,05 par rapport à la position
  avant le coup (meilleur coup) et la magnitude d'avantage varie d'au moins 1.
- **Ce que l'axiome écarte** : la perte d'ES sans changement de cran d'avantage, et la
  perte inférieure à 0,05 ; il ne regarde pas si l'adversaire a de quoi punir.

### `?` — erreur (`get_nags`)

- Définition opérationnelle : l'ES baisse d'au moins 0,20 (sans que la magnitude varie
  de 3), ou d'au moins 0,10 avec une variation de magnitude d'au moins 2.
- **Ce que l'axiome écarte** : la perte comprise entre 0,05 et 0,10 (`?!` au plus) ;
  la perte de 0,10 à 0,20 sans variation de 2 crans d'avantage.

### `??` — gaffe (`get_nags`)

- Définition opérationnelle : l'ES baisse d'au moins 0,20 **et** la magnitude d'avantage
  varie d'au moins 3.
- **Ce que l'axiome écarte** : la grosse perte d'ES qui reste dans le même régime
  d'avantage (déclassée en `?`), par exemple dans une position déjà gagnée ou perdue.

### Priorité entre critères

Un coup reçoit au plus un NAG de coup. `get_nags` applique, dans cet ordre, le premier
critère rempli, puis ajoute le NAG de position (`$10` à `$19`, `get_nag_advantage`) :

1. coup forcé : `$8`, rien d'autre ;
2. `??`, puis `?`, puis `?!` : les NAGs négatifs l'emportent sur tout NAG positif ;
3. `!!` (si le coup est candidat, voir `evaluate_candidates`) ;
4. `!` ;
5. `!?` en dernier : un coup qui mérite `!` ne reçoit jamais `!?`.

## Remplacement de Maia2 par Toby (CAI-002)

La feature ne dépend pas de CAI-002 : Maia2 rend déjà la distribution complète des
coups (`inference_each`). Elle s'implémente sur Maia2 (fiches CAI-004 à CAI-006), et
CAI-002 branche ensuite Toby sans changer le contrat des colonnes :

- `move_probs` (distribution, ajoutée par CAI-004), `likeliest_move`,
  `likeliest_move_proba` et `played_move_proba` viennent de Toby ;
- les Elo passent par les options UCI de Toby, sans décalage : `MAIA2_ELO_OFFSET`
  disparaît ;
- les étiquettes `theme` produites PEUVENT alimenter chess_coach (axes de travail).

## Coût

| | Aujourd'hui | Avec SPEC-003 (K = 6) |
| --- | --- | --- |
| Appels API par partie | 1 (résumé) | 1 (commentaires + résumé) |
| Jetons d'entrée | PGN complet | ~2 500 (préfixe en cache) + ~3 000 (dossiers) |
| Jetons de sortie | ~150 | ~1 500 à 2 000 |
| Stockfish en plus | — | MultiPV 2-3 et coup nul sur ~18 positions candidates (3K) |

Le coût par partie augmente avec la sortie, mais le nombre d'appels ne change pas.
`--batch` et le cache de prompt le réduisent ; `--deep-comments 0` revient au
comportement actuel.

## Choix et contraintes

- Le LLM rédige, il ne calcule pas : c'est ce qui rend un appel unique suffisant et
  ce qui empêche les lignes inventées.
- Indépendante du modèle de coups humains : le choix du modèle (CAI-003) ne bloque pas
  l'implémentation.
- Changement du comportement d'annotation : à signaler explicitement (règle 5 de
  `CLAUDE.md`), même si les NAGs ne changent pas.

## Critères d'acceptation

- [ ] Sur la partie 316, le sélecteur retient 9…exd5 (choix de reprise), 10…b6,
      12…Tc8 (annotation) et 14.Bxd6 parmi ses moments, avec K = 6.
- [ ] Une partie traitée déclenche exactement un appel API (compteur dans les logs) ;
      une seconde exécution sur la même partie n'en déclenche aucun.
- [ ] Aucune séquence de coups illégale ou absente du dossier de faits dans le PGN de
      sortie (test avec réponse LLM simulée contenant une ligne inventée).
- [ ] `--deep-comments 0` produit un PGN identique à la version actuelle.
- [ ] Le professeur juge au moins 3 commentaires sur 4 « utiles » sur 3 parties de
      novembre 2026 (évaluation humaine, à consigner dans `log.md`).
- [ ] `uv run inv lint` passe ; couverture ≥ 60 %.

## Grille de revue des commentaires (CAI-013)

La qualité d'un commentaire se juge, elle ne se compte pas : Matthieu note en aveugle
le commentaire d'un annotateur et celui de caissAI sur les mêmes coups
(`caissAI-revue`, protocole dans SPEC-005). Chaque critère vaut 0, 1 ou 2.

| Critère | 2 points si… |
| --- | --- |
| Idée | l'idée du coup est juste et dite en mots d'échecs |
| Plan | le commentaire situe le coup dans le plan d'un camp ou de l'autre |
| Alternative | il dit ce qu'il fallait faire, ou ce que le coup empêche |
| Leçon | il en tire un principe réutilisable |
| Sans récitation | il n'enchaîne pas de lignes sans les expliquer |

Le total va de 0 à 10. La revue dit quoi changer dans la consigne du LLM ; elle ne la
change pas.
