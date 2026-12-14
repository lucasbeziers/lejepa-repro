# Plan : reproduire « When does LeJEPA learn a World Model? » (Table 1)

> Papier : Klindt, LeCun, Balestriero, arXiv 2605.26379 (v2). Code : github.com/klindtlab/lejepa-identifiability @ `de7503f` (licence MIT).
> Rédigé le 6 déc. 2026. **Statut : planification terminée et validée le 6 déc.** Autonomie accordée par le propriétaire : Claude fusionne les PR et lance les calculs Modal du plan jusqu'à **60 $** ; toute publication publique et la soumission restent soumises à son accord. Rendu du hackathon : 13 déc. 2026.
> Légende : ✅ vérifié (source citée), 🟡 hypothèse, 🧭 décision à valider par le propriétaire.

## 1. Le claim officiel (✅ fiche du Space `Neurips-2026-MLIntern-Repro/papers`, fichier `data/p/2605.26379.json`)

Copie exacte : `official_claim_card.json` ; image de la table : `paper_table1.webp`.

- **Claim** : « Under the source Gaussian latent/nonlinear mixing experiment, batch-statistic regularizers sustain near-linear recovery to high dimension, while fixed-width InfoNCE degrades and the largest SIGReg condition is sensitive to batch budget. »
- **Source** : Table 1 (« Scaling Comparison Across Regularizers », moyenne ± écart-type, 5 seeds).
- **Chiffres cités par la fiche** : à N = 2048, R²(h→z) SIGReg 0,999043 ± 7,9e-7, VICReg 0,999094 ± 7,5e-7, InfoNCE 0,727140 ± 1,0e-4. À N = 4096, batch 256 : SIGReg ≈ 0,663, VICReg 0,652, InfoNCE 0,727111 ± 2e-5. Batch 1024 : SIGReg 0,999449 (3 seeds). InfoNCE non monotone (N = 16 : 0,999880).
- **« Counts as reproduced if »** : contrats d'origine (mixing, run, objectif, sonde), résultats complets tous seeds, incertitude correcte et preuves de ressources ; « no numerical tolerance or reference/grader pass invented ». **Il n'y a pas de critère de falsification chiffré** (contrairement à COCOCO) : c'est à nous de fixer les critères (🧭 D2).
- **Tâche** : « Reproduce complete high-dimensional recovery/objective/batch-budget curves ».

Note : le dataset `papers` (1046 lignes, 13 nov.) ne contient pas ce papier ; la liste à jour (2 075 papiers) est le Space. ✅

## 2. Ce que le dépôt permet (✅ lecture du code au commit figé)

| Élément | État |
|---|---|
| Entraînement (`run.py`, `engine.py`, `configs/scaling.yaml`) | Présent : AdamW lr 3e-3, 20 000 pas, batch 256, ρ 0,95, λ SIGReg 1e-6, encodeur « matched » 4 couches, mixing RealNVP, LR constante puis cosinus, données générées en ligne. |
| Les trois objectifs | `--mode lejepa` (SIGReg), `--mode whiten` (= « VICReg » du papier : seulement ‖Cov(h) − I‖², λ = 0,5 ; ce n'est pas le VICReg original), `--mode infonce` (noyau gaussien σ = 1). |
| Métrique | R²(h→z) par moindres carrés **sur le même jeu de 10 000 points** (ajusté et noté sur les mêmes points, pas de jeu séparé). |
| Table | `analysis/make_table_scaling.py` produit la Table 1 et les Tables 6–8 (écart-type `np.std`, ddof = 0 ; valeurs tronquées, pas arrondies). |
| Résultats des auteurs | **Non publiés** (ni JSON ni checkpoints) : tout doit être recalculé. |

Écarts code / papier trouvés :
1. La config et le script SLURM s'arrêtent à **N = 1024** ; la Table 1 va jusqu'à 2048 et 4096 (`--N 2048` marche en ligne de commande). La légende dans le code dit encore « up to N = 1024 » : la v2 du papier a ajouté des lignes.
2. **Pas d'option batch** : le « sauvetage » batch 1024 demande une config dérivée. Les 3 seeds utilisés ne sont pas dits (🟡 0, 1, 2).
3. Sélection K = 3 pour N ≤ 32 : chaque essai k change le seed de **l'encodeur ET du mixing** (seed + 1000k), puis garde la plus petite perte finale. On choisit donc parmi trois « mondes » différents. À documenter, pas à corriger.
4. Avec 10 000 points et 4 097 paramètres par sortie à N = 4096, un R² mesuré sur les points d'ajustement est gonflé. La fiche le signale.
5. Matériel des auteurs : V100 (SLURM, 12 h par N pour 15 runs jusqu'à N = 1024). Modal n'a pas de V100.
6. La PR #1 du dépôt ne touche que les preuves Lean (hors claim).

## 3. Budget de calcul

Mesures gratuites sur le CPU du conteneur (4 cœurs, ✅) : par pas, N = 256 : 46 / 33 / 83 ms (SIGReg / VICReg / InfoNCE) ; N = 2048 : 252 / 281 / 637 ms ; évaluation N = 2048 : 14 s. Un run N = 2048 prend donc 1,5 à 4 h de CPU : **le GPU est nécessaire pour N ≥ 512**.

Nombre d'entraînements pour la Table 1 complète : N 2→32 : 5 × 3 objectifs × 5 seeds × K = 3 = 225 (petits) ; N 64→4096 : 7 × 3 × 5 = 105 ; sauvetage : 3. **Total 333.**

Estimation GPU (🟡 non mesurée, à confirmer par une sonde de 10 min) : 1 à 6 min par run selon N, soit environ 10 à 15 h de GPU.

| Périmètre | Runs | L4 (~0,80 $/h) | A100 40 Go (~2,1 $/h) |
|---|---|---|---|
| A. Cœur : N = 16, 2048, 4096 + sauvetage | 3 + 45 + 15 + 15 = 78 | ~2–4 $ | ~5–8 $ |
| B. Table 1 complète (+ Tables 6–8 gratuites, mêmes runs) | 333 | ~8–12 $ | ~20–30 $ |
| B + courbes de batch (périmètre retenu) | ~375 | ~10–16 $ | ~25–40 $ |

Tarifs Modal à revérifier sur modal.com/pricing. Crédits Modal restants ≈ 90 $. Les petits N peuvent tourner sur CPU Modal (moins cher).


### 3 bis. Budget mesuré (✅ sonde du 6 déc., `probe/probe_results.json`, torch 2.8.0 + CUDA 12.8, Python 3.11)

| Cellule (batch 256 sauf mention) | L4 : min / run | A100 40 Go : min / run | Mémoire max |
|---|---|---|---|
| N = 16, 3 objectifs | 1,3–1,6 | 1,3–1,5 | < 0,1 Go |
| N = 512, SIGReg / VICReg / InfoNCE | 1,5 / 1,4 / 3,0 | 1,5 / 1,4 / 1,6 | 0,6 Go |
| N = 2048 | 2,5 / 2,8 / 12,6 | 1,9 / 1,9 / 3,3 | 2,3 Go |
| N = 4096 | 13,5 / 15,3 / 33,8 | 4,7 / 5,4 / 8,4 | 4,7 Go |
| N = 4096, SIGReg batch 1024 / 2048 | 24,7 / 41,2 | 10,2 / 17,5 | 2,2 Go |
| N = 4096, InfoNCE batch 1024 | OOM | OOM | > 40 Go |

- Jusqu'à N = 512, le pas coûte ~4 ms sur les deux GPU (limité par Python) : la L4 suffit. Au-delà, l'A100 est 2,5 à 4 fois plus rapide.
- Déterminisme : deux runs identiques au bit près sur un même type de GPU ; L4 et A100 donnent de petites différences (R² 0,86379 contre 0,86339 après 1 000 pas). Donc chaque cellule (N, objectif, batch) tourne entièrement sur un seul type de GPU, noté dans les résultats.
- Total estimé (~375 runs, prix Modal à revérifier : L4 ≈ 0,80 $/h, A100 40 Go ≈ 2,10 $/h) : tout L4 ≈ 31 h ≈ 25 $ ; tout A100 ≈ 15,5 h ≈ 33 $ ; **mixte (L4 pour N ≤ 512, A100 au-delà) ≈ 7 h L4 + 8,6 h A100 ≈ 24 $**. La grille de batch représente à elle seule environ 40 % du coût.
- Coût de la sonde : ≈ 0,15 $.

## 4. Réutilisé de COCOCO

Structure `repro/config/claim.json` + `paper_numbers.json` (valeurs de la Table 1 recopiées à la main), `verdict.py`, tests ; code amont figé et non modifié (configs dérivées à part) ; Modal lancé via HF Jobs (lanceur cpu-basic, secrets `MODAL_TOKEN_*`) ; Space statique ; trace d'agent réexportée à la fin ; rien de public sans l'accord du propriétaire ; takeaway écrit par le propriétaire.


## 4 bis. Périmètre principal, aligné mot pour mot sur la tâche (✅ validé par le propriétaire le 6 déc.)

Tâche officielle : « Reproduce complete high-dimensional **recovery** / **objective** / **batch-budget** curves with independently authenticated **pair**, **selection** and **probe** contracts. »

| Mot de la tâche | Ce qu'on livre |
|---|---|
| recovery curves | Table 1 complète : R²(h→z) et R²(z→h), N = 2 → 4096, 3 objectifs, 5 seeds (333 entraînements), plus les Tables 6–8 (orthogonalité, Procrustes, pertes finales), tirées des mêmes runs. |
| objective curves | Pertes au fil de l'entraînement (alignement, SIGReg, blanchiment, InfoNCE, totale) et R² au fil des pas, déjà enregistrés par le code tous les 500 pas. Une figure par N et par objectif. |
| batch-budget curves | Nouvelle grille : N ∈ {2048, 4096} × batch ∈ {256, 512, 1024, 2048} × {SIGReg, VICReg}, 3 seeds (0, 1, 2). InfoNCE jusqu'au batch 512 seulement : à N = 4096, le batch 1024 sature une A100 40 Go (mesuré, OOM). Environ 40 runs de plus. |
| pair contract | Test écrit par nous : corrélation empirique des paires, loi marginale N(0, 1), et vérification de ce que l'encodeur reçoit vraiment. 🟡 Constat à vérifier dans le PDF : à l'entraînement, le code tire **deux vues** ρz + √(1−ρ²)η à partir de z. La corrélation entre les deux vues vaut donc ρ² ≈ 0,9025, et non ρ = 0,95. À l'évaluation, la paire est (z, z′) avec une corrélation ρ. |
| selection contract | Pour N ≤ 32, les 3 essais (k = 0, 1, 2) sont **tous sauvegardés**, pas seulement le gagnant. On montre la règle (plus petite perte finale, mesurée sur **un seul mini-batch** au pas 20 000), le fait que chaque essai change aussi le mixing, et l'effet de la sélection sur R². |
| probe contract | On sauvegarde l'état de chaque encodeur ; le mixing se reconstruit à partir du seed. On recalcule ensuite R² avec notre propre code (numpy float64, et scikit-learn comme second contrôle), de deux façons : sur les mêmes points (comme le papier) et sur 10 000 points neufs (jeu séparé). L'écart entre les deux est rapporté, surtout à N = 4096. |
| resource evidence | Pour chaque run : GPU, durée, mémoire maximale, versions de torch, CUDA et Python, coût Modal. |
| source-correct uncertainty | Écart-type `np.std` (ddof = 0) comme le script des auteurs, valeurs tronquées comme la table. Le sauvetage batch 1024 est sur 3 seeds. |

Règle d'implémentation : le code amont reste **intact**. Un script à nous appelle `run.run_single` pour chaque essai k et ajoute la sauvegarde (encodeur, ressources, tous les essais). Les configs dérivées (N = 2048, 4096, autres batchs) sont dans notre dépôt.

### Critères de verdict (✅ D2 validé par le propriétaire le 6 déc.)
- **V0, contrats** : le test des paires, la vérification de la sélection et la sonde indépendante passent tous. La sonde indépendante doit retrouver le R² du code à 1e-6 près sur les mêmes points.
- **V1** : SIGReg et VICReg ont R²(h→z) > 0,999 pour tout N ≤ 2048.
- **V2** : InfoNCE a R² ≥ 0,99 à N = 16, mais < 0,90 dès N ≥ 64.
- **V3** : à N = 4096 avec batch 256, SIGReg et VICReg restent sous 0,999 ; avec batch 1024, SIGReg repasse au-dessus. La courbe de batch dit à partir de quel batch SIGReg est sauvé.

## 5. Décisions à valider (🧭), dans l'ordre

- **D1. Périmètre** : ✅ **décidé par le propriétaire le 6 déc. : B, Table 1 complète (333 runs).**
- **D2. Critères de verdict** : ✅ validé le 6 déc. dans sa version révisée (V0 contrats + V1–V3, voir §4 bis). Version initiale ci-dessous pour l'historique :
  - V1 : SIGReg et VICReg ont R²(h→z) > 0,999 pour tout N ≤ 2048 (moyenne sur 5 seeds).
  - V2 : InfoNCE a R² ≥ 0,99 à N = 16 mais < 0,90 à N ≥ 64 (« matches at low N, degrades at scale »).
  - V3 : à N = 4096, batch 256, SIGReg et VICReg < 0,999 ; avec batch 1024, SIGReg > 0,999.
  - Vérifié si V1–V3 passent ; réfuté si l'un échoue nettement ; non concluant sinon. Les écarts chiffrés à la Table 1 sont rapportés mais n'entrent pas dans le verdict.
- **D3. GPU** : ✅ décidé par le propriétaire le 6 déc. après la sonde : **A100 40 Go partout** (≈ 33 $ estimés, un seul matériel pour toute la table).
- **D4. Dépôt GitHub** : ✅ option A choisie le 6 déc. (code sur GitHub, une PR par étape, Space généré depuis le dépôt). Le propriétaire le crée (ex. `lejepa-scaling-repro`, privé). Attention : le dépôt COCOCO est inaccessible depuis le 5 déc. ; il faudra vérifier que le nouveau est bien visible ici.
- **D5. Catégorie build** : ✅ décidé par le propriétaire le 6 déc. : **Open artifact + Explainer** (+ case Modal). Workflow app écarté (Gradio exige PRO), RL env trop lourd, Falsification seulement si verdict réfuté. Options d'origine : Open artifact (dataset des 333 résultats + courbes) ; Explainer (pourquoi la gaussienne, ou la largeur du noyau d'InfoNCE) ; Falsification si V3 ou autre échoue.
- **D6. Extras hors verdict** (plus tard) : R² sur un jeu séparé ; σ d'InfoNCE ∝ √N ; effet de la sélection K = 3 ; sensibilité au batch à N = 2048 / 4096.

## 6. Étapes (une branche + une PR par étape)

1. Dépôt, config du claim, tests, smoke CPU (gratuit).
2. Sonde Modal (timing + déterminisme, < 1 $).
3. Run principal (périmètre D1).
4. Extras (D6).
5. Space statique, artefacts, trace (privés).
6. Publication (accord du propriétaire), takeaway et formulaire (le propriétaire).

## 7. Organisation du dépôt (✅ option A validée le 6 déc. : GitHub = source, Space généré)

```
lejepa-table1-repro/
├── README.md                ← devient le README du Space : verdict, tableau papier/obtenu, relancer
├── reproduce.sh             ← LE script unique de bout en bout (local GPU ou --modal)
├── env/                     ← versions exactes : requirements.lock, définition de l'image Modal, commit amont
├── repro/
│   ├── config/              ← claim_card.json (fiche officielle), paper_numbers.json (Tables 1, 6–8),
│   │                          grid.yaml (les ~375 runs), criteria.json (V0–V3)
│   ├── run_cell.py          ← appelle le code amont intact, sauvegarde tous les essais K, encodeurs, ressources
│   ├── modal_app.py, launch_via_hf_job.py
│   ├── contracts/           ← pair.py, selection.py, probe.py (nos vérifications indépendantes)
│   ├── analysis/            ← aggregate.py, tables.py, figures.py, verdict.py
│   └── tests/
├── results/                 ← table1.csv, batch_curves.csv, contracts.json, verdict.json, figures/
├── logs/                    ← main/, batch/, probe/, failed/ (les échecs aussi)
├── space/                   ← page statique du Space, générée depuis results/
├── explainer/               ← page de l'Explainer (Space séparé)
└── docs/                    ← PLAN.md, DEVIATIONS.md (écarts code/papier), RESOURCES.md
```

Sur le Hub : Space de reproduction, Space Explainer, dataset des runs (= Open artifact, avec fiche), dataset de la trace.

## 8. Couverture case par case de la Table 1 (✅ vérifié le 6 déc. contre le code)

| Partie de la table | Clé dans les JSON du code | Runs qui la produisent | Règle d'agrégation (celle de `make_table_scaling.py`) |
|---|---|---|---|
| Lignes N = 2 … 2048 | `N` | grille principale, batch 256 | une ligne par N |
| Colonne Mixing R²(x→z) | `r2_xz` | les 15 runs de chaque N (3 objectifs × 5 seeds) | moyenne et `np.std` sur les 15 runs, **tous objectifs confondus** ; pour N ≥ 64 la valeur ne dépend que du seed (même mixing, même jeu d'éval.) |
| Colonnes SIGReg / VICReg / InfoNCE R²(h→z) | `r2_hz` | modes `lejepa` / `whiten` / `infonce`, 5 seeds | moyenne et `np.std` (ddof 0) sur 5 seeds ; pour N ≤ 32, chaque seed = meilleur des 3 essais K |
| En-têtes « ± std × 10^k » | — | — | échelle calculée par `column_scale`, valeurs tronquées (`math.floor`), pas arrondies |
| Ligne N = 4096, Mixing et InfoNCE | `r2_xz`, `r2_hz` | grille principale, batch 256, 5 seeds | comme les autres lignes |
| Ligne N = 4096, SIGReg « 0.663 » et VICReg « 0.652 » | `r2_hz` | batch 256, 5 seeds | le papier n'affiche ni écart-type ni nombre de seeds : on donnera moyenne ± std sur 5 seeds et chaque seed |
| Ligne N = 4096, SIGReg « → 0.999449† » | `r2_hz` | sauvetage batch 1024, 3 seeds (🟡 0, 1, 2) | moyenne ± std sur 3 seeds (le papier ne donne pas l'écart-type) |

Points d'attention trouvés pendant la vérification :
- Le script des auteurs ne sait pas produire la ligne 4096 (flèche, †, cases sans écart-type) : elle a été écrite à la main. Notre `tables.py` la reconstruit explicitement.
- Le nom de fichier d'un run ne contient pas le batch (`N=4096_lejepa_seed=0.json`) : un run batch 1024 **écraserait** le run batch 256 du même seed s'il allait dans le même dossier. Chaque batch aura donc son propre dossier de sortie (`results/scaling_b1024/`, etc.).
- Les Tables 6–8 (orthogonalité, Procrustes, pertes finales par objectif) sortent des mêmes JSON (`orth_err`, `procrustes_mse`, `final_*`) : aucun run en plus.
- Aucune case n'exige de calcul hors du plan : les 12 lignes × 4 colonnes + le sauvetage sont couvertes par la grille principale (330 entraînements) et les 3 runs batch 1024.

## 9. Design (✅ validé le 6 déc.)

- Ordre de la page validé (§ sujet 3 : verdict, claim, cartes V0–V3, courbe principale 1 − R² en log, Table 1, courbes de batch, courbes d'objectif, contrats, ressources).
- Charte visuelle : **Bloc**, comme l'Explainer COCOCO. Référence : doc « Charte Bloc · version générique » (https://claude.ai/artifact/Wk3K8NLKmUq4NtgHJEb3Ha). Kit réutilisable : `bloc.css` + `fonts/` du Space public `LucasBeziers/cococo-consistency-explainer`.
- Adaptation à prévoir : Bloc trace les courbes en encre, sans couleur de thème. Pour 3 objectifs sur un même graphique, on les distingue par le style de trait (plein, tirets, pointillés) et des marqueurs, avec une étiquette au bout de chaque courbe. La couleur d'action reste pour le point mis en avant.
- Bloc impose le point décimal (0.999043) : on garde ce format dans le Space, comme le papier.

## 10. Points non vérifiables : résolution par le code et le PDF (✅ 6 déc.)

Sources : tout l'historique git du dépôt (26 commits, branches `main`, `gh-pages`, PR #1) et le PDF v2 (copié dans ce dossier, Annexes H.3, H.4, H.10, Tables 6–9).

| Point | Code | PDF | Statut |
|---|---|---|---|
| Lignes N = 2048 et 4096 | **Absentes de tout l'historique** : configs, scripts SLURM et site web s'arrêtent à 1024. Le code des runs 2048/4096 n'a jamais été publié. | H.10 : N ∈ {2¹ … 2¹²}, 5 seeds | On les lance avec `--N`, en suivant le PDF |
| Taille du jeu d'évaluation | Toujours 10 000 points | H.10 : « for N > 1250 the evaluation set grows to **8N points** » (16 384 à N = 2048, 32 768 à N = 4096) | **Écart code/papier. ✅ Décidé le 6 déc. :** on suit le PDF, car ça touche les cases clés du claim (N = 2048 et 4096). L'entraînement garde le code tel quel (10 000 points pour les courbes) ; l'évaluation finale à 8N points est refaite sur les encodeurs sauvegardés, avec la fonction de métrique des auteurs (≈ 10 s par run). Les deux valeurs sont rapportées |
| Paires d'entraînement | Deux vues ρz + √(1−ρ²)η tirées du même z : corrélation ρ² ≈ 0,9025 | H.3 : paire (z, z′) avec z′ = ρz + √(1−ρ²)η : corrélation ρ = 0,95 | **Écart code/papier confirmé.** Reproduction avec le code (c'est lui qui a produit les chiffres) ; le contrat des paires le documente ; une variante « paires du papier » est proposée en extra |
| Sélection K = 3 | Plus petite perte finale (un mini-batch), seed + 1000k change aussi le mixing | H.10 : « train K = 3 encoders per seed and select the one with lowest final loss » pour N ≤ 32 | Résolu, cohérent |
| Batch 1024 à N = 4096 | Pas d'option batch | Table 9 : SIGReg batch 1024, 3 seeds, R² 0,99945 ± 2e-7, orth 0,027, align 0,049 | Résolu sauf **quels 3 seeds** : introuvable dans le code comme dans le PDF → 🟡 seeds 0, 1, 2, écrit dans le Space |
| Valeurs 0,663 et 0,652 | — | Table 9 : SIGReg 0,663 ± 0,001 et VICReg 0,652 ± 0,002, **5 seeds** ; InfoNCE 0,727 | Résolu |
| Runs « 1024 slices » | SIGReg accepte `n_slices`, mais `engine.py` l'instancie toujours avec 256 | Table 9 : SIGReg 1024 slices à batch 256 et à batch 1024, **1 seed** chacun (0,663 et 0,99945) | À ajouter : 2 runs (🟡 seed 0), via notre script qui passe `n_slices` sans modifier le code amont |
| Seuil de batch qui sauve SIGReg | — | H.10 : « We have not determined the exact transition batch size » | Notre courbe de batch y répond : valeur ajoutée de la repro |
| Colonnes des Tables 6–8 | Toutes dans les JSON (`r2_zx`, `r2_xz`, `r2_zh`, `r2_hz`, `orth_err_normalized`, `final_align`, `final_sigreg` / `final_whiten`) | Tables 6–8 | Résolu |
| Matériel des auteurs | SLURM : V100, 4 CPU, 16 Go | Rien | Non résolu (non demandé par le claim) |

## 11. Étapes et calendrier (✅ ordre validé le 6 déc. ; dates indicatives seulement ; rendu le 13 déc. 23h59 AoE)

| # | Quand | Étape (une branche + une PR) | Coût Modal | Ce que fait le propriétaire |
|---|---|---|---|---|
| 0 | 6 déc. | Planification (ce document) | 0,15 $ (sonde) | Valide le plan, crée le dépôt GitHub privé |
| 1 | 7 déc. | Squelette du dépôt, configs (fiche du claim, chiffres des Tables 1 et 6–9, grille des runs, critères V0–V3), contrats et tests, smoke CPU à N = 16 | 0 $ | Relit la PR |
| 2 | 7–8 déc. | `run_cell.py`, image Modal, lanceur HF Jobs ; smoke Modal (une cellule par N, peu de pas) | ~1 $ | Relit la PR |
| 3 | 8 déc. | Run principal Table 1 (330 entraînements) + évaluation finale à 8N | ~18 $ | — |
| 4 | 9 déc. | Courbes de batch, sauvetage batch 1024, runs « 1024 slices » | ~15 $ | — |
| 5 | 9–10 déc. | Analyse : tables, contrats, verdict, figures | 0 $ | Lit le verdict |
| 6 | 10–11 déc. | Space de reproduction (Bloc) + dataset des runs avec fiche (Open artifact), en privé | 0 $ | Valide le Space |
| 7 | 11–12 déc. | Explainer (Bloc), en privé | 0 $ | Écrit la section « pourquoi ce concept » |
| 8 | 12 déc. | Trace réexportée, README final, nettoyage des données perso | 0 $ | Donne son accord pour rendre public |
| 9 | 13 déc. | Soumission | 0 $ | Écrit le takeaway et remplit le formulaire |

Total Modal estimé ≈ 35 $ (crédits restants ≈ 90 $). Marge : 1 jour (14 déc. avant 19h59).
Extras (D6) : abandonnés, sauf ce qui est déjà dans le périmètre principal, selon la règle du propriétaire « n'ajouter que ce qui sert le claim ».
