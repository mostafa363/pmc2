# Jour 2 — PMC sur données structurées (Keras / TensorBoard)

Trois classifieurs sur trois datasets réels : régression (California Housing),
classification binaire (Pima Diabetes), multiclassification (Wine Quality),
avec diagnostic TensorBoard, régularisation (L2, Dropout, BatchNorm, Early
Stopping) et tuning keras-tuner. Un pipeline bonus sur un dataset personnel
(Breast Cancer).

## Structure du repo

| Fichier | Phase | Contenu |
|---|---|---|
| `phase1_pipeline_california.py` | 1 | Chargement, split train/val/test, normalisation propre |
| `phase2_baseline_regression.py` | 2 | Baseline PMC régression (MSE/MAE) |
| `phase3_tensorboard_california.py` | 3 | Deux runs TensorBoard : normalisé vs brut |
| `phase4_pima_baseline.py` | 4 | Baseline classification binaire Pima |
| `phase5_pima_regularisation.py` | 5 | L2 + Early Stopping + Dropout, 3 configs comparées |
| `phase6_pima_kerastuner.py` | 6 | RandomSearch keras-tuner, 15 trials |
| `phase7_wine_baseline.py` | 7 | Baseline multiclass Wine Quality (3 classes agrégées) |
| `phase8_wine_batchnorm.py` | 8 | BatchNorm : 4 configs, placement avant/après activation |
| `phase9_custom_breast_cancer.py` | 9B | Pipeline complet sur dataset personnel |
| `logs/` | 3, 8, 9 | Runs TensorBoard (`tensorboard --logdir=logs`) |

## Hypothèses (posées AVANT de remplir le tableau — Phase 9)

**(a) Quel dataset profite le plus de la régularisation ?** Pima. C'est le
plus petit (768 exemples) pour une architecture 64→32 (~2 700 paramètres) :
le ratio paramètres/exemples est le plus défavorable, donc l'overfitting y
est le plus fort et L2 + Early Stopping devraient y rapporter le plus.

**(b) Lequel le moins ?** California Housing. Avec 20 640 exemples pour la
même architecture, le réseau n'a pas la capacité de mémoriser : train et val
devraient descendre ensemble, et la régularisation ne corrigera presque rien.

**(c) Quel facteur explique le plus l'écart ?** La taille du dataset (ratio
exemples/paramètres), devant le déséquilibre de classes. Le déséquilibre
(Wine, 82 % de "medium") fausse surtout la *lecture* de l'accuracy, pas la
généralisation elle-même.

## Tableau comparatif cross-dataset (Phase 9 — Partie A)

_(à remplir avec les chiffres réels des runs)_

| Dataset | Tâche | val_accuracy / val_MAE | val_loss finale | Epochs réels | Meilleur lr | Meilleure taille couche | Régularisation |
|---|---|---|---|---|---|---|---|
| California Housing | Régression | | | | N/A | | Aucune (baseline) |
| Pima Diabetes | Classification binaire | | | | | | L2 + Early Stopping |
| Wine Quality | Multiclassification | | | | N/A | | L2 + BatchNorm |
