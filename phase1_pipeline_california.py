# Phase 1 : Environnement et pipeline de donnees (California Housing)
#
# DECISION EN AMONT : deux ordres possibles pour le pipeline.
#   (a) scaler.fit(X) puis split
#   (b) split puis scaler.fit(X_train)
# Je choisis (b) : le scaler doit etre fitte sur X_train UNIQUEMENT.
# Pourquoi : si on fitte le scaler sur X entier (option a), la moyenne et
# l'ecart-type "voient" les donnees du test set avant l'evaluation. C'est du
# data leakage : le test n'est plus vraiment "jamais vu", et les scores
# deviennent trop optimistes. Preuve empirique en bas de script : avec (a),
# X_test_norm.mean(axis=0) est quasi exactement 0 (comme le train), alors
# qu'avec (b) il en est legerement eloigne -- ce qui est normal pour des
# donnees jamais vues.

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Charger le dataset
housing = fetch_california_housing()
X, y = housing.data, housing.target

# Premier split train/test (80/20)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Second split train/val (val = 20% du train)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42
)

# StandardScaler fitte sur X_train UNIQUEMENT (choix (b), cf. en-tete)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm = scaler.transform(X_val)    # meme scaler, pas de re-fit
X_test_norm = scaler.transform(X_test)  # idem

# Shapes
print(f"X_train shape : {X_train.shape}")
print(f"X_val shape   : {X_val.shape}")
print(f"X_test shape  : {X_test.shape}")

# Stats descriptives du train normalise
print("\nX_train_norm mean (par feature) :", np.round(X_train_norm.mean(axis=0), 4))
print("X_train_norm std  (par feature) :", np.round(X_train_norm.std(axis=0), 4))

# Feature names + verification qu'il y en a bien 8
print("\nFeature names :", housing.feature_names)
assert len(housing.feature_names) == 8, "Il devrait y avoir 8 features !"
print("Nombre de features : OK (8)")

# --- Edge case : comparaison avec la version data-leakage (option a) ---
scaler_leak = StandardScaler().fit(X)  # fitte sur TOUT X : leakage
X_test_leak = scaler_leak.transform(X_test)
print("\n--- Comparaison leakage vs propre ---")
print("X_test_norm.mean(axis=0)  (b, propre)  :", np.round(X_test_norm.mean(axis=0), 4))
print("X_test_leak.mean(axis=0)  (a, leakage) :", np.round(X_test_leak.mean(axis=0), 4))
# Observation : avec (a) les moyennes du test sont artificiellement proches de 0
# car le scaler a "vu" le test. Avec (b) elles s'en ecartent legerement : normal.

# --- Adversarial : entree aberrante ---
X_extreme = np.array([[99999, -99999, 0, 0, 0, 0, 37.0, -120.0]])
X_extreme_norm = scaler.transform(X_extreme)
print("\nX_extreme normalise :", np.round(X_extreme_norm, 2))
print(f"MedInc normalise = {X_extreme_norm[0][0]:.1f} ecarts-types !")
# Ce que ca dit : StandardScaler ne borne rien. Un outlier en production
# arrive au reseau avec une valeur enorme (~52000 sigmas ici) et produit une
# prediction absurde sans aucun garde-fou. En prod il faut valider/clipper
# les entrees en amont du modele.
