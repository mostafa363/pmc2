# Phase 2 : Baseline PMC regression California Housing
#
# POURQUOI PAS activation='sigmoid' EN SORTIE ?
# La sigmoid ecrase la sortie dans (0, 1). Or la cible (prix median) va de
# ~0.15 a 5.0 (centaines de milliers de $). Le modele ne pourrait JAMAIS
# predire une valeur > 1 : il plafonnerait sur la grande majorite des maisons.
# Le training tourne et la loss descend (le modele fait "au mieux" dans sa
# prison [0,1]), mais le modele est inutilisable. Regression = sortie lineaire
# (pas d'activation), pour couvrir tout l'espace des valeurs reelles.

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)
tf.random.set_seed(42)

# --- Pipeline Phase 1 (split puis fit du scaler sur le train uniquement) ---
housing = fetch_california_housing()
X, y = housing.data, housing.target
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm = scaler.transform(X_val)
X_test_norm = scaler.transform(X_test)


def build_regression_model(input_dim):
    model = keras.Sequential([
        keras.Input(shape=(input_dim,)),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)  # sortie lineaire : regression = valeur continue
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


model = build_regression_model(input_dim=8)
model.summary()

history = model.fit(
    X_train_norm, y_train,
    epochs=100, batch_size=32,
    validation_data=(X_val_norm, y_val),
    verbose=1
)

test_loss, test_mae = model.evaluate(X_test_norm, y_test, verbose=0)
print(f"\nMAE test : {test_mae:.4f} (en centaines de milliers de $)")
print(f"Soit environ {test_mae * 100000:.0f} $ d'erreur moyenne")

# Verification happy path
assert test_mae < 1.0, "MAE test devrait etre < 1.0 pour un baseline correct"
print("Happy path OK : MAE test < 1.0")

# --- Notes edge case / adversarial (tests faits a la main, resume) ---
# batch_size=1 (SGD pur) : courbes tres bruitees, tres lent (13k steps/epoch).
# batch_size=len(X_train) (Batch GD) : courbes lisses mais convergence lente
#   en nombre d'epochs a lr egal. Le mini-batch 32 est le bon compromis :
#   il converge en moins d'epochs "utiles" de wall time que les deux extremes.
# Sans normalisation : Latitude/Longitude (~35-120 en valeur absolue) vs
#   AveRooms (~5) creent des gradients desequilibres, la loss initiale monte
#   a plusieurs milliers et oscille. Adam finit par converger mais bien plus
#   lentement ; SGD lr=0.001 diverge carrement. Adam > SGD en epochs sur ce
#   dataset normalise.
