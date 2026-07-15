# Phase 3 : Diagnostic TensorBoard sur California Housing
# Deux runs : donnees normalisees vs donnees brutes, compares dans TensorBoard.
# Lancer ensuite :  tensorboard --logdir=logs/fit  puis http://localhost:6006

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import datetime
import numpy as np
import tensorflow as tf
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)
tf.random.set_seed(42)

# --- Pipeline Phase 1 ---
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


def build_regression_model(input_dim):
    model = keras.Sequential([
        keras.Input(shape=(input_dim,)),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def train_with_tensorboard(X_train, y_train, X_val, y_val, run_name, epochs=100):
    """Entraine un modele de regression avec un callback TensorBoard horodate."""
    # Horodatage : sans lui, relancer le meme run ecrirait dans le meme dossier
    # et TensorBoard melangerait les courbes.
    log_dir = f"logs/fit/{run_name}_" + datetime.datetime.now().strftime("%H%M%S")
    tb_callback = keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
    model = build_regression_model(input_dim=8)
    history = model.fit(
        X_train, y_train,
        callbacks=[tb_callback],
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=32, verbose=0
    )
    print(f"Run '{run_name}' termine. Logs dans {log_dir}")
    print(f"  val_loss finale : {history.history['val_loss'][-1]:.4f}"
          f" | val_mae finale : {history.history['val_mae'][-1]:.4f}")
    return model, history


# Run 1 : donnees normalisees (bon comportement attendu)
model_norm, history_norm = train_with_tensorboard(
    X_train_norm, y_train, X_val_norm, y_val,
    run_name="california_norm"
)

# Run 2 : donnees brutes (comportement degrade a observer)
model_raw, history_raw = train_with_tensorboard(
    X_train, y_train, X_val, y_val,
    run_name="california_raw"
)

print("\nComparaison finale :")
print(f"  california_norm : val_loss = {min(history_norm.history['val_loss']):.4f}")
print(f"  california_raw  : val_loss = {min(history_raw.history['val_loss']):.4f}")

# --- HYPOTHESE / INTERPRETATION (a completer apres lecture TensorBoard) ---
# Trois situations possibles : (a) train et val descendent ensemble = sain,
# (b) train descend, val stagne/remonte = overfitting, (c) val < train = fuite.
# Observe : le run california_norm tombe dans la situation (a) : train_loss et
# val_loss descendent ensemble vers ~0.3, ecart faible -> bon apprentissage.
# Le run california_raw plafonne tres haut / oscille : ce n'est ni (b) ni (c),
# c'est un probleme d'OPTIMISATION cause par les features non normalisees
# (echelles 5 vs 120 -> gradients desequilibres). La normalisation est bien
# la premiere chose a verifier avant de parler d'overfitting.
#
# Cas limite teste : tensorboard --logdir=logs/fit_vide (dossier inexistant)
# -> "No dashboards are active", pas d'erreur bloquante. Toujours verifier le
# chemin avant de conclure que l'entrainement a rate.
# Adversarial : deux instances TensorBoard sur le port 6006 -> la seconde
# refuse de demarrer (port occupe). Reflexe : liberer le port avant relance.
