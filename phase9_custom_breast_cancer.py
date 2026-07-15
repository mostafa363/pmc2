# Phase 9 - Partie B : pipeline complet sur dataset personnel
# Dataset choisi : sklearn.datasets.load_breast_cancer()
#   - binaire (malin=0 / benin=1), 569 exemples, 30 features
#   - meme structure que Pima mais 30 features -> plus d'occasions
#     d'overfitting, donc terrain ideal pour L2 + EarlyStopping.

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import datetime
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers, regularizers

np.random.seed(42)
tf.random.set_seed(42)

# Chargement + exploration
data = load_breast_cancer()
X, y = data.data, data.target
print(f"Shape : {X.shape}")
print(f"Distribution des classes : {np.bincount(y)} "
      f"({np.bincount(y)[1] / len(y) * 100:.1f}% de classe 1 / benin)")

# Split 80/20 stratifie (classification)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalisation : scaler fitte sur le train uniquement
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)


def build_model(optimizer='adam'):
    # 30 features / 569 exemples : L2 des le depart pour contenir l'overfit
    model = keras.Sequential([
        keras.Input(shape=(30,)),
        layers.Dense(64, activation='relu',
                     kernel_regularizer=regularizers.l2(0.01)),
        layers.Dense(32, activation='relu',
                     kernel_regularizer=regularizers.l2(0.01)),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=optimizer, loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model


# --- Run principal : Adam + L2 + EarlyStopping + TensorBoard ---
log_dir = "logs/custom/breast_adam_" + datetime.datetime.now().strftime("%H%M%S")
tb_callback = keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=15, restore_best_weights=True
)
model = build_model('adam')
history = model.fit(
    X_train_norm, y_train,
    epochs=300, validation_split=0.2, batch_size=32,
    callbacks=[early_stop, tb_callback], verbose=0
)
test_loss, test_acc = model.evaluate(X_test_norm, y_test, verbose=0)
print(f"\n[Adam] test accuracy : {test_acc:.4f} | "
      f"epochs reels : {len(history.history['val_loss'])} | "
      f"val_loss finale : {min(history.history['val_loss']):.4f}")

# --- Comparaison Adam vs SGD (memes hyperparametres) ---
tf.random.set_seed(42)
early_stop_sgd = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=15, restore_best_weights=True
)
model_sgd = build_model(keras.optimizers.SGD(learning_rate=0.001))
hist_sgd = model_sgd.fit(
    X_train_norm, y_train,
    epochs=300, validation_split=0.2, batch_size=32,
    callbacks=[early_stop_sgd], verbose=0
)
test_loss_sgd, test_acc_sgd = model_sgd.evaluate(X_test_norm, y_test, verbose=0)
print(f"[SGD ] test accuracy : {test_acc_sgd:.4f} | "
      f"epochs reels : {len(hist_sgd.history['val_loss'])} | "
      f"val_loss finale : {min(hist_sgd.history['val_loss']):.4f}")

# --- Impact de la normalisation : entrainement sur donnees brutes ---
tf.random.set_seed(42)
early_stop_raw = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=15, restore_best_weights=True
)
model_raw = build_model('adam')
hist_raw = model_raw.fit(
    X_train, y_train,
    epochs=300, validation_split=0.2, batch_size=32,
    callbacks=[early_stop_raw], verbose=0
)
test_loss_raw, test_acc_raw = model_raw.evaluate(X_test, y_test, verbose=0)
print(f"[RAW ] test accuracy : {test_acc_raw:.4f} | "
      f"epochs reels : {len(hist_raw.history['val_loss'])} "
      f"(sans StandardScaler : features de 0.05 a 4254 -> gradients "
      f"desequilibres, convergence degradee)")

# --- Adversarial : entree extreme hors distribution ---
X_extreme = np.array([[99999.0] * 30])
X_extreme_norm = scaler.transform(X_extreme)
pred = model.predict(X_extreme_norm, verbose=0)[0][0]
print(f"\nPrediction sur X_extreme : {pred:.4f} "
      f"(classe {'1/benin' if pred > 0.5 else '0/malin'}, "
      f"confiance {max(pred, 1 - pred) * 100:.1f}%)")
# Une prediction tres confiante sur des donnees absurdes (30 features a
# 99999) est un signal d'alarme : le modele ne sait pas dire "je ne sais
# pas". En production : validation d'entree + detection d'out-of-distribution.
