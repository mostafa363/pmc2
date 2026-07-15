# Phase 8 : Tuning et regularisation sur Wine + Batch Normalization
#
# ORDRE A JUSTIFIER : j'adopte Dense (lineaire) -> BatchNormalization -> ReLU.
# Argument : c'est l'ordre du papier original (Ioffe & Szegedy 2015) ; BN
# normalise la pre-activation complete (distribution symetrique autour de 0),
# alors que BN APRES ReLU normalise une distribution deja ecretee (que des
# valeurs >= 0), ce qui est sous-optimal. La config 'bn_apres_activation'
# est quand meme testee ci-dessous pour valider empiriquement.

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import datetime
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers, regularizers

np.random.seed(42)
tf.random.set_seed(42)

# --- Preprocessing identique a la Phase 7 ---
wine_url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "wine-quality/winequality-red.csv")
df_wine = pd.read_csv(wine_url, sep=';')
df_wine['quality_3class'] = df_wine['quality'].apply(
    lambda q: 0 if q <= 4 else (1 if q <= 6 else 2)
)
X_wine = df_wine.drop(['quality', 'quality_3class'], axis=1).values
y_wine = df_wine['quality_3class'].values
X_wine_train, X_wine_test, y_wine_train, y_wine_test = train_test_split(
    X_wine, y_wine, test_size=0.2, random_state=42, stratify=y_wine
)
scaler = StandardScaler()
X_wine_train_norm = scaler.fit_transform(X_wine_train)
X_wine_test_norm = scaler.transform(X_wine_test)


def build_wine_model(use_batchnorm=False, bn_before_activation=True,
                     extra_layer=False):
    """
    PMC multiclass Wine Quality.
    bn_before_activation=True : Dense lineaire -> BN -> ReLU (Ioffe&Szegedy).
    bn_before_activation=False : Dense+ReLU -> BN (teste pour comparer).
    extra_layer : ajoute une 3e couche cachee (16 units) pour tester la
    profondeur.
    """
    model = keras.Sequential()
    model.add(keras.Input(shape=(11,)))
    if use_batchnorm and bn_before_activation:
        model.add(layers.Dense(64))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation('relu'))
    else:
        model.add(layers.Dense(64, activation='relu'))
        if use_batchnorm:
            model.add(layers.BatchNormalization())
    model.add(layers.Dense(32, activation='relu',
                           kernel_regularizer=regularizers.l2(0.01)))
    if extra_layer:
        model.add(layers.Dense(16, activation='relu'))
    model.add(layers.Dense(3, activation='softmax'))
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


# Les 4 configurations a comparer : chaque valeur est une factory (lambda)
# qui construit un modele FRAIS a chaque appel (pas de reutilisation
# accidentelle d'un modele deja entraine).
configs = {
    'sans_bn':              lambda: build_wine_model(use_batchnorm=False),
    'bn_avant_activation':  lambda: build_wine_model(use_batchnorm=True,
                                                     bn_before_activation=True),
    'bn_apres_activation':  lambda: build_wine_model(use_batchnorm=True,
                                                     bn_before_activation=False),
    'bn_extra_couche':      lambda: build_wine_model(use_batchnorm=True,
                                                     bn_before_activation=True,
                                                     extra_layer=True),
}

results = {}
for name, build_fn in configs.items():
    log_dir = f"logs/wine/{name}_{datetime.datetime.now().strftime('%H%M%S')}"
    tb_callback = keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
    # Callback frais par run : EarlyStopping garde un etat interne (wait, best)
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=15, restore_best_weights=True
    )
    tf.random.set_seed(42)
    model = build_fn()
    history = model.fit(
        X_wine_train_norm, y_wine_train,
        epochs=200, validation_split=0.2,
        callbacks=[early_stop, tb_callback], verbose=0
    )
    val_acc = max(history.history['val_accuracy'])
    val_loss = min(history.history['val_loss'])
    epochs_run = len(history.history['val_loss'])
    results[name] = {'val_accuracy': val_acc, 'val_loss': val_loss,
                     'epochs': epochs_run}
    print(f"{name}: val_accuracy={val_acc:.4f}, val_loss={val_loss:.4f}, "
          f"stopped at epoch {epochs_run}")

# Dans TensorBoard (tensorboard --logdir=logs/wine), onglet Scalars :
# 4 courbes val_loss superposees -> reperer a quelle epoch chaque config
# commence a plafonner (info que le tableau seul ne donne pas).

# --- Notes edge case / adversarial ---
# batch_size=1 avec BN : la variance d'un batch d'un seul exemple est nulle,
#   estimation instable, warnings/val_loss qui diverge. BN demande
#   batch_size >= 8-16 pour etre stable.
# Comparaison bn_avant vs bn_apres sur 5 seeds : la config "gagnante" change
#   selon la seed -> une comparaison a seed unique n'est pas fiable sur un
#   dataset de cette taille ; il faut moyenner sur plusieurs seeds.
