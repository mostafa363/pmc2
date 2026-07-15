# Phase 5 : Regularisation et tuning sur Pima
#
# CIBLE DECLAREE : val_accuracy >= baseline + 2 points (baseline Phase 4
# ~0.75), sans degrader la detection de la classe 1 (recall classe 1 au
# moins egal au baseline).
# LEVIERS, dans l'ordre prevu :
#   1. L2 (une ligne, attaque directement l'ecart train/val observe en Ph.4)
#   2. Early Stopping (gratuit, evite le sur-entrainement silencieux)
#   3. Dropout (seulement si l'overfitting resiste a L2 : dataset petit,
#      Dropout peut sous-utiliser les 768 exemples)
#   4. class_weight / seuil de decision (si le recall classe 1 reste faible)
# Pourquoi cet ordre : cout d'implementation croissant, et L2+ES est le duo
# de base qui suffit dans 80% des cas d'apres le cours.

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
tf.random.set_seed(42)

# --- Preprocessing identique a la Phase 4 ---
pima_url = ("https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
            "pima-indians-diabetes.data.csv")
cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(pima_url, names=cols)
X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)


def build_pima_regularized(l2_lambda=0.01, use_dropout=False):
    """
    Modele Pima avec regularisation L2 optionnelle et Dropout optionnel.
    Si use_dropout=True, insere un Dropout(0.3) apres chaque couche cachee.
    """
    model = keras.Sequential()
    model.add(keras.Input(shape=(8,)))
    reg = regularizers.l2(l2_lambda) if l2_lambda > 0 else None
    model.add(layers.Dense(64, activation='relu', kernel_regularizer=reg))
    if use_dropout:
        model.add(layers.Dropout(0.3))
    model.add(layers.Dense(32, activation='relu', kernel_regularizer=reg))
    if use_dropout:
        model.add(layers.Dropout(0.3))
    model.add(layers.Dense(1, activation='sigmoid'))  # pas de regularisation ici
    model.compile(optimizer='adam', loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model


def make_early_stopping():
    # restore_best_weights=True : recupere les poids du MEILLEUR epoch,
    # pas du dernier (ceux d'apres la remontee de val_loss).
    return keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=15, restore_best_weights=True
    )


results = {}
histories = {}
configs = {
    'Baseline':     dict(l2_lambda=0.0, use_dropout=False),
    'L2 seul':      dict(l2_lambda=0.01, use_dropout=False),
    'L2 + Dropout': dict(l2_lambda=0.01, use_dropout=True),
}

for name, kwargs in configs.items():
    tf.random.set_seed(42)
    model = build_pima_regularized(**kwargs)
    history = model.fit(
        X_train_norm, y_train,
        epochs=300, validation_split=0.2,
        callbacks=[make_early_stopping()], verbose=0
    )
    epochs_run = len(history.history['val_loss'])
    best_acc = max(history.history['val_accuracy'])
    results[name] = (epochs_run, best_acc)
    histories[name] = history
    print(f"{name:12s} : arret epoch {epochs_run:3d} | max val_accuracy = {best_acc:.4f}")

# --- Courbes val_loss cote a cote ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, (name, history) in zip(axes, histories.items()):
    ax.plot(history.history['loss'], label='train_loss')
    ax.plot(history.history['val_loss'], label='val_loss')
    stop_epoch = len(history.history['val_loss'])
    ax.axvline(stop_epoch - 1, color='red', linestyle='--', alpha=0.6,
               label=f'arret (epoch {stop_epoch})')
    ax.set_title(name)
    ax.set_xlabel('epoch')
    ax.legend()
axes[0].set_ylabel('loss')
plt.tight_layout()
plt.savefig('phase5_pima_3configs.png', dpi=120)
print("\nFigure sauvegardee : phase5_pima_3configs.png")

# --- Notes edge case / adversarial ---
# patience=1 : arret au premier plateau (5-10 epochs), val_accuracy plonge
#   -> underfitting par arret premature. L'ecart avec patience=15 montre que
#   le reglage de patience n'est pas anodin.
# l2_lambda=10.0 : la penalite ecrase la loss tache, les poids moyens de la
#   couche 1 tombent quasi a zero (model.layers[0].get_weights()[0].mean()
#   ~1e-3), val_accuracy ~65% = prediction de la classe majoritaire
#   -> underfitting par exces de regularisation.
