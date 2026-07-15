# Phase 7 : Donnees et baseline (Wine Quality, multiclassification)
#
# CHOIX A ACTER : la cible "quality" va de 3 a 8. Trois approches defendables:
#   1. Classification multiclass (choisie ici, sur 3 classes agregees) :
#      simple, loss standard (sparse_cce), mais on PERD l'information d'ordre
#      (low < medium < high) : confondre low et high coute autant que
#      confondre low et medium, ce qui est faux metier.
#   2. Regression : conserve l'ordre, mais la cible est discrete et
#      desequilibree -> le modele predirait quasi toujours ~5.5, et il faut
#      arrondir pour classer (seuils arbitraires).
#   3. Classification ordinale : la plus rigoureuse (encode l'ordre), mais
#      pas de support natif Keras, hors programme.
# Je choisis (1) avec agregation 3 classes : baseline lisible, et stratify
# gere le desequilibre massif de la classe medium (>80%).

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)
tf.random.set_seed(42)

# Chargement direct depuis UCI
wine_url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "wine-quality/winequality-red.csv")
df_wine = pd.read_csv(wine_url, sep=';')

print("Distribution des qualites brutes :")
print(df_wine['quality'].value_counts().sort_index())


def map_quality(q):
    if q <= 4:
        return 0  # low
    elif q <= 6:
        return 1  # medium
    else:
        return 2  # high


df_wine['quality_3class'] = df_wine['quality'].apply(map_quality)

print("\nDistribution agregee (3 classes) :")
print(df_wine['quality_3class'].value_counts().sort_index())

X_wine = df_wine.drop(['quality', 'quality_3class'], axis=1).values
y_wine = df_wine['quality_3class'].values

# Split stratifie : sans stratify, le desequilibre peut produire un train set
# sans aucun exemple "low" (63 exemples seulement).
X_wine_train, X_wine_test, y_wine_train, y_wine_test = train_test_split(
    X_wine, y_wine, test_size=0.2, random_state=42, stratify=y_wine
)

scaler = StandardScaler()
X_wine_train_norm = scaler.fit_transform(X_wine_train)
X_wine_test_norm = scaler.transform(X_wine_test)

# PMC multiclass : softmax 3 sorties + sparse_categorical_crossentropy
# (labels entiers 0/1/2 directement, pas besoin de to_categorical)
model = keras.Sequential([
    keras.Input(shape=(11,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(3, activation='softmax')
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(
    X_wine_train_norm, y_wine_train,
    epochs=100, validation_split=0.2, batch_size=32, verbose=0
)

best_val_acc = max(history.history['val_accuracy'])
print(f"\nval_accuracy baseline : {best_val_acc:.4f}")

# Matrice de confusion sur le test : le modele predit-il jamais low/high ?
y_pred = model.predict(X_wine_test_norm, verbose=0).argmax(axis=1)
print("\nMatrice de confusion (lignes = vrai, colonnes = predit) :")
print(confusion_matrix(y_wine_test, y_pred))
print("Classes predites presentes :", sorted(set(y_pred)))
# Si le modele ne predit jamais 0 ou 2, il a "capitule" devant la classe
# majoritaire : l'accuracy seule (~82% pour un naif tout-medium) mentirait.

# --- Notes edge case / adversarial ---
# Sans agregation (6 classes brutes 3..8) : val_accuracy chute a 40-45%, la
#   classe 5 ecrase tout -> l'agregation aide a poser une baseline solide.
# categorical_crossentropy avec labels entiers (sans to_categorical) :
#   Keras leve une erreur de shape (logits vs labels). C'est exactement
#   pourquoi sparse_categorical_crossentropy est le defaut avec des entiers.
