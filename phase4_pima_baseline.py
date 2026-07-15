# Phase 4 : Donnees et baseline (Pima Diabetes, classification binaire)
#
# AVANT DE CELEBRER L'ACCURACY : np.bincount(y) donne [500, 268], soit
# 65.1% de classe 0 (non-diabetique) et 34.9% de classe 1 (diabetique).
# Un modele qui predirait TOUJOURS la classe majoritaire afficherait donc
# ~65% d'accuracy sans rien apprendre. Toute val_accuracy <= 65% est un
# red flag : le baseline doit faire mieux que ca pour prouver qu'il apprend.

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
tf.random.set_seed(42)

# Chargement Pima (URL directe, pas de compte Kaggle requis)
pima_url = ("https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
            "pima-indians-diabetes.data.csv")
cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(pima_url, names=cols)

# Distribution des classes : a regarder AVANT d'entrainer quoi que ce soit
print("Distribution classes :")
counts = df['Outcome'].value_counts().sort_index()
for cls, n in counts.items():
    print(f"  {cls}    {n} ({n / len(df) * 100:.1f}%)")

# Zeros suspects : Glucose=0, BMI=0, Insulin=0, SkinThickness=0 sont
# physiologiquement impossibles -> des NaN deguises en zeros (encodage
# courant dans les vieux datasets medicaux). On les laisse pour l'instant,
# mais c'est un point de fragilite reel (cf. edge case en bas).
print("\nColonnes avec des zeros suspects :")
print((df == 0).sum())

X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values

# Split train/test 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaler fitte sur X_train UNIQUEMENT (fitter sur X_test = data leakage)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

# Modele binaire : Dense(64) -> Dense(32) -> Dense(1, sigmoid)
model = keras.Sequential([
    keras.Input(shape=(8,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(
    X_train_norm, y_train,
    epochs=100, validation_split=0.2, batch_size=32, verbose=0
)

best_val_acc = max(history.history['val_accuracy'])
print(f"\nBaseline val_accuracy : {best_val_acc:.4f}")

# Adversarial check : le modele predit-il vraiment des cas positifs ?
mean_pred = model.predict(X_test_norm, verbose=0).mean()
print(f"model.predict(X_test).mean() : {mean_pred:.3f} (attendu ~0.35, pas 0.05)")
assert best_val_acc > 0.70, "Le baseline devrait depasser 70% de val_accuracy"
print("Happy path OK : val_accuracy > 0.70, le modele apprend du signal reel.")

# --- Edge case : remplacer les zeros impossibles par la mediane ---
df_imp = df.copy()
for col in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']:
    median = df_imp[col][df_imp[col] != 0].median()
    df_imp[col] = df_imp[col].replace(0, median)
X_imp = df_imp.drop('Outcome', axis=1).values
Xi_train, Xi_test, yi_train, yi_test = train_test_split(
    X_imp, y, test_size=0.2, random_state=42
)
sc2 = StandardScaler()
Xi_train_norm = sc2.fit_transform(Xi_train)
tf.random.set_seed(42)
model_imp = keras.Sequential([
    keras.Input(shape=(8,)),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
model_imp.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
hist_imp = model_imp.fit(Xi_train_norm, yi_train, epochs=100,
                         validation_split=0.2, batch_size=32, verbose=0)
print(f"\nVal_accuracy avec imputation mediane : {max(hist_imp.history['val_accuracy']):.4f}"
      f" (vs {best_val_acc:.4f} sans imputation)")
# Trace de la reponse : l'imputation change la val_accuracy de quelques
# dixiemes de point (parfois +1-2 pts selon la seed). Les zeros de Insulin
# (374 !) et SkinThickness (227) sont trop nombreux pour etre anodins.
