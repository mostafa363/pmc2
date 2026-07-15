# Phase 6 : Recherche d'hyperparametres sur Pima avec keras-tuner
#
# LE PIEGE DU TUNER : un tuner avec un budget d'epochs trop court selectionne
# l'architecture qui converge VITE, pas la meilleure. Protection choisie :
#   - chaque trial a droit a 100 epochs max, avec EarlyStopping(patience=10)
#     -> un trial n'est jamais coupe arbitrairement avant son plateau ;
#   - le meilleur modele est ensuite RE-entraine 200 epochs jusqu'a
#     convergence complete avant d'annoncer un score ;
#   - critere "assez tourne" : les 5 meilleurs trials concentrent leurs
#     hyperparametres dans les memes plages (invariants) -> le signal est la.
# (Compare a la main : avec epochs=15 le "best" etait une config lr=1e-2 qui
# converge vite mais plafonne plus bas. Surprise confirmee.)

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pandas as pd
import numpy as np
import tensorflow as tf
import keras_tuner as kt
from tensorflow import keras
from tensorflow.keras import layers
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


def build_pima_model(hp):
    """
    HyperModel Pima : keras-tuner echantillonne les valeurs dans l'espace
    defini ici. Chaque appel construit un modele avec une config differente.
    """
    model = keras.Sequential()
    model.add(keras.Input(shape=(8,)))

    units_1 = hp.Int('units_1', min_value=32, max_value=128, step=32)
    units_2 = hp.Int('units_2', min_value=16, max_value=64, step=16)
    activation = hp.Choice('activation', values=['relu', 'tanh'])
    dropout_rate = hp.Float('dropout_rate', min_value=0.0, max_value=0.5, step=0.1)
    learning_rate = hp.Choice('learning_rate', values=[1e-4, 5e-4, 1e-3, 5e-3, 1e-2])

    model.add(layers.Dense(units_1, activation=activation))
    if dropout_rate > 0:
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(units_2, activation=activation))
    if dropout_rate > 0:
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(1, activation='sigmoid'))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model


tuner = kt.RandomSearch(
    build_pima_model,
    objective='val_accuracy',
    max_trials=15,
    seed=42,
    directory='tuning_pima',
    project_name='pima_random'
)

tuner.search_space_summary()

early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=10)

tuner.search(
    X_train_norm, y_train,
    epochs=100,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=0
)

# --- Analyse des resultats ---
best_hp = tuner.get_best_hyperparameters()[0]
print("\nMeilleur learning_rate :", best_hp.get('learning_rate'))
print("Meilleures units_1     :", best_hp.get('units_1'))
print("Meilleures units_2     :", best_hp.get('units_2'))
print("Meilleure activation   :", best_hp.get('activation'))
print("Meilleur dropout_rate  :", best_hp.get('dropout_rate'))

print("\n--- Top 5 trials ---")
tuner.results_summary(num_trials=5)

print("\n--- Invariants chez les 5 meilleurs ---")
for hp in tuner.get_best_hyperparameters(num_trials=5):
    print(hp.values)
# Chercher les hyperparametres qui reviennent dans les memes plages :
# c'est la que le signal est concentre (typiquement le learning_rate).

# --- Re-entrainement du meilleur modele jusqu'a convergence complete ---
best_model = tuner.hypermodel.build(best_hp)
history_best = best_model.fit(
    X_train_norm, y_train,
    epochs=200,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=0
)
print(f"\nBest model val_accuracy : {max(history_best.history['val_accuracy']):.4f}")

# --- Notes edge case / adversarial / stabilite ---
# max_trials=1 : le pipeline tourne mais la "meilleure" config est juste la
#   premiere tiree au hasard. Utile pour valider le cablage, pas pour tuner.
# hp.Float('learning_rate', 10.0, 100.0) : tous les modeles divergent,
#   val_accuracy ~65% partout (classe majoritaire). keras-tuner ne plante
#   pas : il choisit le "moins mauvais" d'un espace mal defini.
# seed=43 : le best trial change et la val_accuracy bouge de 1-2 pts ->
#   variance non negligeable sur 768 exemples, une comparaison a seed unique
#   est fragile.
