import os
os.environ["KERAS_BACKEND"] = "jax" # Tem que ser ANTES de importar keras

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.feature_selection import mutual_info_classif
import keras # Agora importa direto o keras

# Carregar dados
df = pd.read_csv('dados_saude_pataxo.csv')

# --- ANÁLISE EXPLORATÓRIA ---
print("=== ESTATÍSTICAS DESCRITIVAS ===")
print(df.describe())

print("\n=== CORRELAÇÃO COM DIABETES ===")
correlacoes = df.corr()['tem_diabetes'].sort_values(ascending=False)
print(correlacoes)

# Info mútua: captura relações não-lineares
X = df.drop('tem_diabetes', axis=1)
y = df['tem_diabetes']
mi_scores = mutual_info_classif(X, y)
mi_df = pd.DataFrame({'feature': X.columns, 'MI_score': mi_scores}).sort_values('MI_score', ascending=False)
print("\n=== IMPORTÂNCIA POR INFO MÚTUA ===")
print(mi_df)

# --- PREPARAÇÃO PARA ML ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# --- MODELO 1: Scikit-learn RandomForest ---
rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
rf.fit(X_train_sc, y_train)
y_pred_rf = rf.predict(X_test_sc)

print("\n=== RANDOM FOREST ===")
print(classification_report(y_test, y_pred_rf))
print(f"AUC-ROC: {roc_auc_score(y_test, rf.predict_proba(X_test_sc)[:,1]):.3f}")

# --- MODELO 2: Keras com JAX backend ---
model = keras.Sequential([
    keras.layers.Input(shape=[X_train_sc.shape[1]]), # Keras 3 prefere Input explícito
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer=keras.optimizers.Adam(0.001),
              loss='binary_crossentropy',
              metrics=[keras.metrics.AUC(name='auc'),
                       keras.metrics.Precision(name='precision'),
                       keras.metrics.Recall(name='recall')])

early_stop = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
history = model.fit(X_train_sc, y_train,
                    validation_split=0.2,
                    epochs=100,
                    batch_size=32,
                    callbacks=[early_stop],
                    verbose=0)

result = model.evaluate(X_test_sc, y_test, verbose=0)
print("\n=== REDE NEURAL KERAS + JAX ===")
print(f"Loss: {result[0]:.3f} | AUC: {result[1]:.3f} | Precision: {result[2]:.3f} | Recall: {result[3]:.3f}")

# --- VALIDAÇÃO CRUZADA PRA TESTAR ROBUSTEZ ---
scores = cross_val_score(rf, scaler.transform(X), y, cv=5, scoring='roc_auc')
print(f"\n=== VALIDAÇÃO CRUZADA RF ===")
print(f"AUC médio: {scores.mean():.3f} ± {scores.std():.3f}")

# Feature importance do RF
feat_imp = pd.DataFrame({'feature': X.columns, 'importance': rf.feature_importances_})
print("\n=== FEATURE IMPORTANCE RF ===")
print(feat_imp.sort_values('importance', ascending=False))

# Verifica qual backend tá usando
print(f"\nBackend ativo: {keras.backend.backend()}")