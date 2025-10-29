#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Versión completa con gráficos visibles.
Usa dataset_prediccion_lluvia.csv desde E:\ML y guarda resultados en E:\ML\ml_eval\resultados.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    RocCurveDisplay
)

# === Configuración automática ===
dataset_path = "E:\\ML\\dataset_prediccion_lluvia.csv"
outdir = "E:\\ML\\ml_eval\\resultados"
os.makedirs(outdir, exist_ok=True)

print(f"📘 Usando dataset: {dataset_path}")
print(f"📂 Guardando resultados en: {outdir}\n")

if not os.path.exists(dataset_path):
    print("❌ No se encontró el dataset.")
    exit(1)

# === Cargar datos ===
df = pd.read_csv(dataset_path)
X = df[['temperatura_c', 'humedad_pct', 'presion_hpa']].values
y = df['lluvia'].astype(int).values

# === Entrenamiento ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pipe_lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
pipe_rf = Pipeline([("clf", RandomForestClassifier(n_estimators=200, random_state=42))])

kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_lr = cross_val_score(pipe_lr, X_train, y_train, cv=kf, scoring="accuracy")
cv_rf = cross_val_score(pipe_rf, X_train, y_train, cv=kf, scoring="accuracy")

pipe_lr.fit(X_train, y_train)
pipe_rf.fit(X_train, y_train)

pred_lr = pipe_lr.predict(X_test)
pred_rf = pipe_rf.predict(X_test)
proba_lr = pipe_lr.predict_proba(X_test)[:, 1]
proba_rf = pipe_rf.predict_proba(X_test)[:, 1]

acc_lr = accuracy_score(y_test, pred_lr)
acc_rf = accuracy_score(y_test, pred_rf)
auc_lr = roc_auc_score(y_test, proba_lr)
auc_rf = roc_auc_score(y_test, proba_rf)
cm_lr = confusion_matrix(y_test, pred_lr)
cm_rf = confusion_matrix(y_test, pred_rf)

# === Guardar métricas ===
with open(os.path.join(outdir, "metricas.txt"), "w", encoding="utf-8") as f:
    f.write(f"LR CV acc: {cv_lr.mean():.3f} ± {cv_lr.std():.3f}\n")
    f.write(f"RF CV acc: {cv_rf.mean():.3f} ± {cv_rf.std():.3f}\n")
    f.write(f"Test acc LR: {acc_lr:.3f}  AUC: {auc_lr:.3f}\n")
    f.write(f"Test acc RF: {acc_rf:.3f}  AUC: {auc_rf:.3f}\n")
    f.write("\nClassification Report LR:\n")
    f.write(classification_report(y_test, pred_lr))
    f.write("\nClassification Report RF:\n")
    f.write(classification_report(y_test, pred_rf))

# === Gráfico ROC - Regresión Logística ===
fig, ax = plt.subplots()
RocCurveDisplay.from_predictions(y_test, proba_lr, name="Regresión Logística", ax=ax)
plt.title("Curva ROC - Regresión Logística")
plt.grid(True)
plt.savefig(os.path.join(outdir, "roc_lr.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# === Gráfico ROC - Random Forest ===
fig, ax = plt.subplots()
RocCurveDisplay.from_predictions(y_test, proba_rf, name="Random Forest", ax=ax)
plt.title("Curva ROC - Random Forest")
plt.grid(True)
plt.savefig(os.path.join(outdir, "roc_rf.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# === Matriz de confusión LR ===
fig, ax = plt.subplots()
im = ax.imshow(cm_lr, cmap="Blues")
plt.title("Matriz de Confusión - Regresión Logística")
plt.colorbar(im)
for i in range(len(cm_lr)):
    for j in range(len(cm_lr[0])):
        ax.text(j, i, cm_lr[i, j], ha="center", va="center", color="black")
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.savefig(os.path.join(outdir, "cm_lr.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# === Matriz de confusión RF ===
fig, ax = plt.subplots()
im = ax.imshow(cm_rf, cmap="Greens")
plt.title("Matriz de Confusión - Random Forest")
plt.colorbar(im)
for i in range(len(cm_rf)):
    for j in range(len(cm_rf[0])):
        ax.text(j, i, cm_rf[i, j], ha="center", va="center", color="black")
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.savefig(os.path.join(outdir, "cm_rf.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

print("\n✅ Entrenamiento completado correctamente.")
print("📊 Gráficos y métricas generados en:", outdir)
