#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Herramienta básica de etiquetado automática.
Genera un nuevo archivo etiquetado.csv a partir de dataset_prediccion_lluvia.csv
Si no existe, puedes cambiar el nombre del archivo de entrada.
"""

import pandas as pd
import os

# Archivos por defecto
input_file = "dataset_prediccion_lluvia.csv"
output_file = "etiquetado.csv"

# Verifica que el archivo exista
if not os.path.exists(input_file):
    print(f"⚠️ No se encontró {input_file}. Coloca el CSV en esta carpeta.")
    exit(1)

# Cargar datos
df = pd.read_csv(input_file)

# Verifica columnas necesarias
requeridas = {"temperatura_c", "humedad_pct", "presion_hpa"}
if not requeridas.issubset(df.columns):
    print(f"❌ Faltan columnas requeridas: {sorted(requeridas)}")
    exit(1)

# Regla simple de etiquetado
def regla_lluvia(row):
    h = row['humedad_pct']
    p = row['presion_hpa']
    t = row['temperatura_c']
    score = 0
    if h >= 75: score += 1
    if p <= 1012: score += 1
    if t <= 22: score += 0.5
    return int(score >= 1.5)

# Generar etiquetas
df['lluvia'] = df.apply(regla_lluvia, axis=1)
df.to_csv(output_file, index=False)

print(f"✅ Archivo generado correctamente: {output_file}")
print(df.head())

