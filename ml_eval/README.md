# Evaluación II – Machine Learning
### Predicción de Lluvia

**Autor:** Carlos Salfate, simon bravo, milton fernandez  
**Carrera:** Ingeniería en Informática – INACAP  
**Sección:** TIEL26-101-8V-A  
**Docente:** Felipe Oyarzún  
**Fecha:** 03/11/2025

---

## Descripción
Proyecto de predicción de lluvia utilizando técnicas de Machine Learning.  
Incluye generación y etiquetado de dataset sintético, entrenamiento de modelos, validación cruzada y generación de métricas y gráficos.

---

## Estructura del proyecto
- `dataset_prediccion_lluvia.csv`: Datos base.  
- `ml_eval/etiquetador.py`: Etiquetado automático.  
- `ml_eval/ml_entrenamiento.py`: Entrenamiento y generación de resultados.  
- `ml_eval/resultados/`: Gráficos ROC, matrices de confusión y métricas. 
---

## Flujo de trabajo
1. El archivo `dataset_prediccion_lluvia.csv` contiene los datos base (temperatura, humedad y presión).
2. Al ejecutar `ml_eval\etiquetador.py`, se genera automáticamente `etiquetado.csv`, que incluye la nueva columna `lluvia`.
3. Luego, `ml_eval\ml_entrenamiento.py` utiliza ese archivo etiquetado para entrenar y evaluar los modelos.
---

## Ejecución
Desde PowerShell o terminal:
```bash
python ml_eval\etiquetador.py
python ml_eval\ml_entrenamiento.py


