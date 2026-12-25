# ACA 1 – Bank Marketing (TensorFlow + FastAPI / Uvicorn)

**Autor:** Jose Daniel Toquica Agudelo

Solución modular para la actividad **ACA 1 – Introducción y aprendizaje supervisado** utilizando el dataset *Bank Marketing* (`dataset/bank-additional/bank-additional/bank-additional-full.csv`), preprocesamiento con **Scikit-Learn**, modelado supervisado en **TensorFlow/Keras** y servicio REST con **FastAPI + Uvicorn**.

## Estructura del proyecto

- `src/config.py`: rutas, semilla aleatoria y definición de columnas.
- `src/ml/preprocessing.py`: limpieza de duplicados, manejo de `pdays = 999`, exclusión de `duration` (*target leakage*) y `ColumnTransformer`.
- `src/ml/models.py`: Regresión Logística y MLP en `tf.keras`.
- `src/ml/evaluate.py`: calibración de umbral en validación y métricas (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `PR-AUC`, `MAE`, `RMSE`).
- `src/ml/train.py`: entrenamiento reproducible y persistencia de artefactos en `artifacts/`.
- `src/api/app.py` y `src/api/schemas.py`: API REST con validación Pydantic v2 y endpoints `/health`, `/predict` y `/predict/batch`.
- `notebooks/aca1_bank_marketing.ipynb`: análisis exploratorio, visualizaciones, comparativa con `duration` e interpretabilidad.
- `docs/informe_tecnico_aca1.md`: informe técnico completo bajo estructura APA 7.ª edición.
- `frontend/`: interfaz web interactiva (React + Vite + Tailwind CSS v4 + Recharts) con modo dual (Uvicorn en vivo o motor TensorFlow exportado).
- `amplify.yml`: configuración de despliegue en **AWS Amplify Hosting**.
- `tests/`: pruebas unitarias y de integración.

## Comandos principales

```bash
# 1. Instalar dependencias Python
uv sync

# 2. Entrenar modelos y generar artefactos en artifacts/
uv run python -m src.ml.train

# 3. Exportar datos reales y pesos de TensorFlow hacia el frontend
uv run python -m src.ml.export_web

# 4. Ejecutar pruebas Python y frontend
uv run pytest -v
cd frontend && npm install && npm run test && npm run build

# 5. Levantar API de inferencia con Uvicorn (con CORS para desarrollo o Amplify)
uv run uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
```

Con Uvicorn activo, la documentación interactiva Swagger queda disponible en `http://127.0.0.1:8000/docs`.
