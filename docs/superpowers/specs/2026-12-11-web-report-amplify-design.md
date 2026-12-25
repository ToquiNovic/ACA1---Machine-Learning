# Especificación de Diseño — Vista Web Dinámica ACA 1 (AWS Amplify + API Uvicorn)

**Fecha:** 2026-12-11  
**Estado:** Pendiente de revisión del usuario  
**Alcance:** Subsistema frontend en `frontend/`, exportador `src/ml/export_web.py`, soporte CORS en `src/api/app.py` y configuración `amplify.yml` para despliegue en AWS Amplify Hosting.

---

## 1. Propósito y Criterios de Éxito

Construir una aplicación web interactiva, dinámica y didáctica que transforme los resultados del proyecto **ACA 1 – Bank Marketing** en un informe vivo desplegable gratuitamente en **AWS Amplify Hosting**, operando bajo una arquitectura híbrida de **modo dual**:

1. **Despliegue 100% autónomo en AWS Amplify:** El sitio funciona completamente con datos reales precalculados y un motor de inferencia local en TypeScript que replica exactamente la matemática del preprocesador (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) y de los modelos entrenados en TensorFlow (`logistic_tf_balanced` y `mlp_tf_balanced`).
2. **Conexión en vivo opcional a FastAPI/Uvicorn (VPS):** Si se define `VITE_API_URL` apuntando al servicio Uvicorn sobre HTTPS en el VPS y `/health` responde dentro de un tiempo acotado (`3,000 ms`), el simulador consume directamente `POST /predict`; ante fallo o ausencia de URL, conmuta automáticamente al motor local sin interrumpir la experiencia.
3. **Valor académico y claridad visual:** Cada sección refleja fielmente las métricas reales del repositorio y cubre los criterios de la rúbrica ACA 1 (comprensión de datos, prevención de fuga en `duration`, modelos supervisados, evaluación multi-métrica y análisis crítico).

---

## 2. Arquitectura del Sistema

```mermaid
flowchart LR
    ARTIFACTS["artifacts/ (metrics.json, preprocessor.joblib, *.keras)"] --> EXPORT["src/ml/export_web.py"]
    EXPORT --> DATA["frontend/src/data/reportData.json"]
    DATA --> SPA["frontend/ (React + Vite + Tailwind v4 + Recharts)"]
    SPA -->|Amplify CI/CD| AMPLIFY["AWS Amplify Hosting (HTTPS CDN)"]
    SPA -->|Opcional si VITE_API_URL activa| VPS["VPS: FastAPI + Uvicorn (HTTPS + CORS)"]
    SPA -->|Fallback automatico o standalone| LOCAL["Motor TF exportado en TypeScript"]
```

### Decisiones de Diseño Clave

- **Por qué inferencia exportada en TypeScript puro frente a cargar TensorFlow.js completo:** Los modelos entrenados tienen entrada de 63 dimensiones y capas densas compactas (`63 -> 1` para Regresión Logística y `63 -> 32 -> 16 -> 1` para MLP). Exportar las matrices de pesos y sesgos de Keras junto con las medias/desviaciones del `StandardScaler`, medianas de imputación y categorías del `OneHotEncoder` permite reproducir exactamente la salida sigmoidea con `< 60 KB` de datos estáticos y cero sobrecarga de carga inicial en Amplify.
- **Compatibilidad HTTPS (*Mixed Content*):** Como AWS Amplify sirve bajo HTTPS, el navegador rechaza llamadas a URLs `http://` externas. El frontend validará la URL configurada, mostrará claramente el modo activo (`Uvicorn en vivo` o `Motor TensorFlow exportado`) y guiará al usuario sobre el requisito de TLS en el VPS.

---

## 3. Cambios en Backend y Pipeline Python

### 3.1 Soporte CORS en `src/api/app.py` y `src/config.py`

- Se añade la lectura de `CORS_ORIGINS` desde variable de entorno en `src/config.py` (valor por defecto: `http://localhost:5173,http://127.0.0.1:5173`, aceptando orígenes separados por coma como `https://main.<app-id>.amplifyapp.com` o `*`).
- Se registra `fastapi.middleware.cors.CORSMiddleware` en `create_app()` permitiendo `GET`, `POST`, `OPTIONS` y cabeceras `Content-Type`.
- Los contratos existentes de `/health`, `/predict` y `/predict/batch` permanecen intactos.

### 3.2 Exportador `src/ml/export_web.py`

Script reproducible (`uv run python -m src.ml.export_web`) que lee el dataset y los artefactos generados en `artifacts/` para producir `frontend/src/data/reportData.json` con:

1. **`datasetSummary`:** conteo original (`41,188`), duplicados eliminados (`12`), registros limpios (`41,176`), distribución de clases (`no`: 36,548 / 88.73%; `yes`: 4,640 / 11.27%), porcentaje `pdays == 999` (`96.32%`), conteos de `"unknown"` por columna, y distribución comparativa de `duration` por clase (cuantiles/histograma resumido) y tasa de conversión por mes y por rango de `euribor3m`.
2. **`models` y `histories`:** métricas completas de `artifacts/metrics.json` (`logistic_tf_unweighted`, `logistic_tf_balanced`, `mlp_tf_balanced`, `logistic_sklearn_balanced`), curvas de entrenamiento por época (`val_loss`, `val_roc_auc`) y el benchmark controlado con `duration` (calculado de forma determinista y guardado junto al reporte).
3. **`topCoefficients`:** los 10 pesos positivos y 10 negativos más influyentes de `bank_logistic_tf.keras` mapeados a sus nombres de variable (`feature_names_out`).
4. **`inferenceBundle`:**
   - Metadatos del `ColumnTransformer`: orden de columnas numéricas, medianas de imputación, medias (`mean_`) y escalas (`scale_`) de `StandardScaler`; orden de columnas categóricas, valores de imputación por moda y listas exactas de `categories_` de `OneHotEncoder`.
   - Pesos y sesgos de `bank_logistic_tf.keras` (`Dense(1)`) y `bank_mlp_tf.keras` (`Dense(32, relu)` -> `Dense(16, relu)` -> `Dense(1, sigmoid)`), más sus respectivos umbrales calibrados (`0.66` y `0.72`) para poder incluso alternar modelo dentro del simulador web.

---

## 4. Diseño del Frontend (`frontend/`)

### 4.1 Stack Tecnológico

- **Build & UI:** React 19 + TypeScript + Vite 6 + Tailwind CSS v4.
- **Visualización e Iconografía:** `recharts` para gráficos interactivos responsivos y `lucide-react` para iconografía técnica limpia.
- **Pruebas:** `vitest` para validar la equivalencia numérica entre el motor de inferencia local en TypeScript y las predicciones del modelo en Python/TensorFlow.

### 4.2 Estructura de Módulos

```text
frontend/
├── package.json
├── tsconfig.json
├── vite.config.ts
├── index.html
└── src/
    ├── main.tsx
    ├── index.css                     # Tema visual Tailwind v4 y estilos globales
    ├── types/
    │   └── report.ts                 # Tipos estrictos de reportData.json y API
    ├── data/
    │   └── reportData.json           # Datos reales + pesos exportados desde Python
    ├── lib/
    │   ├── localInference.ts         # Preprocesamiento + forward pass exacto (Logistic y MLP)
    │   └── apiClient.ts              # Cliente dual (Uvicorn live con timeout 3s + fallback local)
    ├── components/
    │   ├── HeroHeader.tsx            # Banner principal, KPIs animados y pill de estado API
    │   ├── DataXRaySection.tsx       # EDA interactivo, unknown, pdays=999 y switch de duration leakage
    │   ├── ModelArenaSection.tsx     # Comparativa de modelos, curvas por epoca y matriz de confusion
    │   ├── PredictorSimulator.tsx    # Perfiles rapidos, formulario interactivo y gauge animado
    │   └── AmplifyGuideSection.tsx   # Guia practica de despliegue en Amplify + conexion CORS/HTTPS a VPS
    ├── tests/
    │   └── localInference.test.ts    # Pruebas de equivalencia numerica y reglas de transformacion
    └── App.tsx                       # Navegacion por secciones/tabs y estado global de conexion
```

### 4.3 Experiencia de Usuario y Módulos del Informe Dinámico

- **Estética y tono:** Tema oscuro elegante tipo *mission control* analítico con acentos vibrantes (esmeralda/cian/ámbar) que resaltan el contraste entre el modelo sesgado y el balanceado, animaciones sutiles de transición, y lenguaje claro y ameno sin perder precisión técnica.
- **Navegación fluida:** Barra superior fija con acceso rápido a los 4 módulos + resumen de estado de conexión (`Uvicorn en vivo` vs `Amplify autónomo`).
- **Interacciones clave:**
  1. **Detector de Fuga (`DataXRaySection`):** Toggle interactivo *"Incluir `duration` (Trampa de Leakage)"* que muestra visualmente el salto artificial de `ROC-AUC` (`0.7965` → `0.9341`) y explica por qué se excluye antes de la llamada.
  2. **Arena de Modelos (`ModelArenaSection`):** Selector de modelo para inspeccionar su matriz de confusión (`TN`, `FP`, `FN`, `TP`), gráfica comparativa de `Accuracy` vs `Recall` vs `F1-Score` vs `PR-AUC`, curvas de entrenamiento y gráfico de barras de coeficientes más influyentes de la Regresión Logística.
  3. **Simulador Interactivo (`PredictorSimulator`):**
     - Tres perfiles de un clic: *"Perfil Conservador (Euribor Alto)"*, *"Oportunidad Digital (Euribor Bajo)"* y *"Cliente Fidelizado (Éxito Previo)"*.
     - Selector de motor cuando corre en modo autónomo (`MLP TensorFlow` o `Regresión Logística TensorFlow`) y medidor semicircular animado (`0%–100%`) con segmento de propensión (`Baja` / `Media` / `Alta`) y detalle de qué motor generó el cálculo.
  4. **Guía Amplify + VPS (`AmplifyGuideSection`):** Instrucciones paso a paso para conectar el repositorio en la consola de AWS Amplify, configurar `VITE_API_URL` y habilitar HTTPS + `CORS_ORIGINS` en el VPS.

---

## 5. Despliegue en AWS Amplify (`amplify.yml`)

Se creará `amplify.yml` en la raíz del proyecto apuntando a `appRoot: frontend`:

```yaml
version: 1
applications:
  - appRoot: frontend
    frontend:
      phases:
        preBuild:
          commands:
            - npm ci
        build:
          commands:
            - npm run build
      artifacts:
        baseDirectory: dist
        files:
          - '**/*'
      cache:
        paths:
          - node_modules/**/*
```

---

## 6. Estrategia de Verificación

1. **Backend y exportador (`uv`):**
   - Ejecutar `uv run python -m src.ml.export_web` y validar que `reportData.json` contenga todas las claves esperadas.
   - Ejecutar `uv run pytest -v` incluyendo nuevas pruebas de cabeceras CORS y validación de consistencia entre el predictor en Python y los pesos exportados.
2. **Frontend (`frontend/`):**
   - `npm run test` (`vitest`): verificar que el forward pass de `localInference.ts` coincida con tolerancia `< 1e-4` frente a las predicciones de referencia exportadas desde TensorFlow para casos de prueba reales.
   - `npx tsc --noEmit` y `npm run build`: validar compilación limpia lista para AWS Amplify.
3. **Prueba integrada en navegador / local:**
   - Levantar Uvicorn con CORS habilitado y `vite preview` / `vite dev`, comprobando conexión en vivo (`Uvicorn en vivo`) y desconexión controlada (`Motor TensorFlow exportado`).
