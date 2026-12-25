# Informe Técnico — ACA 1: Introducción y Aprendizaje Supervisado

**Título:** Predicción de Suscripción a Depósitos Bancarios a Plazo mediante Modelos Supervisados en TensorFlow y Despliegue Web Interactivo  
**Autor:** Jose Daniel Toquica Agudelo  
**Institución:** Corporación Unificada Nacional de Educación Superior (CUN)  
**Programa:** Especialización — Machine Learning (Modalidad Virtual)  
**Docente:** Luis Fernando Jacobo Pérez  
**Actividad:** ACA 1 – Predicción de valores mediante modelos supervisados  
**Fecha:** Diciembre de 2026  

---

## Enlaces del Proyecto

- **Aplicación Web Interactiva (AWS Amplify):** https://aca1-machine-learning.amplify.app
- **Repositorio de Código (GitHub):** https://github.com/ToquiNovic/ACA1---Machine-Learning
- **Notebook Reproducible:** [notebooks/aca1_bank_marketing.ipynb](https://github.com/ToquiNovic/ACA1---Machine-Learning/blob/main/notebooks/aca1_bank_marketing.ipynb)
- **Servicio de Inferencia API (FastAPI + Uvicorn):** [src/api/app.py](https://github.com/ToquiNovic/ACA1---Machine-Learning/blob/main/src/api/app.py)

---

## Resumen

Las campañas de telemercadeo bancario presentan bajas tasas de conversión y elevados costos operativos por contacto fallido. El presente informe técnico documenta el diseño, la preparación de datos, la implementación de modelos de aprendizaje supervisado en **TensorFlow/Keras** y **Scikit-Learn**, el análisis crítico de métricas de desempeño y la operacionalización mediante **FastAPI + Uvicorn** junto con un reporte web interactivo desplegado en **AWS Amplify** (`https://aca1-machine-learning.amplify.app`).

El estudio emplea el conjunto de datos *Bank Marketing (with social/economic context)* del repositorio UCI (`bank-additional-full.csv`), compuesto por **41,188 registros** y **20 variables explicativas**. Tras eliminar **12 duplicados exactos** (`41,176` clientes únicos, **11.27%** de tasa positiva), se excluyó la variable `duration` para evitar fuga de información posterior a la llamada (*target leakage*), se transformó el valor centinela `pdays = 999` (96.32% de la muestra) mediante la bandera `was_previously_contacted` e imputación por mediana entrenada exclusivamente sobre el subconjunto de entrenamiento, y se aplicó particionado estratificado `70/15/15` (`63` características transformadas).

Los resultados en el conjunto independiente de prueba (`n = 6,177`; `696` positivos reales) demuestran que la **Regresión Logística en TensorFlow sin balanceo** cae en la paradoja de la exactitud (`Accuracy = 0.9008`, `Recall = 0.2112`, `F1-Score = 0.3241`). Al incorporar ponderación de clases (`class_weight="balanced"`) y calibración de umbral sobre validación, la **Regresión Logística en TensorFlow balanceada** eleva el `Recall` a **0.5474** (`F1-Score = 0.4971`, `ROC-AUC = 0.7992`), empatando con la referencia de Scikit-Learn (`F1-Score = 0.4997`). Finalmente, un **Perceptrón Multicapa (MLP) en TensorFlow** alcanza el mejor desempeño global con **`F1-Score = 0.5096`**, **`ROC-AUC = 0.8049`** y **`PR-AUC = 0.4718`**.

**Palabras clave:** aprendizaje supervisado, regresión logística, TensorFlow, desbalanceo de clases, fuga de datos, FastAPI, Uvicorn, AWS Amplify, Bank Marketing.

---

## 1. Introducción y Planteamiento del Problema

En la gestión comercial bancaria, las campañas de contacto telefónico para la colocación de depósitos a plazo fijo enfrentan una restricción económica directa: cada llamada implica tiempo de asesoría, costos de infraestructura y posible desgaste en la relación con el cliente si el producto no resulta pertinente. Cuando la tasa base de aceptación es cercana al 11%, marcar de manera aleatoria o masiva implica destinar casi nueve de cada diez esfuerzos a contactos sin retorno.

El problema se formula como una tarea de **clasificación binaria supervisada**: estimar la probabilidad $P(y = 1 \mid \mathbf{x})$ de que un cliente suscriba un depósito a plazo (`y = "yes"`) a partir de información sociodemográfica, historial de contactos y contexto macroeconómico conocida **antes de iniciar la llamada**.

Para resolverlo de forma integral y verificable, se seleccionó el dataset abierto *Bank Marketing* (`bank-additional-full.csv`, Moro et al., 2014) y se estructuró una solución reproducible compuesta por:
1. Un pipeline modular de preprocesamiento e ingeniería de características en `Python` + `Scikit-Learn` libre de fuga de datos.
2. Modelos supervisados en `TensorFlow/Keras` (Regresión Logística y MLP comparativo) contrastados frente a un modelo base en `Scikit-Learn`.
3. Un servicio REST de inferencia en tiempo real con `FastAPI` y `Uvicorn` (`src/api/app.py`).
4. Un cuaderno exploratorio ejecutable (`notebooks/aca1_bank_marketing.ipynb`) y una aplicación web interactiva desplegada en `AWS Amplify` que ejecuta inferencia matemática exacta exportada desde TensorFlow o conectada en vivo a Uvicorn.

---

## 2. Preparación y Comprensión de los Datos

### 2.1 Estructura Original y Desbalanceo de Clases

El archivo `dataset/bank-additional/bank-additional/bank-additional-full.csv` contiene **41,188 registros** y **21 columnas** separadas por punto y coma (`;`), abarcando campañas de una institución bancaria portuguesa entre mayo de 2008 y noviembre de 2010:

- **Atributos del cliente (7):** `age` (numérica), `job`, `marital`, `education`, `default`, `housing`, `loan` (categóricas).
- **Contacto de la campaña actual (5):** `contact`, `month`, `day_of_week` (categóricas), `duration`, `campaign` (numéricas).
- **Historial de campañas previas (3):** `pdays`, `previous` (numéricas), `poutcome` (categórica).
- **Indicadores macroeconómicos nacionales (5):** `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` (numéricas).
- **Variable objetivo (1):** `y` (`"yes"` = 1, `"no"` = 0).

En la base original existen **36,548** casos negativos (`88.73%`) y **4,640** casos positivos (`11.27%`). Tras remover **12 filas duplicadas exactas**, el conjunto limpio queda conformado por **41,176 observaciones únicas**: **36,537 (`no`, 88.73%)** y **4,639 (`yes`, 11.27%)**.

### 2.2 Limpieza, Imputación, Selección de Variables y Normalización

Cada transformación implementada en [src/ml/preprocessing.py](https://github.com/ToquiNovic/ACA1---Machine-Learning/blob/main/src/ml/preprocessing.py) responde a una justificación técnica explícita:

1. **Deduplicación previa al particionado:** Eliminar los 12 registros duplicados antes de dividir la muestra evita que una misma observación aparezca en entrenamiento y en evaluación, lo cual sesgaría las métricas de generalización.
2. **Exclusión de `duration` por fuga de información (*target leakage*):** El análisis exploratorio muestra que los clientes que **no** suscriben tienen una duración mediana de llamada de **164.0 s** (media **220.9 s**, percentil 75 de **279.0 s**), mientras que quienes **sí** suscriben presentan una mediana de **449.0 s** (media **553.3 s**, percentil 75 de **741.5 s**). Aunque esta señal parece atractiva, Moro et al. (2014) advierten que `duration` solo se conoce una vez finalizada la llamada, instante en el que `y` ya es conocido. Incluirla invalida el modelo para priorización previa al contacto; por ello, se excluyó del modelo productivo y de la API REST, manteniéndola únicamente en un experimento controlado de contraste.
3. **Tratamiento del valor centinela `pdays = 999`:** En el **96.32%** de las filas limpias, `pdays` toma el valor `999` para indicar que el cliente no fue contactado en una campaña anterior. Introducir `999` directamente en una ecuación lineal o red neuronal distorsiona el escalamiento (`StandardScaler`) al mezclar una condición categórica con días reales (entre 0 y 27). Para resolverlo sin pérdida de información, se derivó la variable binaria `was_previously_contacted` (`1` cuando `pdays != 999`, `0` en caso contrario) y se sustituyó `999` por `NaN`, imputándolo con la mediana de los clientes previamente contactados calculada **solo sobre entrenamiento**.
4. **Tratamiento de la etiqueta `"unknown"`:** El dataset codifica valores faltantes categóricos mediante la cadena literal `"unknown"` en seis columnas (Tabla 1). En lugar de eliminar miles de filas o imputar por moda —lo cual destruiría señal en el 20.88% de `default`—, se conservó `"unknown"` como categoría explícita. Los pesos aprendidos posteriormente confirmaron esta decisión: `default_unknown` obtuvo un coeficiente negativo de **-0.3961** frente a **-0.1746** de `default_no`, demostrando un comportamiento estadístico distinto.

**Tabla 1.** *Distribución de valores `"unknown"` en el conjunto limpio (n = 41,176)*

| Variable | Conteo `"unknown"` | Porcentaje (%) | Decisión de preprocesamiento |
|---|---:|---:|---|
| `default` | 8,596 | 20.88% | Conservado como categoría informativa |
| `education` | 1,730 | 4.20% | Conservado como categoría informativa |
| `housing` | 990 | 2.40% | Conservado como categoría informativa |
| `loan` | 990 | 2.40% | Conservado como categoría informativa |
| `job` | 330 | 0.80% | Conservado como categoría informativa |
| `marital` | 80 | 0.19% | Conservado como categoría informativa |

5. **Particionado estratificado y normalización sin fuga:** Se dividió el conjunto mediante `train_test_split(..., stratify=y, random_state=42)` en **70% entrenamiento (28,822 filas)**, **15% validación (6,177 filas)** y **15% prueba (6,177 filas)**, preservando exactamente una tasa positiva del **11.27%** en los tres subconjuntos. Posteriormente, el `ColumnTransformer` se ajustó únicamente con `X_train`:
   - **Rama numérica (10 columnas):** `SimpleImputer(strategy="median")` + `StandardScaler()` ($z = (x - \mu_{\text{train}}) / \sigma_{\text{train}}$), indispensable para estabilizar gradientes en TensorFlow.
   - **Rama categórica (10 columnas):** `SimpleImputer(strategy="most_frequent")` (respaldo ante nulos en inferencia) + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
   - La matriz final de características consta de **63 dimensiones** (`float32`).

### 2.3 Hallazgos Exploratorios de Estacionalidad y Macroeconomía

El análisis descriptivo reveló una fuerte sensibilidad de la suscripción frente a variables macroeconómicas y estacionales:
- **Efecto de `euribor3m`:** Cuando la tasa Euribor a 3 meses supera el `3.5%` (27,677 contactos), la conversión cae a **4.83%**. En contraste, en entornos de tasas bajas (`<= 1.5%`, 13,212 contactos), la conversión asciende a **24.02%** (casi 5 veces superior), alcanzando **44.25%** en el tramo intermedio `1.5%–3.5%` (287 contactos).
- **Estacionalidad por mes (`month`):** Los meses de mayor volumen como `may` (13,767 llamadas) registran apenas **6.44%** de conversión, mientras que meses de menor volumen como `mar` (**50.55%**), `dec` (**48.90%**), `sep` (**44.91%**) y `oct` (**43.93%**) multiplican la probabilidad de éxito. Esto explica por qué `bank-additional-full.csv` mantiene capacidad predictiva útil aun tras excluir `duration`.

---

## 3. Implementación del Modelo Supervisado y Arquitectura de Despliegue

### 3.1 Formulación Matemática en TensorFlow

Para cumplir con el requerimiento de implementar regresión logística usando TensorFlow y compararla frente a alternativas, se diseñaron dos arquitecturas en [src/ml/models.py](https://github.com/ToquiNovic/ACA1---Machine-Learning/blob/main/src/ml/models.py):

1. **Regresión Logística en TensorFlow (`bank_logistic_regression_tf`):** Modelada como una capa densa única con activación sigmoide y regularización $L_2$ ($\lambda = 10^{-4}$):
   $$\hat{p} = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}$$
   Entrenada minimizando la entropía cruzada binaria regularizada mediante el optimizador `Adam` (`learning_rate = 1e-3`) y parada temprana (`EarlyStopping` sobre `val_loss` con paciencia de 5 épocas).
2. **Perceptrón Multicapa en TensorFlow (`bank_mlp_classifier_tf`):** Arquitectura comparativa no lineal de estructura `Input(63) → Dense(32, ReLU, L2) → Dropout(0.2) → Dense(16, ReLU, L2) → Dense(1, Sigmoid)`.
3. **Estrategia frente al desbalanceo:** Se evaluó la regresión logística sin ponderación (umbral `0.50`) frente a modelos entrenados con pesos balanceados inversamente proporcionales a la frecuencia de clase:
   $$w_c = \frac{N}{2 \cdot N_c} \implies w_0 \approx 0.5634, \quad w_1 \approx 4.4369$$
   Adicionalmente, se calibró el umbral de clasificación $\tau \in [0.15, 0.85]$ sobre el **conjunto de validación** maximizando el `F1-Score`, evitando contaminar el conjunto de prueba en la selección de hiperparámetros y del modelo ganador.

### 3.2 Código Fundamental del Pipeline y Servicio REST

A continuación se documentan los fragmentos esenciales de preprocesamiento, modelado en TensorFlow e inferencia en `FastAPI + Uvicorn`:

```python
# src/ml/preprocessing.py — Ingeniería determinística compartida entre entrenamiento y API
def engineer_features(
    df: pd.DataFrame,
    *,
    include_duration: bool = False,
    unknown_as_missing: bool = False,
) -> pd.DataFrame:
    out = df.copy()
    if not include_duration and LEAKAGE_COLUMN in out.columns:
        out = out.drop(columns=[LEAKAGE_COLUMN])

    if "pdays" in out.columns:
        pdays_numeric = pd.to_numeric(out["pdays"], errors="coerce")
        out["was_previously_contacted"] = (
            pdays_numeric.notna() & (pdays_numeric != PDAYS_SENTINEL)
        ).astype(int)
        out["pdays"] = pdays_numeric.replace(PDAYS_SENTINEL, np.nan)
    return out
```

```python
# src/ml/models.py — Regresión logística y MLP en TensorFlow/Keras
def build_logistic_regression(input_dim: int, *, l2_reg: float = 1e-4, learning_rate: float = 1e-3) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,), name="features"),
        tf.keras.layers.Dense(
            units=1,
            activation="sigmoid",
            kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            name="logistic_output",
        ),
    ])
    return _compile_binary_model(model, learning_rate=learning_rate)
```

Para la puesta en marcha, `src/ml/train.py` selecciona el modelo ganador según `val_f1_score` (`mlp_tf_balanced`, `0.4859` frente a `0.4815` de `logistic_tf_balanced`) y persiste `preprocessor.joblib`, `bank_logistic_tf.keras`, `bank_mlp_tf.keras` y `metrics.json`. La API en `src/api/app.py` carga estos artefactos en su `lifespan`, expone `/health`, `/predict` y `/predict/batch` con validación `Pydantic v2` y soporte `CORS`. Por su parte, `src/ml/export_web.py` exporta las matrices de pesos y parámetros del `ColumnTransformer` hacia el frontend en React/Vite desplegado en **AWS Amplify** (`https://aca1-machine-learning.amplify.app`), permitiendo ejecutar inferencia matemática equivalente en el navegador o conectarse en vivo a Uvicorn.

---

## 4. Evaluación de Desempeño

La Tabla 2 presenta las métricas consolidadas sobre el conjunto de prueba (`n = 6,177`; `5,481` negativos reales y `696` positivos reales) junto con el experimento controlado de fuga de datos.

**Tabla 2.** *Métricas comparativas sobre el conjunto independiente de prueba (n = 6,177)*

| Modelo | Umbral | Épocas | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | MAE | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_tf_unweighted` | 0.50 | 23 | **0.9008** | **0.6967** | 0.2112 | 0.3241 | 0.7965 | 0.4519 | **0.1563** | **0.2793** |
| `logistic_tf_balanced` | 0.66 | 32 | 0.8752 | 0.4552 | 0.5474 | 0.4971 | 0.7992 | 0.4509 | 0.3545 | 0.3998 |
| `mlp_tf_balanced` *(activo)* | 0.72 | 18 | 0.8807 | 0.4746 | **0.5503** | **0.5096** | **0.8049** | **0.4718** | 0.3490 | 0.3975 |
| `logistic_sklearn_balanced` | 0.68 | — | 0.8765 | 0.4596 | 0.5474 | 0.4997 | 0.8024 | 0.4519 | 0.3561 | 0.4018 |
| *Benchmark con `duration` (fuga)* | 0.50 | 20 | 0.9089 | 0.6658 | 0.3836 | 0.4868 | 0.9341 | 0.5900 | 0.1278 | 0.2524 |

*Nota.* Fuente: Salida registrada en [artifacts/metrics.json](https://github.com/ToquiNovic/ACA1---Machine-Learning/blob/main/artifacts/metrics.json) y [notebooks/aca1_bank_marketing.ipynb](https://github.com/ToquiNovic/ACA1---Machine-Learning/blob/main/notebooks/aca1_bank_marketing.ipynb).

### Análisis de Matrices de Confusión (Tabla 3)

**Tabla 3.** *Desglose de aciertos y errores en el conjunto de prueba (n = 6,177)*

| Modelo | TN | FP | FN | TP | Especificidad (TNR) | Sensibilidad (Recall) |
|---|---:|---:|---:|---:|---:|---:|
| `logistic_tf_unweighted` | 5,417 | 64 | 549 | 147 | 98.83% | 21.12% |
| `logistic_tf_balanced` | 5,025 | 456 | 315 | 381 | 91.68% | 54.74% |
| `mlp_tf_balanced` | 5,057 | 424 | 313 | 383 | 92.26% | 55.03% |
| `logistic_sklearn_balanced` | 5,033 | 448 | 315 | 381 | 91.83% | 54.74% |

- En **`logistic_tf_unweighted`**, el modelo acierta el 98.83% de los negativos (`TN = 5,417`), pero **omite 549 de los 696 clientes que sí habrían contratado el depósito** (`FN = 549`, tasa de falsos negativos del `78.88%`).
- Al incorporar `class_weight="balanced"` y ajustar el umbral en **`logistic_tf_balanced`**, los verdaderos positivos suben de **147 a 381** (recuperando **234 clientes potenciales adicionales**), duplicando con creces el `Recall` (`54.74%`) y elevando el `F1-Score` en **+53.4%** relativo (`0.3241 → 0.4971`).
- **`mlp_tf_balanced`** mejora simultáneamente ambos ejes frente a la regresión logística balanceada: reduce los falsos positivos de `456` a `424` y sube los verdaderos positivos a `383` (`Precision = 0.4746`, `Recall = 0.5503`, `F1-Score = 0.5096`, `PR-AUC = 0.4718`).

---

## 5. Análisis Crítico y Comparación de Alternativas

### 5.1 La Paradoja de la *Accuracy* frente al *F1-Score* y *PR-AUC*

Con un `88.73%` de clientes que no suscriben, un clasificador trivial que responda siempre `"no"` obtendría `88.73%` de exactitud con cero utilidad comercial. Por esa razón, la `Accuracy` del `90.08%` en el modelo sin pesos resulta engañosa: penaliza mínimamente equivocarse en la clase minoritaria. En problemas financieros desbalanceados, el balance operativo entre costo de llamada (`FP`) y oportunidad perdida (`FN`) debe evaluarse mediante **`F1-Score`**, **`Recall`** y **`PR-AUC`** (área bajo la curva Precisión–Recall, mucho más estricta que `ROC-AUC` cuando la clase positiva es minoritaria). Bajo este criterio, `mlp_tf_balanced` (`PR-AUC = 0.4718`) supera tanto al baseline sin balanceo (`0.4519`) como a las regresiones logísticas balanceadas (`0.4509` y `0.4519`).

### 5.2 Comportamiento de `MAE` y `RMSE` ante Reponderación de Clases

Un hallazgo relevante de la Tabla 2 es que `MAE` y `RMSE` son menores en `logistic_tf_unweighted` (`0.1563` y `0.2793`) que en los modelos balanceados (`~0.35` y `~0.40`). Lejos de indicar un error de implementación, este efecto tiene explicación matemática directa: al multiplicar por ~7.87 la penalización relativa de la clase positiva (`4.4369 / 0.5634`), el término independiente (*bias*) de la función sigmoide se desplaza hacia valores mayores, inflando las probabilidades predichas para toda la población. Esto degrada la calibración absoluta medida por error cuadrático (`RMSE`/`MAE`), pero mejora la capacidad de ordenamiento (`ROC-AUC` sube de `0.7965` a `0.7992` y `0.8049`) y se compensa exactamente moviendo el umbral de corte de `0.50` a `0.66` y `0.72`.

### 5.3 Cuantificación Empírica del *Data Leakage* en `duration`

Al entrenar una regresión logística en TensorFlow incluyendo `duration`, el `ROC-AUC` salta artificialmente de **0.7965** a **0.9341** (`+0.1376`) y el `PR-AUC` de **0.4519** a **0.5900**. Este contraste demuestra por qué un flujo sin auditoría previa habría reportado un modelo aparentemente sobresaliente en laboratorio pero completamente inutilizable en producción antes de marcar el teléfono.

### 5.4 Interpretabilidad (Regresión Logística) frente a Capacidad No Lineal (MLP)

La Regresión Logística en TensorFlow iguala el comportamiento de `LogisticRegression` de Scikit-Learn (`ROC-AUC = 0.7992` vs. `0.8024`; `Recall = 0.5474` en ambos), ofreciendo **interpretabilidad directa** sobre sus coeficientes estandarizados:
- **Impulsores positivos principales:** contacto en marzo (`month_mar = +1.0204`), canal celular (`contact_cellular = +0.3481`), diciembre (`+0.3320`), octubre (`+0.2987`), perfil estudiante (`+0.2916`), haber sido contactado en campaña previa (`was_previously_contacted = +0.2481`) y jubilados (`+0.2086`).
- **Factores inhibidores principales:** campañas masivas de mayo (`month_may = -0.5985`), alto nivel de empleo agregado (`nr.employed = -0.5307`), fracaso previo (`poutcome_failure = -0.4508`), estado crediticio desconocido (`default_unknown = -0.3961`) y tasas `euribor3m` elevadas (`-0.1624`).

El **MLP en TensorFlow** sacrifica esa lectura lineal directa de pesos, pero logra capturar interacciones no lineales entre perfil demográfico y ciclo macroeconómico, reduciendo errores de clasificación (`31` falsos positivos menos que la regresión logística balanceada) y alcanzando los mejores indicadores globales.

### 5.5 Validación de Ingeniería y Limitaciones Metodológicas

La solución fue verificada íntegramente mediante pruebas automatizadas (`5/5` pruebas en `pytest` cubriendo preprocesamiento, prevención de fuga, API FastAPI y cabeceras `CORS`; `3/3` pruebas en `vitest` verificando paridad numérica `< 1e-4` entre el motor exportado al navegador y las predicciones reales de Keras). Como limitaciones metodológicas y líneas de trabajo futuro se identifican:
1. **Validación temporal (*time-based split*):** dado que `bank-additional-full.csv` está ordenado cronológicamente (2008–2010) y contiene series macroeconómicas, una iteración posterior debería evaluar particionado temporal (entrenar en 2008–2009 y probar en 2010) para medir estabilidad ante *concept drift*.
2. **Calibración probabilística post-balanceo:** si el área comercial requiere interpretar la salida directamente como probabilidad real de conversión y no solo como puntaje de priorización, se recomienda aplicar *Platt scaling* o calibración isotónica sobre validación.
3. **Ensambles basados en árboles:** evaluar modelos como LightGBM o XGBoost como siguiente paso comparativo sobre datos tabulares.

---

## 6. Conclusiones

1. Se cumplió satisfactoriamente el objetivo de la actividad ACA 1 mediante la implementación de modelos de aprendizaje supervisado en **TensorFlow** y **Scikit-Learn** sobre un problema real de clasificación bancaria (`41,176` registros limpios), complementado con un servicio REST en **FastAPI + Uvicorn** y una vista web interactiva publicada en **AWS Amplify**.
2. La limpieza rigurosa de duplicados, la ingeniería sobre el centinela `pdays = 999`, la conservación informativa de `"unknown"` y, sobre todo, la exclusión de `duration` para evitar fuga de datos garantizan un sistema realista utilizable antes de realizar la llamada comercial.
3. En conjuntos altamente desbalanceados (`11.27%` clase positiva), confiar en la `Accuracy` conduce a modelos inoperantes (`21.12%` de `Recall`); combinar `class_weight="balanced"` con ajuste de umbral en validación permitió elevar el `Recall` a **55.03%** y el `F1-Score` de **0.3241** a **0.5096** (`ROC-AUC = 0.8049`).
4. La comparación entre Regresión Logística en TensorFlow, MLP en TensorFlow y Scikit-Learn confirmó consistencia matemática entre librerías y permitió equilibrar interpretabilidad ejecutiva frente a capacidad predictiva no lineal.

---

## Referencias

Abadi, M., Agarwal, A., Barham, P., Brevdo, E., Chen, Z., Citro, C., Corrado, G. S., Davis, A., Dean, J., Devin, M., Ghemawat, S., Goodfellow, I., Harp, A., Irving, G., Isard, M., Jia, Y., Jozefowicz, R., Kaiser, L., Kudlur, M., ... Zheng, X. (2016). TensorFlow: Large-scale machine learning on heterogeneous distributed systems. *arXiv*. https://arxiv.org/abs/1603.04467

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, *62*, 22–31. https://doi.org/10.1016/j.dss.2014.03.001

Moro, S., Laureano, R., & Cortez, P. (2011). Using data mining for bank direct marketing: An application of the CRISP-DM methodology. En P. Novais, D. Preuveneers, & J. M. Corchado (Eds.), *Proceedings of the European Simulation and Modelling Conference (ESM'2011)* (pp. 117–121). EUROSIS. http://hdl.handle.net/1822/14838

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830.

Ramírez, S. (s. f.). *FastAPI: Modern, fast (high-performance) web framework for building APIs with Python*. https://fastapi.tiangolo.com/

Toquica Agudelo, J. D. (2026). *ACA 1 – Bank Marketing con TensorFlow, FastAPI/Uvicorn y Reporte Web Interactivo* [Repositorio de software y aplicación web]. GitHub / AWS Amplify. https://github.com/ToquiNovic/ACA1---Machine-Learning · https://aca1-machine-learning.amplify.app
