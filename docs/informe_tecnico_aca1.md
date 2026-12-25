# Informe Técnico — ACA 1: Introducción y Aprendizaje Supervisado

**Título:** Predicción de Suscripción a Depósitos Bancarios a Plazo mediante Regresión Logística y Redes Neuronales en TensorFlow Desplegadas con FastAPI y Uvicorn  
**Autor:** Jose Daniel Toquica Agudelo  
**Programa:** Especialización / Machine Learning (Modalidad Virtual)  
**Institución:** Corporación Unificada Nacional de Educación Superior (CUN)  
**Docente:** Luis Fernando Jacobo Pérez  
**Actividad:** ACA 1 – Predicción de valores mediante modelos supervisados  
**Fecha:** Diciembre de 2026  

---

## Resumen

Las campañas de telemercadeo bancario presentan tasas de conversión reducidas y altos costos operativos por contacto. El presente informe técnico documenta el diseño, preprocesamiento, entrenamiento, evaluación y despliegue en producción de un modelo de aprendizaje supervisado para predecir la suscripción de depósitos a plazo fijo (`y`) utilizando el conjunto de datos *Bank Marketing* (`bank-additional-full.csv`, 41,188 registros y 20 variables explicativas). Se implementó una arquitectura modular en Python gestionada con `uv`, empleando **Scikit-Learn** para el preprocesamiento libre de fuga de datos (*data leakage*), **TensorFlow/Keras** para el entrenamiento de Regresión Logística y un Perceptrón Multicapa (MLP), y **FastAPI** sobre **Uvicorn** para exponer la inferencia en tiempo real. Tras eliminar 12 duplicados exactos, excluir la variable `duration` para evitar fuga de información posterior a la llamada y aplicar ponderación balanceada de clases (`class_weight`) junto con calibración de umbral en validación, el modelo **Regresión Logística en TensorFlow balanceada** alcanzó un `F1-Score` de **0.4971** (`ROC-AUC = 0.7992`, `Recall = 0.5474`), superando ampliamente al modelo sin balanceo (`F1-Score = 0.3241`, `Recall = 0.2112`), mientras que el modelo **MLP en TensorFlow** logró el mejor desempeño global con `F1-Score = 0.5096` y `ROC-AUC = 0.8049`.

**Palabras clave:** aprendizaje supervisado, regresión logística, TensorFlow, FastAPI, Uvicorn, desbalanceo de clases, fuga de datos, Bank Marketing.

---

## 1. Introducción

La optimización de campañas de mercadeo directo en el sector financiero requiere priorizar clientes con mayor propensión a contratar un producto antes de realizar la llamada telefónica. Cuando las instituciones contactan de forma indiscriminada a toda su base de clientes, incurren en costos elevados de centro de contacto y deterioro de la experiencia del usuario.

El objetivo de esta actividad (ACA 1) es aplicar modelos de aprendizaje supervisado para resolver un problema real de clasificación binaria: predecir si un cliente suscribirá un depósito bancario a plazo (`yes` / `no`). Para ello, se seleccionó el dataset abierto *Bank Marketing (with social/economic context)* del repositorio UCI (*bank-additional-full.csv*), enriquecido con cinco indicadores macroeconómicos nacionales de Portugal (Moro et al., 2014). Además de la exploración y evaluación analítica en Jupyter Notebook, la solución integra un servicio REST con **FastAPI** y **Uvicorn** que garantiza reproducibilidad entre entrenamiento e inferencia.

---

## 2. Metodología: Preparación y Comprensión de los Datos

### 2.1 Descripción del Conjunto de Datos

El archivo `dataset/bank-additional/bank-additional/bank-additional-full.csv` contiene **41,188 observaciones** y **21 columnas** (20 atributos de entrada y la variable objetivo binaria `y`), delimitadas por punto y coma (`;`). Las variables se agrupan en cuatro categorías:

1. **Datos del cliente:** `age`, `job`, `marital`, `education`, `default`, `housing`, `loan`.
2. **Información de la campaña actual:** `contact`, `month`, `day_of_week`, `duration`, `campaign`.
3. **Historial de campañas previas:** `pdays`, `previous`, `poutcome`.
4. **Contexto social y económico:** `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`.

La variable objetivo presenta un **fuerte desbalanceo de clases**: **36,548 registros negativos (`no`, 88.73%)** frente a **4,640 registros positivos (`yes`, 11.27%)**.

### 2.2 Limpieza, Imputación, Selección de Variables y Normalización

Cada decisión de preprocesamiento en `src/ml/preprocessing.py` se fundamentó en criterios estadísticos y de negocio:

1. **Eliminación de duplicados antes del particionado:** Se identificaron y eliminaron **12 registros duplicados exactos**, obteniendo 41,176 observaciones únicas. Hacerlo antes del particionado evita que un mismo registro aparezca simultáneamente en entrenamiento y prueba.
2. **Exclusión de `duration` por fuga de información (*target leakage*):** De acuerdo con Moro et al. (2014), la duración de la llamada en segundos (`duration`) solo se conoce una vez concluido el contacto telefónico, momento en el que también se conoce si el cliente aceptó o no el depósito. Mantenerla en un modelo productivo invalidaría el sistema porque el dato no existe *antes* de marcar. Por ello, `duration` fue excluida del pipeline productivo (y de los esquemas de la API Uvicorn), conservándose únicamente en un experimento controlado del notebook para cuantificar su efecto artificial.
3. **Tratamiento del valor centinela `pdays = 999`:** El **96.32%** de las observaciones registran `pdays = 999` para indicar que el cliente no fue contactado en campañas previas. Tratar `999` como un valor numérico continuo distorsionaría la media, la desviación estándar y los pesos de un modelo lineal. En consecuencia, se creó la variable binaria derivada `was_previously_contacted` (`1` si `pdays != 999`, `0` en caso contrario) y se reemplazó `999` por `NaN` para imputar mediante la **mediana** aprendida exclusivamente sobre el conjunto de entrenamiento.
4. **Manejo de la categoría `"unknown"`:** El conjunto de datos no contiene valores nulos explícitos, pero sí la etiqueta `"unknown"` en seis variables categóricas: `default` (8,597 casos; 20.87%), `education` (1,731; 4.20%), `housing` (990; 2.40%), `loan` (990; 2.40%), `job` (330; 0.80%) y `marital` (80; 0.19%). Se decidió conservar `"unknown"` como categoría informativa explícita en lugar de imputarla por moda, dado que la ausencia de historial crediticio declarado aporta señal predictiva y evita introducir sesgos artificiales en un 20.87% de la muestra de `default`.
5. **Particionado estratificado y prevención de fuga en transformadores:** Se dividió el conjunto limpio mediante muestreo estratificado en **70% entrenamiento (28,822 filas)**, **15% validación (6,177 filas)** y **15% prueba (6,177 filas)**, manteniendo la proporción positiva exacta de **11.27%** en los tres subconjuntos. Posteriormente, se ajustó un `ColumnTransformer` de Scikit-Learn únicamente sobre el conjunto de entrenamiento:
   - **Variables numéricas (10):** `SimpleImputer(strategy="median")` seguido de `StandardScaler()` (media 0 y desviación estándar 1, indispensable para la estabilidad numérica del descenso por gradiente en TensorFlow).
   - **Variables categóricas (10):** `SimpleImputer(strategy="most_frequent")` (respaldo ante nulos en inferencia) seguido de `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
   - El espacio transformado resultante consta de **63 características** (`n_transformed_features = 63`).

---

## 3. Implementación del Modelo Supervisado y Despliegue con Uvicorn

### 3.1 Formulación de Modelos en TensorFlow

Siguiendo la consigna de implementar regresión logística con TensorFlow y comparar alternativas (`src/ml/models.py` y `src/ml/train.py`), se construyeron las siguientes arquitecturas con semilla fija (`RANDOM_STATE = 42`), función de pérdida `BinaryCrossentropy`, optimizador `Adam` (`learning_rate = 1e-3`) y parada temprana (`EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`):

1. **Regresión Logística en TensorFlow (`logistic_tf_unweighted`):** Una capa `Dense(units=1, activation="sigmoid")` con regularización L2 (`1e-4`), equivalente matemático exacto de la regresión logística binaria, entrenada sin ponderación de clases y evaluada con el umbral estándar `0.50`.
2. **Regresión Logística en TensorFlow Balanceada (`logistic_tf_balanced`):** Misma arquitectura logística, incorporando pesos de clase inversamente proporcionales a la frecuencia (`compute_class_weight("balanced")`) y calibración del umbral de decisión sobre el conjunto de validación para maximizar el `F1-Score`.
3. **Perceptrón Multicapa en TensorFlow (`mlp_tf_balanced`):** Red neuronal ligera (`Dense(32, relu)` → `Dropout(0.2)` → `Dense(16, relu)` → `Dense(1, sigmoid)`) con regularización L2 y pesos balanceados para capturar interacciones no lineales entre variables demográficas y macroeconómicas.
4. **Referencia en Scikit-Learn (`logistic_sklearn_balanced`):** `LogisticRegression(max_iter=1000, class_weight="balanced")` ajustada sobre la misma matriz transformada como control metodológico.

### 3.2 Arquitectura de Servicio REST (FastAPI + Uvicorn)

Para operacionalizar el modelo ganador en TensorFlow (`mlp_tf_balanced`, seleccionado automáticamente según el mejor `F1-Score` en validación: `0.4859` frente a `0.4815` de la regresión logística balanceada), se implementó una API REST en `src/api/app.py` y `src/api/schemas.py` ejecutada mediante **Uvicorn**:

- **Ciclo de vida (`lifespan`):** Carga en memoria una sola vez el `ColumnTransformer` (`artifacts/preprocessor.joblib`), el modelo TensorFlow (`artifacts/bank_mlp_tf.keras`) y el umbral calibrado (`0.72` desde `artifacts/metrics.json`).
- **Validación estricta con Pydantic v2:** El esquema `ClientFeaturesRequest` valida tipos, rangos (`age >= 18`, `campaign >= 1`, `pdays >= 0`) y dominios categóricos exactos, rechazando entradas inválidas con código HTTP `422`.
- **Consistencia entrenamiento-inferencia:** Toda petición recibida en `POST /predict` o `POST /predict/batch` atraviesa exactamente la misma función `engineer_features(..., include_duration=False)` y el mismo `preprocessor.transform()` utilizados durante el entrenamiento.

---

## 4. Evaluación de Desempeño

La Tabla 1 resume los resultados observados sobre el conjunto independiente de prueba (**6,177 clientes**) sin incluir `duration`, junto con el experimento controlado con fuga de información.

**Tabla 1.** *Comparación de desempeño en el conjunto de prueba (n = 6,177)*

| Modelo | Umbral | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | MAE | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_tf_unweighted` | 0.50 | **0.9008** | **0.6967** | 0.2112 | 0.3241 | 0.7965 | 0.4519 | **0.1563** | **0.2793** |
| `logistic_tf_balanced` | 0.66 | 0.8752 | 0.4552 | 0.5474 | 0.4971 | 0.7992 | 0.4509 | 0.3545 | 0.3998 |
| `mlp_tf_balanced` *(activo)* | 0.72 | 0.8807 | 0.4746 | **0.5503** | **0.5096** | **0.8049** | **0.4718** | 0.3490 | 0.3975 |
| `logistic_sklearn_balanced` | 0.68 | 0.8765 | 0.4596 | 0.5474 | 0.4997 | 0.8024 | 0.4519 | 0.3561 | 0.4018 |
| *Benchmark con `duration` (leakage)* | 0.50 | 0.9089 | 0.6658 | 0.3836 | 0.4868 | 0.9341 | 0.5900 | 0.1278 | 0.2524 |

*Nota.* Fuente: Ejecución reproducible de `src/ml/train.py` y `notebooks/aca1_bank_marketing.ipynb`. En el conjunto de prueba hay 696 casos positivos reales y 5,481 negativos.

### Interpretación de las Matrices de Confusión

- **Regresión Logística TensorFlow sin pesos (`0.50`):** `TN = 5,417`, `FP = 64`, `FN = 549`, `TP = 147`. Aunque exhibe la *Accuracy* más alta (90.08%), falla en identificar el **78.88%** de los compradores reales (549 falsos negativos).
- **Regresión Logística TensorFlow balanceada (`0.66`):** `TN = 5,025`, `FP = 456`, `FN = 315`, `TP = 381`. Captura más del doble de suscripciones reales respecto al modelo sin pesos (`Recall = 54.74%`), elevando el `F1-Score` de `0.3241` a `0.4971`.
- **MLP en TensorFlow balanceado (`0.72`):** `TN = 5,057`, `FP = 424`, `FN = 313`, `TP = 383`. Logra simultanemente la mayor sensibilidad (`Recall = 55.03%`), mejor equilibrio (`F1-Score = 0.5096`), mayor discriminación (`ROC-AUC = 0.8049`) y menor tasa de falsos positivos entre los modelos balanceados (`424` vs. `456`).

---

## 5. Análisis Crítico y Comparación de Alternativas

1. **La paradoja de la *Accuracy* frente al *F1-Score*:** En problemas con un 88.73% de clase negativa, un clasificador trivial que prediga siempre `"no"` obtiene 88.73% de exactitud con utilidad comercial nula. Esto se evidencia en `logistic_tf_unweighted` (90.08% de *Accuracy*, pero solo 21.12% de *Recall*). El uso de `class_weight` y la calibración del umbral en validación sacrifican ~2 puntos de exactitud global para recuperar 236 clientes potenciales adicionales en la muestra de prueba.
2. **Interpretación de `MAE` y `RMSE` bajo reponderación de clases:** Se observa que `MAE` y `RMSE` aumentan al pasar del modelo sin pesos (`0.1563` / `0.2793`) al modelo balanceado (`0.3545` / `0.3998`). Este fenómeno es esperado desde la teoría probabilística: asignar mayor peso a la clase minoritaria desplaza el sesgo (*intercept*) de la función sigmoide hacia arriba para penalizar más los falsos negativos, alterando la calibración absoluta de las probabilidades sin degradar la capacidad de ordenamiento (`ROC-AUC` mejora de `0.7965` a `0.7992`). Por ello, el umbral de decisión óptimo se ajusta de `0.50` a `0.66` (Regresión Logística) y `0.72` (MLP).
3. **Impacto empírico del *data leakage* en `duration`:** Al incluir `duration`, el `ROC-AUC` se dispara artificialmente de `0.7965` a `0.9341` y el `PR-AUC` de `0.4519` a `0.5900`. Este salto ilustra por qué una evaluación acrítica conduciría a desplegar un modelo inservible en un entorno operativo previo a la llamada.
4. **Regresión Logística vs. MLP en TensorFlow:** La regresión logística en TensorFlow (`F1 = 0.4971`) converge prácticamente al mismo rendimiento que `LogisticRegression` de Scikit-Learn (`F1 = 0.4997`), ofreciendo **interpretabilidad directa** sobre los pesos de las variables (por ejemplo, el fuerte efecto de indicadores macroeconómicos como `emp.var.rate`, `nr.employed`, `euribor3m` y el historial `poutcome_success`). El MLP (`F1 = 0.5096`, `PR-AUC = 0.4718`) aporta una mejora moderada al capturar no linealidades, a costa de menor transparencia directa en sus pesos.

---

## 6. Conclusiones

1. Se estructuró e implementó una solución integral de aprendizaje supervisado en Python con **TensorFlow**, **Scikit-Learn**, **Jupyter Notebook** y **FastAPI/Uvicorn**, verificada mediante pruebas unitarias y de integración (`pytest`) y pruebas HTTP en vivo.
2. La ingeniería de características sin fuga de datos —exclusión de `duration`, separación de `pdays = 999` mediante `was_previously_contacted`, conservación informativa de `"unknown"` y ajuste estricto del `ColumnTransformer` sobre el conjunto de entrenamiento— resulta determinante para garantizar validez real en producción.
3. Frente al desbalanceo de clases (11.27%), la combinación de `class_weight="balanced"` y ajuste de umbral en validación permitió duplicar con creces el `Recall` (de 21.12% a 55.03%) y elevar el `F1-Score` de `0.3241` a `0.5096`.
4. Como trabajo futuro, se recomienda incorporar calibración isotónica o de Platt (*Platt scaling*) sobre las probabilidades del modelo balanceado si el negocio requiere usar el puntaje directamente como probabilidad financiera calibrada, así como evaluar modelos basados en ensambles de árboles (*Gradient Boosting*) como siguiente iteración comparativa.

---

## Referencias

Abadi, M., Agarwal, A., Barham, P., Brevdo, E., Chen, Z., Citro, C., Corrado, G. S., Davis, A., Dean, J., Devin, M., Ghemawat, S., Goodfellow, I., Harp, A., Irving, G., Isard, M., Jia, Y., Jozefowicz, R., Kaiser, L., Kudlur, M., ... Zheng, X. (2016). TensorFlow: Large-scale machine learning on heterogeneous distributed systems. *arXiv*. https://arxiv.org/abs/1603.04467

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, *62*, 22–31. https://doi.org/10.1016/j.dss.2014.03.001

Moro, S., Laureano, R., & Cortez, P. (2011). Using data mining for bank direct marketing: An application of the CRISP-DM methodology. En P. Novais, D. Preuveneers, & J. M. Corchado (Eds.), *Proceedings of the European Simulation and Modelling Conference (ESM'2011)* (pp. 117–121). EUROSIS. http://hdl.handle.net/1822/14838

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830.

Ramírez, S. (s. f.). *FastAPI: Modern, fast (high-performance) web framework for building APIs with Python*. https://fastapi.tiangolo.com/
