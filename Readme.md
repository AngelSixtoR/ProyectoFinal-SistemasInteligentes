# Proyecto SI — Estructura económica y dinamismo laboral municipal en México

Sistema de Inteligencia Artificial que aprende de datos abiertos del **INEGI** para
relacionar la **estructura económica de los municipios** (DENUE) con sus **indicadores
laborales** (ILMM) y estimar la tasa de ocupación municipal mediante Machine Learning.

- **Variable objetivo:** `EstisiOCU` — tasa de ocupación (población ocupada de 15+ años
  sobre población de 15+ años), ILMM 2025 T1.
- **Predictoras:** 29 variables construidas **únicamente** desde DENUE (tamaño,
  composición SCIAN, diversificación, concentración, tamaño empresarial).
- **Algoritmos:** Decision Tree (profundidad 4) y Random Forest (300 árboles).
- **Resultado principal:** Random Forest explica ~35% de la varianza de la tasa de
  ocupación con solo información económica (R² = 0.352, MAE = 0.0224).

---

## Índice

1. [Problema que resuelve](#1-problema-que-resuelve)
2. [Estructura del proyecto](#2-estructura-del-proyecto)
3. [Requisitos y ejecución](#3-requisitos-y-ejecución)
4. [El código: módulo por módulo](#4-el-código-módulo-por-módulo)
5. [Flujo de ejecución (5 pasos)](#5-flujo-de-ejecución-5-pasos)
6. [Representación de variables](#6-representación-de-variables)
7. [Resultados y qué significan](#7-resultados-y-qué-significan)
8. [Los 5 casos de prueba](#8-los-5-casos-de-prueba)
9. [Análisis de brechas municipales](#9-análisis-de-brechas-municipales)
10. [Importancia de variables](#10-importancia-de-variables)
11. [Salidas generadas](#11-salidas-generadas)
12. [Limitaciones](#12-limitaciones)

---

## 1. Problema que resuelve

En México la actividad económica y las oportunidades laborales se concentran en
determinadas regiones. Algunos municipios tienen una estruct empresarial diversificada
y mayor generación de empleo; otros, menos establecimientos o una composición productiva
menos variada.

**Preguntas del proyecto:**

- ¿Qué características económicas tienen los municipios con mayor dinamismo laboral?
- ¿Qué sectores predominan en esos municipios?
- ¿Existe relación entre la cantidad/composición de establecimientos y los indicadores
  laborales?
- ¿Qué municipios tienen estructuras similares a otros con mejores indicadores?
- ¿Qué patrones productivos podrían replicarse en otras comunidades?

**Formulación como problema de IA:** aprendizaje supervisado de regresión. El modelo
recibe variables económicas (DENUE) y aprende a estimar la tasa de ocupación observada
(ILMM). Con esa estimación se calcula la **brecha municipal**:

```
brecha = observado (ILMM) − estimado (modelo)
```

- `brecha > 0` → el municipio rinde **mejor** de lo que sugiere su estructura económica
  (candidato a referente replicable).
- `brecha ≈ 0` → se comporta como la mayoría con estructura similar.
- `brecha < 0` → queda **por debajo** de lo esperado (posible oportunidad de mejora).

---

## 2. Estructura del proyecto

```text
ProyectoSI/
├── Datos abiertos/               # fuente de verdad
│   ├── raw/DENUE/                # DENUE 05/2026: entidades 09, 14, 15
│   │   └── (CSV por entidad + diccionarios)
│   ├── ILMM/ilmm_2025_bd_xlsx/   # ILMM 2025 T1
│   │   └── base_datos/EAP_ESTIMACIONES_PEA_OCU_INF_2025_T1.xlsx
│   └── processed/
│       └── datos_limpios_integrados.csv   # 266 municipios integrados
│
├── Codigo/
│   ├── src/
│   │   ├── data/carga_y_limpieza.py          # carga + integración
│   │   ├── features/construccion_variables.py # 29 predictoras
│   │   ├── models/decision_tree.py            # DT (depth=4)
│   │   ├── models/random_forest.py            # RF (300 árboles)
│   │   ├── evaluation/metricas.py             # MAE, RMSE, R²
│   │   ├── evaluation/casos_prueba.py         # 5 casos
│   │   └── analysis/interpretacion_resultados.py  # figuras
│   ├── main.py                    # orquestador (ejecutar este)
│   ├── requirements.txt
│   └── .venv/                     # entorno virtual
│
├── results/
│   ├── metrics/
│   │   ├── metricas.json          # métricas de todos los modelos
│   │   └── importancia_variables.csv
│   ├── figures/
│   │   ├── importancia_variables.png
│   │   ├── pred_vs_observado.png
│   │   └── residuos.png
│   └── predictions/
│       ├── predicciones_prueba.csv    # 54 municipios de prueba
│       ├── casos_prueba.csv           # 5 casos evaluados
│       └── brecha_municipios.csv      # ranking de brechas (266)
│
├── modelos/modelos_entrenados/
│   ├── decision_tree.joblib
│   └── random_forest.joblib
│
├── Trabajo_escrito/               # documento LaTeX
├── instrucciones.md
└── Readme.md
```

---

## 3. Requisitos y ejecución

### Requisitos

- Python 3.13+ (probado en Windows)
- Dependencias en `Codigo/requirements.txt`: pandas, numpy, scikit-learn, matplotlib,
  seaborn, openpyxl, joblib

### Ejecución

```powershell
cd Codigo
.venv\Scripts\activate      # activar entorno virtual
pip install -r requirements.txt   # solo la primera vez
python main.py
```

La primera ejecución construye el dataset desde los CSV/XLSX crudos. Las siguientes
reutilizan `datos_limpios_integrados.csv` si ya existe.

**Tiempo estimado:** 1–3 minutos (entrenamiento del RF con `n_jobs=-1`).

### Reconstruir solo el dataset

```powershell
python -m src.data.carga_y_limpieza
```

---

## 4. El código: módulo por módulo

### `main.py` — orquestador

Coordina todo el pipeline en 5 pasos (ver §5). Divide datos 80/20 con
`random_state=42`, entrena ambos modelos, calcula validación cruzada de 5 pliegues,
compara contra un baseline (siempre predecir la media), guarda métricas, predicciones,
brechas, figuras y modelos en disco.

### `src/data/carga_y_limpieza.py` — datos

| Función | Qué hace |
|---|---|
| `load_denue()` | Lee todos los CSV `denue_inegi_*.csv` de `raw/DENUE/` (latin-1), normaliza columnas, construye `cvegeo` (entidad+municipio), filtra `codigo_act` a 6 dígitos SCIAN válidos |
| `load_ilmm()` | Lee el XLSX de estimaciones ILMM 2025 T1, normaliza `CVEGEO` a 5 dígitos |
| `aggregate_denue()` | Agrega por municipio: total de establecimientos, conteos por división SCIAN (`div_XX`), conteos por rango de personal ocupado (`po_...`) |
| `build_dataset()` | Une DENUE agregado con ILMM por `CVEGEO` (inner join), agrega nombres de entidad, guarda en `processed/` |

**Resultado:** 266 municipios (CDMX, Jalisco, Estado de México) con 1,687,708
establecimientos integrados.

### `src/features/construccion_variables.py` — predictoras

Construye las 29 variables a partir del DENUE agregado:

| Tipo | Variables | Descripción |
|---|---|---|
| Tamaño | `n_establecimientos`, `log_establecimientos` | conteo total y su logaritmo |
| Composición | `grp_*` (20 grupos) | proporción de establecimientos por grupo SCIAN agrupado |
| Diversificación | `diversificacion` | entropía de Shannon normalizada ∈ [0,1] |
| Concentración | `concentracion_hhi` | Herfindahl-Hirschman Index = Σ pᵢ² |
| Tamaño empresarial | `share_micro`, `share_mediano`, `share_grande` | proporción por rango de personal ocupado |

**Grupos SCIAN (`grp_*`):** agro, mineria, energia, construccion, manufactura,
comercio_may, comercio_min, transporte, informacion, financiero, inmobiliario,
profesionales, corporativo, serv_admin, educativo, salud, esparcimiento, hospedaje,
otros_serv, gobierno (+ derivados `grp_comercio` y `grp_servicios`).

**Exclusiones:** `FEATURE_EXCLUDE` garantiza que ninguna variable del ILMM (incluida
la objetivo) entre como predictor.

### `src/models/` — algoritmos

| Modelo | Configuración | Por qué |
|---|---|---|
| `DecisionTreeRegressor` | `max_depth=4`, `min_samples_leaf=10` | árbol interpretable de 12 hojas; reglas legibles |
| `RandomForestRegressor` | `n_estimators=300`, `min_samples_leaf=5`, `n_jobs=-1` | promediado reduce varianza; importancia de variables |

### `src/evaluation/` — métricas y pruebas

- `metricas.py`: `compute_metrics()` devuelve MAE, RMSE, R².
- `casos_prueba.py`: selecciona y evalúa los 5 casos (ver §8). El caso 5 usa
  `StandardScaler` + distancia Euclidiana para encontrar el vecino estructuralmente
  más parecido con mejor indicador.

### `src/analysis/interpretacion_resultados.py` — figuras

Genera 3 PNG con backend `Agg` (sin ventana):
1. **Importancia de variables** — barras horizontales del RF.
2. **Predicho vs observado** — dispersión con diagonal ideal.
3. **Residuos** — histograma + KDE de (observado − estimado).

---

## 5. Flujo de ejecución (5 pasos)

```
python main.py
```

| Paso | Acción | Salida |
|---|---|---|
| **[1/5] Datos** | Carga `datos_limpios_integrados.csv` (o lo construye desde raw) | DataFrame 266 municipios |
| **[2/5] Variables** | `build_features()` + `get_feature_columns()`; split 80/20 | X (29 cols), y; train=212, test=54 |
| **[3/5] Modelos** | Entrena DT y RF; CV de 5 pliegues; calcula baseline (media del train) | dict de métricas por modelo |
| **[4/5] Evaluación** | Guarda `metricas.json`, `predicciones_prueba.csv`, `brecha_municipios.csv`; ejecuta 5 casos de prueba | CSVs de resultados |
| **[5/5] Análisis** | Genera 3 figuras, `importancia_variables.csv`, persiste modelos `.joblib` | PNG + joblib |

**Al final imprime:**
```
RESULTADO FINAL (random_forest): MAE=0.0224  RMSE=0.0295  R²=0.352
```

---

## 6. Representación de variables

**Unidad de análisis:** municipio (266 de 3 entidades).

| Tipo | Variables |
|---|---|
| Identificación | `cvegeo`, `NOM_MUN`, `nom_ent` |
| Predictoras (29) | tamaño, `grp_*` (20), `diversificacion`, `concentracion_hhi`, `share_micro/mediano/grande` |
| Objetivo | `EstisiOCU` (tasa de ocupación ILMM) |
| Complementarias (no usadas como predictor) | `EstisiPEA`, `EstisiINF`, `PEA`, `OCUPADOS`, `T15ymas` |

**Indicadores derivados clave:**

- **Diversificación (entropía normalizada):** `H = −Σ pᵢ ln(pᵢ) / ln(k)` — cercana a 1
  = economía variada; cercana a 0 = especializada.
- **Concentración (HHI):** `Σ pᵢ²` — mayor = concentrada en pocas actividades.
- **Participación sectorial:** `grp_X = establecimientos_X / total`.

---

## 7. Resultados y qué significan

### Métricas (conjunto de prueba, 54 municipios)

| Modelo | MAE | RMSE | R² | CV R² (5-fold) |
|---|---|---|---|---|
| Decision Tree | 0.0274 | 0.0363 | 0.019 | 0.049 ± 0.180 |
| **Random Forest** | **0.0224** | **0.0295** | **0.352** | **0.287 ± 0.159** |
| Baseline (media del train) | 0.0293 | 0.0367 | −0.003 | — |

### Qué significan

| Métrica | Lectura en contexto |
|---|---|
| **MAE = 0.0224** | En promedio, la estimación se desvía **2.2 puntos porcentuales** de la tasa de ocupación real. |
| **RMSE = 0.0295** | Penaliza más los errores grandes; 2.95 pp. |
| **R² = 0.352** | El modelo explica el **35% de la varianza** de la tasa de ocupación usando solo estructura económica. El 65% restante depende de factores no capturados (educación, infraestructura, mercado laboral). |
| **CV R² = 0.287 ± 0.159** | La señal es estable entre pliegues (no es suerte de un split). |
| **vs Baseline** | El RF reduce el MAE un **23.6%** (0.0293 → 0.0224) y pasa de R² negativo a 0.352: hay señal real. |

### Decision Tree vs Random Forest

- El **DT (depth=4)** solo emite 12 valores distintos de predicción (entre 0.510 y
  0.613); no puede alcanzar observados extremos como 0.680. Su R² ≈ 0 apenas supera
  al baseline.
- El **RF (300 árboles)** promedia múltiples árboles con bootstrap y subconjuntos de
  variables, reduciendo varianza sin subir tanto el sesgo. Logra R² = 0.352.
- **Lección:** combinar árboles no es cosmético — es la diferencia entre un modelo
  casi inútil y uno con señal útil.

---

## 8. Los 5 casos de prueba

Seleccionados sobre datos reales para evaluar el comportamiento en escenarios distintos:

| # | Municipio | Obs. | Est. | Error | Qué evalúa |
|---|---|---|---|---|---|
| 1 | Miguel Hidalgo, CDMX | 0.598 | 0.575 | 0.023 | Alta diversificación (0.74; 25,332 est.) |
| 2 | Chiconcuac, Méx. | 0.674 | 0.610 | 0.064 | Alta concentración comercial (70.5%) |
| 3 | Almoloya del Río, Méx. | 0.609 | 0.573 | 0.037 | Predominio manufacturero (50.8%) |
| 4 | Sta. María del Oro, Jal. | 0.546 | 0.531 | 0.015 | Baja actividad (solo 57 est.) |
| 5 | Jocotepec, Jal. | 0.576 | 0.569 | 0.007 | Estructura similar a Tala (obs. 0.583) |

**Lectura:**

1. **Diversificada grande** → acierta bien (error 0.023).
2. **Comercio extremo** → mayor error (0.064): la especialización extrema es difícil.
3. **Industrial** → captura el nivel con error moderado (0.037).
4. **Mínima actividad** → sorprendentemente preciso (0.015) incluso con 57 establecimientos.
5. **Réplica de patrón** → Jocotepec y Tala comparten estructura y tasas cercanas;
   el sistema estima correctamente, demostrando capacidad de comparación.

---

## 9. Análisis de brechas municipales

`results/predictions/brecha_municipios.csv` ordena los 266 municipios por
`observado − estimado` con el modelo ganador.

**Estadísticos globales:** media = 0.0009, desviación = 0.0206, rango = [−0.097, +0.108].
16 municipios superan +0.03; 12 caen por debajo de −0.03.

### Mayores brechas positivas (rendimiento superior a lo esperado)

| Municipio | Entidad | Obs. | Est. | Brecha |
|---|---|---|---|---|
| Lagos de Moreno | Jalisco | 0.680 | 0.572 | **+0.108** |
| Tomatlán | Jalisco | 0.639 | 0.569 | +0.071 |
| Cuautitlán | México | 0.671 | 0.606 | +0.065 |
| Chiconcuac | México | 0.674 | 0.610 | +0.064 |

→ **Referentes:** su estructura económica registrada no explica su buena ocupación;
factores externos (encadenamientos, proximidad, instituciones) trabajan a su favor.
Candidatos a estudiar como patrón replicable.

### Mayores brechas negativas (por debajo de lo esperado)

| Municipio | Entidad | Obs. | Est. | Brecha |
|---|---|---|---|---|
| Ameca | Jalisco | 0.430 | 0.527 | **−0.097** |
| San José del Rincón | México | 0.437 | 0.520 | −0.083 |
| San Antonio la Isla | México | 0.529 | 0.584 | −0.055 |

→ **Oportunidades:** tienen más estructura económica de la que su ocupación refleja;
posibles brechas de desarrollo o efectos externos negativos no capturados.

> **Nota:** solo los 54 municipios de prueba tienen brecha estrictamente fuera de
> muestra; para los demás es un diagnóstico descriptivo (el modelo vio sus datos).

---

## 10. Importancia de variables

Ranking del Random Forest (`results/metrics/importancia_variables.csv`):

| # | Variable | Importancia | Interpretación |
|---|---|---|---|
| 1 | `grp_gobierno` | 0.246 | Proxy del papel del Estado / cabeceras municipales |
| 2 | `log_establecimientos` | 0.093 | Tamaño del tejido empresarial |
| 3 | `n_establecimientos` | 0.090 | (misma info que la anterior) |
| 4 | `grp_informacion` | 0.087 | Sector de información/communication |
| 5 | `grp_otros_serv` | 0.040 | Servicios varios |
| ... | | | |
| 10 | `diversificacion` | 0.030 | Diversificación — solo 10mo lugar |
| 26 | `concentracion_hhi` | 0.007 | Concentración — casi nula importancia |

**Hallazgos clave:**

- **Tamaño y gobierno dominan:** `grp_gobierno` + tamaño explican ~43% de la
  importancia. La complejidad municipal y el papel del Estado son los predictores
  más estables.
- **La diversificación importa menos de lo esperado:** ocupa el puesto 10. Una vez
  que se controla tamaño y composición, la entropía aporta poco — matiza la intuición
  de que "más variado = mejor".
- **Asociación, no causalidad:** este ranking mide contribución al modelo, no efecto
  causal. Además, la importancia por impureza favorece variables continuas con muchos
  valores distintos.

---

## 11. Salidas generadas

Cada ejecución de `python main.py` (re)genera los siguientes archivos. Son la
**evidencia concreta** de que el entrenamiento corrió y respaldan las cifras del
`Trabajo_escrito/main.tex`.

### `results/metrics/` — métricas del modelo

**`metricas.json`** — resultado numérico central del proyecto. Contiene la variable
objetivo, el modelo ganador y las métricas de los tres modelos evaluados:

```json
{
  "target": "EstisiOCU",
  "best": "random_forest",
  "models": {
    "decision_tree":  { "MAE": 0.0274, "RMSE": 0.0363, "R2": 0.019, ... },
    "random_forest":  { "MAE": 0.0224, "RMSE": 0.0295, "R2": 0.352, ... },
    "baseline":       { "MAE": 0.0293, "RMSE": 0.0367, "R2": -0.003, ... }
  }
}
```

- **Para qué sirve:** es la fuente de verdad de la tabla de métricas del tex (§5)
  y del README (§7). Si reentrenas, este archivo cambia y hay que actualizar el doc.

**`importancia_variables.csv`** — ranking de las 29 predictoras ordenado por
contribución al Random Forest. Columnas: nombre de variable y valor de importancia
(0 a 1, suman 1.0).

- **Para qué sirve:** respalda el §6 del tex (importancia de variables). Ejemplo:
  `grp_gobierno, 0.246` → esa variable aporta el 24.6% de la decisión del modelo.

### `results/predictions/` — predicciones y brechas

**`predicciones_prueba.csv`** — predicciones sobre los **54 municipios de prueba**
(los que el modelo NO vio durante el entrenamiento). Columnas:

| Columna | Significado |
|---|---|
| `cvegeo` | clave geográfica de 5 dígitos (entidad + municipio) |
| `municipio` | nombre del municipio |
| `observado` | tasa de ocupación real del ILMM |
| `estimado` | tasa de ocupación predicha por el modelo ganador |

- **Para qué sirve:** es la base de las figuras `pred_vs_observado.png` y
  `residuos.png`, y permite verificar el MAE/R² manualmente.

**`casos_prueba.csv`** — los **5 casos de prueba** del comportamiento inteligente.
Columnas: `cvegeo`, `municipio`, `observado`, `estimado`, `error_abs`, `caso` (1–5),
`descripcion`, `detalle`.

- **Para qué sirve:** respalda el cuadro de casos del tex (§7). Cada fila documenta
  un escenario distinto (diversificación, concentración comercial, manufactura,
  baja actividad, réplica de patrón) con su error concreto.

**`brecha_municipios.csv`** — ranking de **brecha** (observado − estimado) para los
266 municipios. Columnas: `cvegeo`, `municipio`, `entidad`, `split`
(entrenamiento/prueba), `observado`, `estimado`, `brecha`.

- **Para qué sirve:** respalda el §7 del tex (brechas). Permite identificar:
  - municipios con **brecha positiva** → rinden mejor de lo esperado (referentes);
  - municipios con **brecha negativa** → quedan por debajo (oportunidades).
- **Ordenado** de mayor a menor brecha: el primero es Lagos de Moreno (+0.108).

### `results/figures/` — visualizaciones

| Archivo | Qué muestra |
|---|---|
| `importancia_variables.png` | Barras horizontales con el ranking de importancia del RF |
| `pred_vs_observado.png` | Dispersión estimado vs observado con diagonal ideal (§7 del tex) |
| `residuos.png` | Histograma + KDE de los residuos (observado − estimado) |

- **Para qué sirven:** se insertan directamente en el `main.tex` con
  `\includegraphics{...}`.

### `modelos/modelos_entrenados/` — modelos serializados

| Archivo | Contenido |
|---|---|
| `decision_tree.joblib` | Árbol de decisión entrenado (depth=4, 12 hojas) |
| `random_forest.joblib` | Bosque de 300 árboles entrenado (modelo ganador) |

- **Para qué sirven:** cargar el modelo **sin reentrenar**:
  ```python
  import joblib
  model = joblib.load("modelos/modelos_entrenados/random_forest.joblib")
  model.predict(X_nuevo)   # predicciones inmediatas
  ```
- **Formato:** binario serializado con `joblib` (extensión `.joblib`). Son la
  evidencia de que el entrenamiento se completó y forman parte de la estructura
  exigida en `instrucciones.md`.

---

## 12. Limitaciones

- **Periodos distintos:** DENUE 05/2026 vs ILMM 2025 T1.
- **Cobertura parcial:** 266 de 2,469 municipios nacionales (solo 3 entidades).
- **Informalidad:** el DENUE no registra toda la actividad económica informal.
- **Correlación ≠ causalidad:** el modelo asocia, no demuestra causas.
- **R² = 0.352:** el 65% de la varianza depende de factores no capturados
  (educación, infraestructura, mercado laboral local).
- **Réplica no garantizada:** copiar la estructura económica no asegura los mismos
  resultados laborales en otro municipio.

---

## Fuentes

- **DENUE 05/2026** — Directorio Estadístico Nacional de Unidades Económicas, INEGI
  (entidades 09 CDMX, 14 Jalisco, 15 Estado de México; 1,687,708 establecimientos)
  https://www.inegi.org.mx/app/mapa/denue/
- **ILMM 2025 T1** — Indicadores Laborales para los Municipios de México, INEGI
  (2,469 municipios; archivo `EAP_ESTIMACIONES_PEA_OCU_INF_2025_T1.xlsx`)
  https://www.inegi.org.mx/
- **SCIAN 2018** — Sistema Clasificador Industrial para América del Norte

## Tecnologías

Python 3.13 · pandas · numpy · scikit-learn · matplotlib · seaborn · openpyxl · joblib
