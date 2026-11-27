# Despliegue mínimo de un modelo con FastAPI

**Curso:** Minería de Datos — Ingeniería de Sistemas

Proyecto mínimo y **reproducible** que entrena un clasificador (Random Forest sobre el dataset
**Wine Quality** de UCI) y lo expone como API REST con [FastAPI](https://fastapi.tiangolo.com/es/),
documentada con **Swagger UI** y **Scalar**.

El modelo recibe 11 propiedades fisicoquímicas de un vino (acidez, azúcar, alcohol, sulfatos…) y su tipo
(tinto o blanco) y devuelve su **calidad: baja, media o alta**, con la probabilidad de cada clase.

## Los datos

- **Fuente:** UCI Machine Learning Repository, *Wine Quality* (Cortez et al., 2009): vinos *vinho verde* de Portugal.
- **6 497 vinos** (1 599 tintos + 4 898 blancos), 11 variables numéricas y la nota de catadores (3–9).
- **Retos reales:** 18 % de filas duplicadas, clases desbalanceadas, valores atípicos y una etiqueta subjetiva.
- **Variable objetivo:** la nota se agrupa en `baja` (≤ 5), `media` (6) y `alta` (≥ 7). Con las 7 notas originales las
  clases extremas casi no tienen ejemplos (la nota 9 aparece 5 veces).

| Versión | Archivo | Filas | Qué cambia |
|---------|---------|------:|------------|
| v1 | `data/raw/wine_v1.csv` | 6 497 | Crudo: tinto + blanco, nota 3–9 |
| v2 | `data/processed/wine_v2.csv` | 5 320 | Sin filas duplicadas |
| v3 | `data/processed/wine_v3.csv` | 5 320 | Nota agrupada en `quality_label` (baja/media/alta) → **la que se usa para entrenar** |

## Estructura

```
.
├── app/
│   ├── main.py            # API FastAPI (endpoints, Swagger, Scalar)
│   ├── schemas.py         # Modelos Pydantic (validación de entrada/salida)
│   ├── examples.py        # Vinos reales de ejemplo (app web, /examples y pruebas)
│   └── static/index.html  # Aplicación web
├── src/
│   ├── features.py        # Variables, clases y preprocesamiento (una sola definición)
│   ├── make_dataset.py    # Genera las versiones v1, v2 y v3 a partir de los CSV originales
│   ├── data_version.py    # Versionado de datos (registro + hash SHA-256)
│   ├── train.py           # Entrena y guarda modelo + metadatos
│   └── analysis.py        # EDA + comparación de modelos (CV) + efecto de los duplicados
├── data/
│   ├── raw/source/        # CSV originales de UCI (tinto y blanco), sin modificar
│   ├── raw/wine_v1.csv
│   ├── processed/wine_v2.csv, wine_v3.csv
│   └── data_versions.json # Registro de versiones (hash, filas, descripción)
├── models/
│   ├── model.joblib       # Modelo entrenado (se regenera, no se versiona en git)
│   └── metadata.json      # Versión del modelo, versión/hash de datos, métricas, entorno
├── reports/analysis.json  # Resultados del análisis
├── client/consume_api.py       # Cliente que consume NUESTRA API
├── client/consume_external.py  # Cliente que consume APIs externas (GBIF, Wikipedia)
├── docs/CRISP-DM.md       # Mapa de las 6 fases de CRISP-DM
├── docs/GUION_EXPOSICION.md  # Guion y demo para la exposición
├── Presentacion_API_FastAPI.pptx  # Presentación final (CRISP-DM + replicabilidad)
├── tests/                 # Pruebas automáticas (datos, API, análisis, clientes)
├── requirements.txt       # Dependencias con versiones fijas
├── run.bat                # Arranque en un clic (Windows)
├── Dockerfile
└── README.md
```

## Requisitos

- Python 3.11+ (probado con 3.13)
- (Opcional) Docker

## Ejecución rápida (Windows, un clic)

Doble clic en **`run.bat`**: crea el entorno, instala dependencias, verifica los datos,
entrena el modelo, genera el análisis y abre la app en el navegador.

## Instalación y ejecución paso a paso

```bash
# 1. Crear y activar entorno virtual
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

# 2. Instalar dependencias exactas
pip install -r requirements.txt

# 3. (Opcional) Regenerar los datos versionados — produce los mismos hashes
python -m src.make_dataset

# 4. Verificar integridad de los datos
python -m src.data_version verify

# 5. Entrenar el modelo con una versión concreta de los datos (v3 = lista para modelar)
python -m src.train --data-version v3

# 6. (Opcional) Análisis: EDA, atípicos, comparación de 6 modelos, ajuste de hiperparámetros, efecto de los duplicados
#    (el ajuste con GridSearchCV tarda unos minutos; --no-tune lo omite)
python -m src.analysis --data-version v3

# 7. Levantar la API
uvicorn app.main:app --reload
```

Abrir en el navegador:

| URL | Qué es |
|-----|--------|
| http://127.0.0.1:8000/app | **Aplicación web** (sliders, predicción visual, GBIF + Wikipedia, trazabilidad, análisis) |
| http://127.0.0.1:8000/docs | **Swagger UI** (probar endpoints con "Try it out") |
| http://127.0.0.1:8000/scalar | **Scalar** API Reference |
| http://127.0.0.1:8000/redoc | ReDoc |
| http://127.0.0.1:8000/openapi.json | Esquema OpenAPI |

## Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/app` | Aplicación web (interfaz gráfica) |
| GET | `/wine-type/{red\|white}` | Consume GBIF (uva *Vitis vinifera*) y Wikipedia (tipo de vino) |
| GET | `/examples` | Vinos reales del conjunto de prueba para probar `/predict` |
| GET | `/health` | Estado del servicio y si el modelo está cargado |
| GET | `/model/info` | Versión del modelo, versión y hash de los datos, métricas, entorno |
| GET | `/analysis` | EDA, comparación de modelos, matriz de confusión |
| POST | `/predict` | Predice la calidad de un vino |
| POST | `/predict/batch` | Predice varios vinos (máx. 1000) |

Ejemplo:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"fixed_acidity": 6.5, "volatile_acidity": 0.33, "citric_acid": 0.3, "residual_sugar": 3.8,
       "chlorides": 0.036, "free_sulfur_dioxide": 34, "total_sulfur_dioxide": 88, "density": 0.99028,
       "ph": 3.25, "sulphates": 0.63, "alcohol": 12.5, "wine_type": "white"}'
```

Respuesta (la versión del modelo cambia con cada entrenamiento):

```json
{
  "quality_class": "alta",
  "probabilities": {"baja": 0.0, "media": 0.16, "alta": 0.84},
  "model_version": "rf-v3-2026..."
}
```

Si se envían valores inválidos (p. ej. alcohol negativo o un tipo de vino distinto de `red`/`white`) la API responde `422` con el detalle del error.

## Resultados

| | |
|---|---|
| Accuracy en test (1 064 vinos) | **0,644** |
| F1 macro en test | **0,622** |
| Línea base (siempre "media") | 0,437 |
| Validación cruzada 5 folds | Random Forest 61,9 % ± 1,2 (mejor de 6 algoritmos) |
| Mismo modelo con v1 (duplicados) | 72,8 % → **inflado** por fuga de datos entre train y test |

Un 64 % no es espectacular y es lo esperable: la nota es subjetiva y las clases se solapan (la clase *alta* es la más difícil, F1 0,52).
Lo importante es que el resultado es honesto y claramente mejor que la línea base.

## Análisis de minería de datos

`python -m src.analysis --data-version v3` (lo ejecuta `run.bat`) genera `reports/analysis.json`:

- **EDA:** distribución de clases, perfil (media ± desviación) por clase y correlación de cada variable con la nota (el alcohol es la que más se asocia).
- **Valores atípicos (se detectan, no se tratan):** regla de Tukey (1,5 × IQR) por variable y por clase de calidad, con **boxplots** en la app.
  Entre 0,02 % (alcohol) y 5,7 % (acidez fija) de los vinos son atípicos según la variable; el azúcar llega a 65,8 g/dm³. Las filas **no se eliminan
  ni se modifican**: tratarlos (recortar, transformar o eliminar) sería la versión **v4** de los datos.
- **Ajuste de hiperparámetros:** `GridSearchCV` del Random Forest (36 combinaciones × 5 folds, optimizando F1 macro) usando **solo el conjunto de
  entrenamiento**; el test se usa únicamente al final para comparar. La mejora en validación cruzada (60,0 → 61,1 %) **no se confirma en el test**
  (64,4 → 63,3 %, dentro del ruido de 1 064 vinos), así que el modelo desplegado conserva los parámetros por defecto.
- **Efecto de los duplicados:** mismo modelo y semilla con v1 y v2.
- **Comparación de 6 algoritmos** (regresión logística, KNN, SVM, árbol, Random Forest, Gradient Boosting) con
  validación cruzada estratificada de 5 folds y semilla fija, contra la línea base.
- **Random Forest:** matriz de confusión, precisión/recall/F1 por clase e importancia de variables.

Se ve en la sección 5 de la app (`/app`) y se expone en `GET /analysis`.

## Consumo de la API (cliente)

`client/consume_api.py` es un cliente en Python (con `httpx`) que **consume** la API ya levantada:
`GET /health`, `GET /model/info`, `POST /predict`, `POST /predict/batch` con vinos reales del dataset
y una petición inválida que devuelve `422`. Para APIs de terceros ver la sección siguiente.

```bash
# Terminal 1
uvicorn app.main:app
# Terminal 2
python -m client.consume_api
```

En Windows, `consumir_api.bat` hace lo mismo (la API debe estar corriendo, por ejemplo con `run.bat`).
También se puede consumir con `curl` o desde Swagger UI / Scalar.

### Consumo de APIs externas

`client/consume_external.py` combina **nuestra API** con dos **APIs públicas, gratuitas y sin clave**:
por cada vino, la API local predice la calidad y luego se consulta

- **GBIF** (`api.gbif.org/v1/species/match`): taxonomía oficial de la uva *Vitis vinifera* (familia Vitaceae, orden Vitales).
- **Wikipedia** (`en.wikipedia.org/api/rest_v1/page/summary`): artículo del tipo de vino (*Red wine* / *White wine*).

```bash
python -m client.consume_external                  # API local + GBIF + Wikipedia (requiere internet)
python -m client.consume_external --wine-type red  # solo las APIs externas
```

Wikimedia exige que el cliente se identifique con un contacto: define tu correo antes de ejecutar
(`set API_CONTACT_EMAIL=tu_correo@dominio.com` en Windows). Si Wikipedia responde 403 en el endpoint REST,
el cliente prueba automáticamente la API alternativa de MediaWiki.

Si no hay internet o una API externa falla, el cliente informa el error sin detenerse. Las pruebas
(`tests/test_external_api.py`) simulan las respuestas externas con `httpx.MockTransport`, así que
`pytest` no necesita internet.

## Metodología CRISP-DM

El proyecto sigue las 6 fases de CRISP-DM; el detalle fase por fase, con los archivos de cada una,
está en [`docs/CRISP-DM.md`](docs/CRISP-DM.md). Resumen: negocio → datos (`make_dataset.py`, `analysis.py`) →
preparación (`data_version.py`, v1→v2→v3) → modelado (`train.py`) → evaluación (`metadata.json`, pytest) →
despliegue (`app/`, Docker, `client/`).

## Sistema libre

Todo el stack es software libre / de código abierto (Python, FastAPI, scikit-learn, pandas, Docker, etc.).

## Reproducibilidad

1. **`requirements.txt` con versiones fijas** (`==`): todos instalan exactamente las mismas librerías.
2. **Semilla fija** (`random_state=42`) en la partición train/test, en el Random Forest y en la validación cruzada.
3. **Versionado de datos**: cada versión del dataset se registra en `data/data_versions.json`
   con su hash SHA-256. `src/train.py` **se niega a entrenar** si el archivo cambió respecto a
   su hash registrado: los datos nunca se modifican "en silencio", se crea una versión nueva.
4. **Trazabilidad modelo ↔ datos**: `models/metadata.json` (y `GET /model/info`) guarda qué
   versión y hash de datos se usó, hiperparámetros, métricas y versiones de Python/librerías.
5. **Docker**: la imagen fija también el sistema operativo y la versión de Python.

### Versionado de datos

```bash
python -m src.data_version list      # lista versiones (* = latest)
python -m src.data_version verify    # comprueba que ningún archivo fue alterado
```

Para añadir una versión nueva (p. ej. `v4`, con los atípicos que ya detecta `src/analysis.py` tratados): generar el CSV en `data/processed/` y registrarlo:

```python
from pathlib import Path
from src.data_version import register
register("v4", Path("data/processed/wine_v4.csv"), "Descripción del cambio")
```

Luego `python -m src.train --data-version v4`.

> **Alternativa profesional: DVC.** Para datasets grandes se usa [DVC](https://dvc.org/),
> que aplica la misma idea (hash del archivo + puntero versionado en git) pero guarda los datos
> en un almacenamiento remoto:
> ```bash
> pip install dvc
> git init && dvc init
> dvc add data/raw/wine_v1.csv        # crea wine_v1.csv.dvc con el hash
> git add data/raw/wine_v1.csv.dvc .gitignore && git commit -m "datos v1"
> ```

## Pruebas

```bash
pytest -q
```

## Docker

```bash
docker build -t wine-api .
docker run -p 8000:8000 wine-api
```

La imagen verifica los datos y entrena el modelo durante el build, así que el contenedor
arranca listo para servir predicciones en http://localhost:8000/docs.

## Créditos

Dataset: P. Cortez, A. Cerdeira, F. Almeida, T. Matos y J. Reis. *Modeling wine preferences by data mining from
physicochemical properties.* Decision Support Systems, 47(4):547-553, 2009 (UCI, licencia CC BY 4.0).
