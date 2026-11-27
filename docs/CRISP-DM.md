# Metodología CRISP-DM aplicada al proyecto

| # | Fase | Qué se hizo | Dónde está |
|---|------|-------------|------------|
| 1 | Entendimiento del negocio | Objetivo: recibir las propiedades fisicoquímicas de un vino (y si es tinto o blanco) y devolver su **clase de calidad** (baja / media / alta) con la probabilidad de cada clase, como servicio consumible por otras aplicaciones (p. ej. un control de calidad previo a la cata). Éxito: superar claramente la línea base (siempre predecir la clase más frecuente, 43,7 %), con una API funcional, documentada y reproducible. | `README.md`, `app/main.py` |
| 2 | Entendimiento de los datos | Dataset Wine Quality (UCI): vinos *vinho verde* de Portugal, 1 599 tintos + 4 898 blancos = **6 497 filas**, 11 variables fisicoquímicas numéricas y una nota de catadores de 3 a 9. Sin valores nulos, pero con **1 177 filas duplicadas (18 %)**, clases muy desbalanceadas (la nota 9 aparece 5 veces) y valores atípicos (azúcar de hasta 65,8 g/dm³). El análisis exploratorio (perfil por clase, correlación con la nota, **detección de atípicos con la regla 1,5 × IQR y boxplots por clase**) está en `src/analysis.py`: entre 0,02 % y 5,7 % de los vinos son atípicos según la variable. Se **detectan pero no se tratan** (el tratamiento sería la v4). | `src/make_dataset.py`, `data/raw/source/`, `data/raw/wine_v1.csv` |
| 3 | Preparación de los datos | **v1** crudo (6 497) → **v2** sin duplicados (5 320) → **v3** listo para modelar: la nota 3–9 se agrupa en `quality_label` (baja ≤ 5, media = 6, alta ≥ 7) porque con 7 clases las extremas casi no tienen ejemplos (F1 macro ≈ 0,27). El tipo de vino se codifica con one-hot dentro del modelo. Cada versión se registra con hash SHA-256 y no puede alterarse en silencio. | `src/features.py`, `src/data_version.py`, `data/processed/`, `data/data_versions.json` |
| 4 | Modelado | `RandomForestClassifier` (100 árboles) dentro de un `Pipeline` con el preprocesamiento, partición 80/20 estratificada, `random_state=42`. Se comparan además 6 algoritmos con validación cruzada de 5 folds y se ajustan los hiperparámetros del Random Forest con `GridSearchCV` (36 combinaciones, solo sobre el entrenamiento). | `src/train.py`, `src/analysis.py` |
| 5 | Evaluación | Accuracy 0,6438 y F1 macro 0,6217 en 1 064 vinos de prueba (línea base 0,437). Validación cruzada: Random Forest 61,9 % ± 1,2 frente a 53–61 % de los otros modelos. **Hallazgo:** con duplicados (v1) el mismo modelo "mejora" a 72,8 %: es fuga de datos, porque un vino repetido cae en train y en test; por eso se entrena con v2/v3. Matriz de confusión: la clase *alta* es la más difícil (F1 0,52). **Ajuste de hiperparámetros:** gana 1,1 pts en validación cruzada (60,0 → 61,1 %) pero en el test baja de 64,4 a 63,3 %: la mejora no se confirma, por lo que se conserva el modelo por defecto. Además, 33 pruebas automáticas (datos, atípicos, ajuste, API y consumo de APIs). | `models/metadata.json`, `reports/analysis.json`, `tests/` |
| 6 | Despliegue | API REST con FastAPI, aplicación web en `/app` (Swagger, Scalar y ReDoc como documentación), contenedor Docker y clientes que consumen la API propia y APIs externas (GBIF para la uva *Vitis vinifera* y Wikipedia para el tipo de vino). | `app/`, `Dockerfile`, `client/` |

CRISP-DM es un ciclo: si la evaluación no cumple el objetivo, se vuelve a las fases 2–4 y se registra una nueva versión de datos (v4) en lugar de modificar una existente. Siguientes iteraciones posibles: **tratar los atípicos ya detectados (v4)** y comparar el modelo antes/después, o probar otros umbrales para agrupar la nota.

## Limitaciones (para decirlas con honestidad)

- La nota proviene de catadores y es subjetiva: dos vinos con las mismas propiedades pueden tener notas distintas; por eso el techo del accuracy ronda el 65 %.
- El modelo solo conoce vinos *vinho verde* portugueses; no generaliza a otros vinos.
- La clase *alta* (19 % de los vinos) se confunde con *media*: conviene mirar el F1 por clase y no solo el accuracy.

## Sistema libre

Todo el software usado es libre / de código abierto: Python, FastAPI, Uvicorn, Pydantic, scikit-learn, pandas, NumPy, joblib, httpx, pytest, Scalar y Docker (motor). Las APIs externas consumidas (GBIF y Wikipedia) son públicas y gratuitas. El dataset es de UCI (CC BY 4.0).
