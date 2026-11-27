"""Vinos reales del conjunto de prueba (v3) que el modelo clasifica con buena confianza.

Los usan la app web (botones de ejemplo), el endpoint GET /examples y las pruebas.
"""

EXAMPLES = [
    {"name": "Tinto · calidad baja", "real": "baja", "features": {
        "fixed_acidity": 8.7, "volatile_acidity": 0.69, "citric_acid": 0.0, "residual_sugar": 3.2, "chlorides": 0.084,
        "free_sulfur_dioxide": 13, "total_sulfur_dioxide": 33, "density": 0.9992, "ph": 3.36, "sulphates": 0.45,
        "alcohol": 9.4, "wine_type": "red"}},
    {"name": "Tinto · calidad alta", "real": "alta", "features": {
        "fixed_acidity": 7.2, "volatile_acidity": 0.38, "citric_acid": 0.31, "residual_sugar": 2.0, "chlorides": 0.056,
        "free_sulfur_dioxide": 15, "total_sulfur_dioxide": 29, "density": 0.99472, "ph": 3.23, "sulphates": 0.76,
        "alcohol": 11.3, "wine_type": "red"}},
    {"name": "Blanco · calidad baja", "real": "baja", "features": {
        "fixed_acidity": 7.7, "volatile_acidity": 0.35, "citric_acid": 0.46, "residual_sugar": 11.8, "chlorides": 0.088,
        "free_sulfur_dioxide": 61, "total_sulfur_dioxide": 183, "density": 0.99786, "ph": 2.86, "sulphates": 0.47,
        "alcohol": 9.0, "wine_type": "white"}},
    {"name": "Blanco · calidad media", "real": "media", "features": {
        "fixed_acidity": 6.8, "volatile_acidity": 0.18, "citric_acid": 0.24, "residual_sugar": 9.8, "chlorides": 0.058,
        "free_sulfur_dioxide": 64, "total_sulfur_dioxide": 188, "density": 0.9952, "ph": 3.13, "sulphates": 0.51,
        "alcohol": 10.6, "wine_type": "white"}},
    {"name": "Blanco · calidad alta", "real": "alta", "features": {
        "fixed_acidity": 6.5, "volatile_acidity": 0.33, "citric_acid": 0.3, "residual_sugar": 3.8, "chlorides": 0.036,
        "free_sulfur_dioxide": 34, "total_sulfur_dioxide": 88, "density": 0.99028, "ph": 3.25, "sulphates": 0.63,
        "alcohol": 12.5, "wine_type": "white"}},
]
