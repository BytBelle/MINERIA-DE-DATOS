from typing import Literal

from pydantic import BaseModel, Field


class WineFeatures(BaseModel):
    fixed_acidity: float = Field(..., gt=0, le=20, description="Acidez fija (g/dm³ de ácido tartárico)")
    volatile_acidity: float = Field(..., gt=0, le=2, description="Acidez volátil (g/dm³ de ácido acético)")
    citric_acid: float = Field(..., ge=0, le=2, description="Ácido cítrico (g/dm³)")
    residual_sugar: float = Field(..., ge=0, le=100, description="Azúcar residual (g/dm³)")
    chlorides: float = Field(..., gt=0, le=1, description="Cloruros (g/dm³ de cloruro de sodio)")
    free_sulfur_dioxide: float = Field(..., ge=0, le=400, description="Dióxido de azufre libre (mg/dm³)")
    total_sulfur_dioxide: float = Field(..., ge=0, le=600, description="Dióxido de azufre total (mg/dm³)")
    density: float = Field(..., gt=0.9, le=1.1, description="Densidad (g/cm³)")
    ph: float = Field(..., ge=2, le=5, description="pH")
    sulphates: float = Field(..., gt=0, le=3, description="Sulfatos (g/dm³ de sulfato de potasio)")
    alcohol: float = Field(..., ge=5, le=20, description="Grado alcohólico (% vol.)")
    wine_type: Literal["red", "white"] = Field(..., description="Tipo de vino: red (tinto) o white (blanco)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "fixed_acidity": 6.5, "volatile_acidity": 0.33, "citric_acid": 0.3, "residual_sugar": 3.8,
                    "chlorides": 0.036, "free_sulfur_dioxide": 34, "total_sulfur_dioxide": 88, "density": 0.99028,
                    "ph": 3.25, "sulphates": 0.63, "alcohol": 12.5, "wine_type": "white",
                }
            ]
        }
    }


class Prediction(BaseModel):
    quality_class: Literal["baja", "media", "alta"]
    probabilities: dict[str, float]
    model_version: str


class BatchRequest(BaseModel):
    items: list[WineFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


class Health(BaseModel):
    status: str
    model_loaded: bool
