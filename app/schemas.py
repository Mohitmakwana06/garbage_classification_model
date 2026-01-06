from pydantic import BaseModel

class PredictionResponse(BaseModel):
    predicted_class: int
    confidence: float
