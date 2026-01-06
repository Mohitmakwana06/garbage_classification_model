from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import tensorflow as tf
from PIL import Image
from io import BytesIO
import logging

from app.model import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="MobileNetV2 Image Prediction API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASS_NAMES = [
    "Cardboard",
    "Glass",
    "Metal",
    "Paper",
    "Plastic",
    "Trash"
]

# Load model on startup
model = None

@app.on_event("startup")
async def startup_event():
    global model
    try:
        model = load_model()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise

@app.get("/")
def health():
    return {"status": "API running", "model": "loaded" if model else "not loaded"}

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    try:
        # Validate file type
        if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
            raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, or WebP)")

        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        # 1. Read image
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Empty file")
        
        image = Image.open(BytesIO(contents)).convert("RGB")

        # 2. Resize to MobileNetV2 expected size
        image = image.resize((224, 224))

        # 3. Convert to numpy
        img_array = np.array(image).astype("float32")

        # 4. Preprocess (VERY important)
        img_array = preprocess_input(img_array)

        # 5. Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        # 6. Predict
        predictions = model.predict(img_array, verbose=0)

        # 7. Extract result
        predicted_class = int(np.argmax(predictions, axis=1)[0])
        confidence = float(np.max(predictions))
        label = CLASS_NAMES[predicted_class]

        return {
            "predicted_class": predicted_class,
            "predicted_label": label,
            "confidence": confidence
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
