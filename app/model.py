from pathlib import Path
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "mobilenetv2_final_75.keras"

def load_model():
    return tf.keras.models.load_model(MODEL_PATH)
