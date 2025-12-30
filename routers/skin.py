from fastapi import APIRouter, UploadFile, File
from PIL import Image
import tensorflow as tf
import numpy as np
import io

router = APIRouter(
    prefix="/skin",
    tags=["Skin Disease"]
)

# Load CNN model
model = tf.keras.models.load_model(
    "models/skin_disease_prediction_model.h5"
)

# Class labels (MUST match training order)
CLASS_NAMES = [
    "Acne and Rosacea Disease",
    "Atopic Dermatitis Disease",
    "Bacterial Skin Infection (Cellulitis / Impetigo)",
    "Eczema Disease",
    "Hair Loss (Alopecia)",
    "Contact Dermatitis (Poison Ivy)",
    "Psoriasis / Lichen Planus",
    "Benign Skin Tumors (Seborrheic Keratosis)",
    "Fungal Skin Infection (Ringworm / Candidiasis)",
    "Viral Skin Infection (Warts / Molluscum)"
]

@router.post("/predict")
async def predict_skin_disease(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Resize to model input size
    image = image.resize((224, 224))

    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)

    class_index = np.argmax(predictions)
    confidence = float(np.max(predictions))

    return {
        "prediction": CLASS_NAMES[class_index],
        "confidence": round(confidence * 100, 2)
    }
