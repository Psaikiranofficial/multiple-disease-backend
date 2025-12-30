from fastapi import APIRouter
import pickle
from schemas import HeartInput

router = APIRouter(
    prefix="/heart",
    tags=["Heart Disease"]
)

# Load model
heart_model = pickle.load(
    open("models/heart_disease_model.sav", "rb")
)

@router.post("/predict")
def predict_heart(data: HeartInput):
    input_data = [[
        data.age,
        data.sex,
        data.cp,
        data.trestbps,
        data.chol,
        data.fbs,
        data.restecg,
        data.thalach,
        data.exang,
        data.oldpeak,
        data.slope,
        data.ca,
        data.thal
    ]]

    prediction = heart_model.predict(input_data)[0]

    return {
        "heart_disease": bool(prediction),
        "message": (
            "Heart Disease Detected"
            if prediction == 1
            else "No Heart Disease Detected"
        )
    }
