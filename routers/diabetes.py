import pickle
import numpy as np
from fastapi import APIRouter
from schemas import DiabetesInput

# Create router
router = APIRouter(
    prefix="/diabetes",
    tags=["Diabetes"]
)

# Load the trained model
diabetes_model = pickle.load(
    open("models/diabetes_model.sav", "rb")
)

@router.post("/predict")
def predict_diabetes(data: DiabetesInput):
    input_data = np.array([[
        data.Pregnancies,
        data.Glucose,
        data.BloodPressure,
        data.SkinThickness,
        data.Insulin,
        data.BMI,
        data.DiabetesPedigreeFunction,
        data.Age
    ]])

    prediction = diabetes_model.predict(input_data)

    if prediction[0] == 1:
        result = "Diabetic"
    else:
        result = "Not Diabetic"

    return {
        "prediction": result
    }
