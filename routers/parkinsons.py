from fastapi import APIRouter
import pickle
import numpy as np
from schemas import ParkinsonsInput

router = APIRouter(
    prefix="/parkinsons",
    tags=["Parkinsons Disease"]
)

# Load model
model = pickle.load(open("models/parkinsons_model.sav", "rb"))

@router.post("/predict")
def predict_parkinsons(data: ParkinsonsInput):
    input_data = np.array([[
        data.fo, data.fhi, data.flo,
        data.Jitter_percent, data.Jitter_Abs,
        data.RAP, data.PPQ, data.DDP,
        data.Shimmer, data.Shimmer_dB,
        data.APQ3, data.APQ5, data.APQ,
        data.DDA, data.NHR, data.HNR,
        data.RPDE, data.DFA,
        data.spread1, data.spread2,
        data.D2, data.PPE
    ]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        result = "Parkinson’s Disease Detected"
    else:
        result = "No Parkinson’s Disease"

    return {"prediction": result}
