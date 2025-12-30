from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import diabetes, heart, parkinsons, skin

app = FastAPI(title="Multiple Disease Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(diabetes.router)
app.include_router(heart.router)
app.include_router(parkinsons.router)
app.include_router(skin.router)

@app.get("/")
def root():
    return {"message": "Backend is running"}
