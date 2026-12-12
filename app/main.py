import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from pet_classifier.dataset import define_transformations
from pet_classifier.inference import predict
from pet_classifier.model import load_checkpoint
from pet_classifier.train import get_device

# Written by `python -m pet_classifier.export`; the API never talks to MLflow.
MODEL_PATH = Path("models/champion.pt")
MODEL_INFO_PATH = Path("models/champion.json")

ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml["device"] = get_device()
    ml["model"], ml["classes"] = load_checkpoint(MODEL_PATH, ml["device"])
    ml["info"] = json.loads(MODEL_INFO_PATH.read_text())
    _, ml["transform"] = define_transformations()  # (train, test): we need test

    yield

    ml.clear()


app = FastAPI(
    title="Dog & cat classifier",
    description="Predicts the breed of a cat or dog from an image",
    lifespan=lifespan,
)


# /health endpoint also returns what is being served
@app.get("/health")
def health():
    return {"status": "ok", "model": ml["info"]}


@app.post("/predict")
def predict_breed(file: UploadFile):
    try:
        image = Image.open(file.file)
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400, detail="File is not a valid image"
        ) from None

    predictions = predict(
        ml["model"], ml["classes"], image, ml["transform"], ml["device"]
    )

    return {"filename": file.filename, "predictions": predictions}
