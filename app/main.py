from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from pet_classifier.dataset import define_transformations
from pet_classifier.inference import predict
from pet_classifier.model import load_model
from pet_classifier.train import get_device

ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml["device"] = get_device()
    ml["model"], ml["classes"] = load_model("models/best.pt", ml["device"])
    _, ml["transform"] = define_transformations()  # (train, test): we need test

    yield

    ml.clear()


app = FastAPI(
    title="Dog & cat classifier",
    description="Predicts the breed of a cat or dog from an image",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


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
