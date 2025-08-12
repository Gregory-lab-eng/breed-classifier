import pathlib
from fastapi import FastAPI, File, UploadFile
from fastai.vision.all import load_learner, PILImage
from io import BytesIO
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pathlib
from PIL import Image
from fastapi.responses import JSONResponse
import logging

logging.basicConfig(level=logging.INFO)

app = FastAPI()
# pathlib.PosixPath = pathlib.WindowsPath
model = load_learner('pet_breed_classifier.pkl')

app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/")
def read_root():
    return FileResponse("index.html")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        fastai_img = PILImage.create(BytesIO(image_bytes))

        # Create a test dataloader with the image
        dl = model.dls.test_dl([fastai_img])
        preds = model.get_preds(dl=dl)
        pred_idx = preds[0].argmax().item()
        pred_label = model.dls.vocab[pred_idx]
        confidence = preds[0][0][pred_idx].item()

        return JSONResponse(content={
            "prediction": str(pred_label),
            "confidence": float(confidence)
        })

    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return JSONResponse(content={
            "error": str(e),
            "prediction": None,
            "confidence": None
        })