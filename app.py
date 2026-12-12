import io
import json
import os

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import register_keras_serializable


# Compatibility fix: lets a model saved with a different Keras version load here
@register_keras_serializable(package="Custom")
class CustomDense(Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        super().__init__(*args, **kwargs)


tf.keras.utils.get_custom_objects()["Dense"] = CustomDense

# Change "model.h5" if your model file has a different name
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "plantv49.h5")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")

with open(CLASS_NAMES_PATH) as f:
    class_names = json.load(f)

model = tf.keras.models.load_model(MODEL_PATH)

if model.output_shape[-1] != len(class_names):
    raise ValueError("The model and class_names.json have different class counts")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/predict")
async def predict(request: Request):
    try:
        form = await request.form()
        if not form:
            return {"status": "error", "message": "No form data received"}

        # Use the first uploaded field, whatever the frontend calls it
        uploaded_file = form[list(form.keys())[0]]
        contents = await uploaded_file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB").resize((224, 224))
        img_array = np.expand_dims(np.array(img, dtype=np.float32), axis=0) / 255.0

        predictions = model.predict(img_array)[0]
        top_idx = int(np.argmax(predictions))
        diagnosis = class_names[top_idx].replace("___", " ").replace("_", " ")

        return {
            "status": "success",
            "diagnosis": diagnosis,
            "confidence": float(predictions[top_idx]),
            # General advice: the same text is returned for every class
            "recommendation": "Prune infected foliage, optimize drainage parameters, and check crop progression daily.",
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
