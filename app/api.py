
from pathlib import Path
from io import BytesIO
import base64

import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from matplotlib import colormaps
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "mobilenetv2_finetuned.keras"

IMG_SIZE = (224, 224)
CLASS_NAMES = ["Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"]

DISPLAY_NAMES = {
    "Blight": "Blight",
    "Common_Rust": "Common Rust",
    "Gray_Leaf_Spot": "Gray Leaf Spot",
    "Healthy": "Healthy",
}

DESCRIPTIONS = {
    "Blight": "The model detected patterns associated with corn leaf blight.",
    "Common_Rust": "The model detected patterns associated with common rust.",
    "Gray_Leaf_Spot": "The model detected patterns associated with gray leaf spot.",
    "Healthy": "The model detected patterns consistent with a healthy corn leaf.",
}

RECOMMENDATIONS = {
    "Blight": (
        "Inspect the plant and surrounding leaves. Consult a local agricultural "
        "expert for confirmation and suitable management advice."
    ),
    "Common_Rust": (
        "Inspect other leaves for similar symptoms and seek local agricultural "
        "advice if symptoms are present."
    ),
    "Gray_Leaf_Spot": (
        "Inspect the plant for additional symptoms and consult a local "
        "agricultural expert to confirm the result."
    ),
    "Healthy": (
        "No disease pattern was detected by the model. Continue regular crop "
        "monitoring because a prediction cannot guarantee the plant is disease-free."
    ),
}


# --------------------------------------------------
# Load model and prepare Grad-CAM
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

base_model = next(
    layer for layer in model.layers
    if isinstance(layer, tf.keras.Model)
    and "mobilenetv2" in layer.name.lower()
)

feature_extractor = tf.keras.Model(
    inputs=base_model.inputs,
    outputs=base_model.get_layer("out_relu").output,
)

global_pool = model.get_layer("global_average_pooling")
dropout = model.get_layer("dropout")
classifier = model.get_layer("predictions")


def predict_and_make_gradcam(image):
    """Return class probabilities and a Grad-CAM overlay."""

    image = image.convert("RGB").resize(IMG_SIZE)
    image_array = np.asarray(image, dtype=np.float32)

    input_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        image_array.copy()
    )
    image_batch = np.expand_dims(input_array, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs = feature_extractor(image_batch, training=False)
        tape.watch(conv_outputs)

        features = global_pool(conv_outputs)
        features = dropout(features, training=False)
        predictions = classifier(features)

        class_index = tf.argmax(predictions[0])
        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)

    if gradients is None:
        raise RuntimeError("Grad-CAM gradients could not be calculated.")

    weights = tf.reduce_mean(gradients, axis=(1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * weights[0], axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    probabilities = predictions.numpy()[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_index]

    # Create a colored heatmap and overlay it on the uploaded image.
    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis], IMG_SIZE
    ).numpy().squeeze()

    heatmap_rgb = colormaps["jet"](
        Normalize(vmin=0, vmax=1)(heatmap_resized)
    )[..., :3]

    original_rgb = np.asarray(image, dtype=np.float32) / 255.0
    overlay = np.clip(
        0.6 * original_rgb + 0.4 * heatmap_rgb, 0, 1
    )

    # Encode the overlay as a PNG data URL for the HTML page.
    overlay_image = Image.fromarray(
        (overlay * 255).astype(np.uint8)
    )
    buffer = BytesIO()
    overlay_image.save(buffer, format="PNG")

    gradcam_data_url = (
        "data:image/png;base64,"
        + base64.b64encode(buffer.getvalue()).decode("utf-8")
    )

    return {
        "class_name": predicted_class,
        "confidence": round(float(probabilities[predicted_index]) * 100, 2),
        "probabilities": {
            DISPLAY_NAMES[name]: round(float(prob) * 100, 2)
            for name, prob in zip(CLASS_NAMES, probabilities)
        },
        "gradcam": gradcam_data_url,
    }


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(title="CornGuard AI API")

# Useful while testing a separately opened local HTML file.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in {
        "image/jpeg", "image/png", "image/jpg"
    }:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPG or PNG image.",
        )

    contents = await file.read()

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 10 MB.",
        )

    try:
        image = Image.open(BytesIO(contents)).convert("RGB")
        result = predict_and_make_gradcam(image)

        disease = result["class_name"]

        return JSONResponse({
            "disease": DISPLAY_NAMES[disease],
            "class_name": disease,
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "description": DESCRIPTIONS[disease],
            "recommendation": RECOMMENDATIONS[disease],
            "gradcam": result["gradcam"],
        })

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not analyze image: {error}",
        ) from error