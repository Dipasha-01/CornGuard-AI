
import streamlit as st
import tensorflow as tf
import numpy as np
from pathlib import Path
from PIL import Image

# ---------------- Project paths ----------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "mobilenetv2_finetuned.keras"

CLASS_NAMES = [
    "Blight",
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy"
]

IMG_SIZE = (224, 224)

# ---------------- Page configuration ----------------
st.set_page_config(
    page_title="Smart Corn Leaf Disease Detection",
    page_icon="🌽",
    layout="wide"
)

# ---------------- Load model ----------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)


# ---------------- Prediction function ----------------
def predict_image(image, model):
    image = image.convert("RGB").resize(IMG_SIZE)
    image_array = np.array(image, dtype=np.float32)

    image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        image_array
    )

    image_batch = np.expand_dims(image_array, axis=0)
    probabilities = model.predict(image_batch, verbose=0)[0]

    index = int(np.argmax(probabilities))

    return CLASS_NAMES[index], float(probabilities[index]), probabilities


# ---------------- User interface ----------------
st.title("🌽 Smart Corn Leaf Disease Detection")

st.write(
    "Upload a corn leaf image to obtain a model prediction "
    "for Blight, Common Rust, Gray Leaf Spot, or Healthy."
)

st.info(
    "Use a clear image of a corn leaf. This research prototype "
    "does not replace expert agricultural diagnosis."
)

uploaded_file = st.file_uploader(
    "Upload a corn leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(2)

        with left:
            st.subheader("Uploaded image")
            st.image(image, use_container_width=True)

        with right:
            st.subheader("Prediction")

            with st.spinner("Analyzing leaf image..."):
                model = load_model()
                predicted_class, confidence, probabilities = predict_image(
                    image, model
                )

            if predicted_class == "Healthy":
                st.success(f"Prediction: {predicted_class}")
            else:
                st.warning(f"Predicted class: {predicted_class}")

            st.metric("Model confidence", f"{confidence:.2%}")

            st.caption(
                "Confidence is the model's estimated probability, "
                "not a guarantee of correctness."
            )

            st.subheader("Class probabilities")

            for name, probability in zip(CLASS_NAMES, probabilities):
                st.write(f"**{name.replace('_', ' ')}** — {probability:.2%}")
                st.progress(float(probability))

    except Exception as error:
        st.error(f"Unable to process this image: {error}")

st.divider()
st.caption(
    "Smart Corn Leaf Disease Detection | MobileNetV2 | "
    "Four-class image classification"
)