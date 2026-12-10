
import tensorflow as tf
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "mobilenetv2_finetuned.keras"

CLASS_NAMES = [
    "Blight",
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy"
]

IMG_SIZE = (224, 224)


def load_prediction_model():
    """Load the trained model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return tf.keras.models.load_model(MODEL_PATH)


def predict_leaf(image_path, model):
    """Predict the class and confidence for a corn leaf image."""
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load and resize the image
    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMG_SIZE,
        color_mode="rgb"
    )

    image_array = tf.keras.utils.img_to_array(image)

    # Apply the same preprocessing used during training
    image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        image_array
    )

    image_batch = np.expand_dims(image_array, axis=0)

    # Get model predictions
    probabilities = model.predict(image_batch, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))

    return {
        "class": CLASS_NAMES[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            name: float(probabilities[i])
            for i, name in enumerate(CLASS_NAMES)
        }
    }


if __name__ == "__main__":
    model = load_prediction_model()

    # Use a test image to verify the prediction pipeline
    test_image = (
        PROJECT_DIR / "splits" / "test" / "Blight"
    )

    image_files = sorted(
        p for p in test_image.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if not image_files:
        raise FileNotFoundError(
            f"No supported images found in {test_image}"
        )

    result = predict_leaf(image_files[0], model)

    print("\n========== CORN LEAF PREDICTION ==========")
    print(f"Image: {image_files[0].name}")
    print(f"Predicted class: {result['class']}")
    print(f"Confidence: {result['confidence']:.2%}")

    print("\nClass probabilities:")
    for name, probability in result["probabilities"].items():
        print(f"{name}: {probability:.2%}")