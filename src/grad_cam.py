
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "mobilenetv2_finetuned.keras"
TEST_DIR = PROJECT_DIR / "splits" / "test"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "grad_cam"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
CLASS_NAMES = ["Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"]

# Load the fine-tuned model
model = tf.keras.models.load_model(MODEL_PATH)

# Find the MobileNetV2 backbone
base_model = next(
    layer for layer in model.layers
    if isinstance(layer, tf.keras.Model)
    and "mobilenetv2" in layer.name.lower()
)

# Extract the final convolutional feature maps
feature_extractor = tf.keras.Model(
    inputs=base_model.inputs,
    outputs=base_model.get_layer("out_relu").output
)

# Reuse the trained classification head
global_pool = model.get_layer("global_average_pooling")
dropout = model.get_layer("dropout")
classifier = model.get_layer("predictions")


def make_gradcam(image_batch):
    with tf.GradientTape() as tape:
        # Calculate feature maps while recording operations
        conv_outputs = feature_extractor(image_batch, training=False)
        tape.watch(conv_outputs)

        # Pass features through the original classification head
        x = global_pool(conv_outputs)
        x = dropout(x, training=False)
        predictions = classifier(x)

        # Explain the predicted class
        class_index = tf.argmax(predictions[0])
        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)

    if gradients is None:
        raise RuntimeError(
            "Gradients could not be calculated. Check the model connections."
        )

    # Weight feature maps by their average gradients
    weights = tf.reduce_mean(gradients, axis=(1, 2))

    heatmap = tf.reduce_sum(
        conv_outputs[0] * weights[0], axis=-1
    )

    # Keep positive contributions and normalize
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy(), predictions.numpy()[0]


# Select one test image from each class
selected_images = []

for class_name in CLASS_NAMES:
    class_dir = TEST_DIR / class_name

    if not class_dir.exists():
        print(f"Warning: test folder not found: {class_dir}")
        continue

    images = sorted(
        p for p in class_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if images:
        selected_images.append((class_name, images[0]))
    else:
        print(f"Warning: no supported images found in {class_dir}")


if not selected_images:
    raise FileNotFoundError(f"No test images found in {TEST_DIR}")


# Generate and save Grad-CAM visualizations
for actual_class, image_path in selected_images:
    image = tf.keras.utils.load_img(
        image_path, target_size=IMG_SIZE
    )
    image_array = tf.keras.utils.img_to_array(image)

    input_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        image_array.copy()
    )
    image_batch = np.expand_dims(input_array, axis=0)

    heatmap, predictions = make_gradcam(image_batch)

    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index])

    # Resize heatmap to the original image dimensions
    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis], IMG_SIZE
    ).numpy().squeeze()

    # Plot original image, heatmap, and overlay
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title(f"Original\nActual: {actual_class}")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap_resized, cmap="jet", vmin=0, vmax=1)
    plt.title("Grad-CAM heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image)
    plt.imshow(
        heatmap_resized, cmap="jet", alpha=0.4, vmin=0, vmax=1
    )
    plt.title(
        f"Prediction: {predicted_class}\nConfidence: {confidence:.1%}"
    )
    plt.axis("off")

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{actual_class}_gradcam.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(
        f"Actual: {actual_class} | "
        f"Predicted: {predicted_class} | "
        f"Confidence: {confidence:.2%}"
    )
    print(f"Saved: {output_path}")

print("\nGrad-CAM generation completed.")
print(f"Visualizations saved in: {OUTPUT_DIR}")