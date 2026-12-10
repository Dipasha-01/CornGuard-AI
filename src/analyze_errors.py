
from pathlib import Path
import csv
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
TEST_DIR = PROJECT_DIR / "splits" / "test"
MODEL_PATH = PROJECT_DIR / "models" / "mobilenetv2_best.keras"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Load the saved model
model = tf.keras.models.load_model(MODEL_PATH)

# Load test images without shuffling so predictions and paths stay aligned
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = test_ds.class_names

# Collect test image paths in the same sorted order as the dataset loader
image_paths = sorted(
    [
        p for p in TEST_DIR.glob("*/*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ],
    key=lambda p: (p.parent.name, p.name)
)

# Apply the same MobileNetV2 preprocessing used during evaluation
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

test_ds = test_ds.map(
    lambda images, labels: (
        preprocess_input(tf.cast(images, tf.float32)),
        labels
    ),
    num_parallel_calls=tf.data.AUTOTUNE
)

# Predict using the saved model
probabilities = model.predict(test_ds, verbose=1)
predicted_indices = np.argmax(probabilities, axis=1)

# Obtain actual labels in dataset order
actual_indices = np.concatenate([
    np.argmax(labels.numpy(), axis=1)
    for _, labels in tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False
    )
])

if len(image_paths) != len(actual_indices):
    raise ValueError(
        f"Image path count ({len(image_paths)}) does not match "
        f"label count ({len(actual_indices)})."
    )

errors = []

for i, (actual, predicted) in enumerate(
    zip(actual_indices, predicted_indices)
):
    if actual != predicted:
        errors.append({
            "image_path": str(image_paths[i]),
            "actual_class": class_names[actual],
            "predicted_class": class_names[predicted],
            "confidence": float(probabilities[i][predicted])
        })

# Save the error list as a CSV file
csv_path = OUTPUT_DIR / "misclassified_images.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image_path",
            "actual_class",
            "predicted_class",
            "confidence"
        ]
    )
    writer.writeheader()
    writer.writerows(errors)

# Print a summary
print("\n========== ERROR ANALYSIS ==========")
print("Test images:", len(actual_indices))
print("Correct predictions:", len(actual_indices) - len(errors))
print("Incorrect predictions:", len(errors))
print("\nMisclassification counts:")

from collections import Counter
counts = Counter(
    (e["actual_class"], e["predicted_class"])
    for e in errors
)

for (actual, predicted), count in counts.most_common():
    print(f"Actual: {actual:16s} -> Predicted: {predicted:16s}: {count}")

print("\nSaved error details to:", csv_path)


# Display a readable grid of misclassified images
if errors:
    shown_errors = errors[:12]
    columns = 3
    rows = (len(shown_errors) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows, columns,
        figsize=(15, 5 * rows),
        squeeze=False
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, error in zip(axes.flat, shown_errors):
        image = tf.keras.utils.load_img(error["image_path"])
        ax.imshow(image)
        ax.set_title(
            f"Actual: {error['actual_class']}\n"
            f"Predicted: {error['predicted_class']}\n"
            f"Confidence: {error['confidence']:.1%}",
            fontsize=10,
            pad=10
        )
        ax.axis("off")

    plt.tight_layout(pad=3.0)

    figure_path = OUTPUT_DIR / "misclassified_images.png"
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    print("Saved image grid to:", figure_path)
    plt.show()
else:
    print("No misclassified images found.")


# Show only Gray Leaf Spot images predicted as Blight
target_errors = [
    error for error in errors
    if error["actual_class"] == "Gray_Leaf_Spot"
    and error["predicted_class"] == "Blight"
]

if target_errors:
    columns = 3
    rows = (len(target_errors) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows, columns,
        figsize=(15, 4.5 * rows),
        squeeze=False
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, error in zip(axes.flat, target_errors):
        image = tf.keras.utils.load_img(
            error["image_path"],
            target_size=(224, 224)
        )
        ax.imshow(image)
        ax.set_title(
            f"Actual: Gray Leaf Spot\n"
            f"Predicted: Blight\n"
            f"Confidence: {error['confidence']:.1%}",
            fontsize=10,
            pad=8
        )
        ax.axis("off")

    plt.tight_layout(pad=2.5)

    figure_path = OUTPUT_DIR / "gray_spot_predicted_blight.png"
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    print("Saved targeted error grid to:", figure_path)
    plt.show()
else:
    print("No Gray Leaf Spot -> Blight errors found.") 

# Target only Gray Leaf Spot -> Blight mistakes
target_errors = [
    error for error in errors
    if error["actual_class"] == "Gray_Leaf_Spot"
    and error["predicted_class"] == "Blight"
]

print("\nGray Leaf Spot -> Blight errors:", len(target_errors))

if target_errors:
    columns = 3
    rows = (len(target_errors) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows, columns, figsize=(15, 4 * rows), squeeze=False
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, error in zip(axes.flat, target_errors):
        image = tf.keras.utils.load_img(error["image_path"])
        ax.imshow(image)
        ax.set_title(
            f"Actual: {error['actual_class']}\n"
            f"Predicted: {error['predicted_class']}\n"
            f"Confidence: {error['confidence']:.1%}",
            fontsize=9
        )
        ax.axis("off")

    plt.tight_layout()

    figure_path = OUTPUT_DIR / "gray_spot_predicted_blight.png"
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    print("Saved targeted error grid to:", figure_path)
    plt.show()