import tensorflow as tf
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from data_pipeline import test_ds, class_names


# ============================================================
# 1. Project Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "mobilenetv2_finetuned.keras"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Load Fine-Tuned Model
# ============================================================

print("\n========== LOADING FINE-TUNED MODEL ==========")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Check that the fine-tuned model exists in the models folder."
    )

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")
print("Model path:", MODEL_PATH)


# ============================================================
# 3. Evaluate on the Reserved Test Dataset
# ============================================================

print("\n========== TEST SET EVALUATION ==========")

test_loss, test_accuracy = model.evaluate(
    test_ds,
    verbose=1,
)

print(f"\nTest Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")


# ============================================================
# 4. Generate Predictions
# ============================================================

print("\n========== GENERATING PREDICTIONS ==========")

y_true = []
y_pred = []

for images, labels in test_ds:
    probabilities = model.predict(images, verbose=0)

    predicted_classes = np.argmax(probabilities, axis=1)

    # Supports one-hot encoded labels and integer labels.
    label_array = labels.numpy()

    if label_array.ndim > 1:
        true_classes = np.argmax(label_array, axis=1)
    else:
        true_classes = label_array.astype(int)

    y_true.extend(true_classes.tolist())
    y_pred.extend(predicted_classes.tolist())

y_true = np.asarray(y_true, dtype=int)
y_pred = np.asarray(y_pred, dtype=int)

print("Predictions generated successfully.")
print("Number of test samples:", len(y_true))

if len(y_true) == 0:
    raise ValueError("The test dataset is empty.")

if len(y_true) != len(y_pred):
    raise ValueError("The number of true labels and predictions does not match.")


# ============================================================
# 5. Classification Report
# ============================================================

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    digits=4,
    zero_division=0,
)

print(report)

report_path = OUTPUT_DIR / "classification_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write("Fine-Tuned MobileNetV2 - Test Set Evaluation\n\n")
    file.write(f"Model: {MODEL_PATH.name}\n")
    file.write(f"Test Loss: {test_loss:.4f}\n")
    file.write(f"Test Accuracy: {test_accuracy * 100:.2f}%\n\n")
    file.write(report)

print("Classification report saved to:")
print(report_path)


# ============================================================
# 6. Confusion Matrix
# ============================================================

print("\n========== CONFUSION MATRIX ==========")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
)

print(cm)


# ============================================================
# 7. Save Confusion Matrix Image
# ============================================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        name.replace("_", " ") for name in class_names
    ],
)

fig, ax = plt.subplots(figsize=(8, 8))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False,
)

ax.set_title("Fine-Tuned MobileNetV2 - Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("True Class")

plt.tight_layout()

cm_path = OUTPUT_DIR / "confusion_matrix.png"

fig.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

print("\nConfusion matrix saved to:")
print(cm_path)


# ============================================================
# 8. Final Prediction Check
# ============================================================

correct_predictions = int(np.sum(y_true == y_pred))
incorrect_predictions = int(np.sum(y_true != y_pred))
total_test_images = len(y_true)

print("\n========== FINAL CHECK ==========")

print("Correct predictions  :", correct_predictions)
print("Incorrect predictions:", incorrect_predictions)
print("Total test images    :", total_test_images)

print(
    f"Accuracy from predictions: "
    f"{correct_predictions / total_test_images * 100:.2f}%"
)

print("\nEvaluation completed successfully.")
print("Results are saved in the outputs folder.")
