
import tensorflow as tf
from pathlib import Path

from data_pipeline import train_ds, val_ds, class_names

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

BASELINE_PATH = MODEL_DIR / "mobilenetv2_best.keras"
FINETUNED_PATH = MODEL_DIR / "mobilenetv2_finetuned.keras"

# --------------------------------------------------
# 2. Load the existing best model
# --------------------------------------------------

if not BASELINE_PATH.exists():
    raise FileNotFoundError(f"Baseline model not found: {BASELINE_PATH}")

model = tf.keras.models.load_model(BASELINE_PATH)

# Find the pretrained MobileNetV2 backbone
base_model = next(
    layer for layer in model.layers
    if isinstance(layer, tf.keras.Model)
    and "mobilenetv2" in layer.name.lower()
)

# --------------------------------------------------
# 3. Record baseline validation performance
# --------------------------------------------------

print("\nEvaluating baseline on validation data...")
baseline_loss, baseline_accuracy = model.evaluate(val_ds, verbose=1)

print(f"Baseline validation loss: {baseline_loss:.4f}")
print(f"Baseline validation accuracy: {baseline_accuracy:.4%}")

# --------------------------------------------------
# 4. Unfreeze only the deeper backbone layers
# --------------------------------------------------

base_model.trainable = True

# Keep earlier feature-extraction layers frozen.
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen for stability.
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

# --------------------------------------------------
# 5. Recompile with a small learning rate
# --------------------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nTrainable backbone layers:",
      sum(layer.trainable for layer in base_model.layers))
print("Classes:", class_names)
print("Fine-tuning learning rate: 0.00001")

# --------------------------------------------------
# 6. Callbacks
# --------------------------------------------------

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=FINETUNED_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=1,
        min_lr=1e-7,
        verbose=1
    )
]

# --------------------------------------------------
# 7. Fine-tune
# --------------------------------------------------

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8,
    callbacks=callbacks
)

# --------------------------------------------------
# 8. Save the fine-tuning history
# --------------------------------------------------

import numpy as np

np.save(
    OUTPUT_DIR / "fine_tuning_history.npy",
    history.history,
    allow_pickle=True
)

print("\nFine-tuning completed.")
print("New model:", FINETUNED_PATH)
print("Original baseline model remains unchanged.")