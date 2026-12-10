import tensorflow as tf
from pathlib import Path

from data_pipeline import train_ds, val_ds, class_names
from model import model


# ============================================================
# 1. Project Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. Training Settings
# ============================================================

EPOCHS = 20


# ============================================================
# 3. Callbacks
# ============================================================

# Stop training if validation loss stops improving
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
    verbose=1
)


# Save the best model during training
model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=MODEL_DIR / "mobilenetv2_best.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)


# Reduce learning rate when validation loss stops improving
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    min_lr=1e-6,
    verbose=1
)


# ============================================================
# 4. Training Information
# ============================================================

print("\n========== TRAINING INFORMATION ==========")

print("Model:", model.name)
print("Classes:", class_names)

print("Training images: 2928")
print("Validation images: 628")

print("Epochs:", EPOCHS)
print("Initial learning rate: 0.001")

print("\nCallbacks:")
print("- EarlyStopping")
print("- ModelCheckpoint")
print("- ReduceLROnPlateau")

print("\nStarting training...")


# ============================================================
# 5. Train the Model
# ============================================================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[
        early_stopping,
        model_checkpoint,
        reduce_lr
    ]
)


# ============================================================
# 6. Save Final Model
# ============================================================

final_model_path = MODEL_DIR / "mobilenetv2_final.keras"

model.save(final_model_path)


# ============================================================
# 7. Save Training History
# ============================================================

history_path = OUTPUT_DIR / "training_history.npy"

import numpy as np

np.save(
    history_path,
    history.history,
    allow_pickle=True
)


# ============================================================
# 8. Training Summary
# ============================================================

print("\n========== TRAINING COMPLETED ==========")

print("Best model saved at:")
print(MODEL_DIR / "mobilenetv2_best.keras")

print("\nFinal model saved at:")
print(final_model_path)

print("\nTraining history saved at:")
print(history_path)

print("\nTotal epochs actually completed:", len(history.history["loss"]))

print("\nTraining finished successfully.")