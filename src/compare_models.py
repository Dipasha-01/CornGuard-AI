
import tensorflow as tf
from pathlib import Path

from data_pipeline import val_ds

PROJECT_DIR = Path(__file__).resolve().parent.parent

models = {
    "Baseline": PROJECT_DIR / "models" / "mobilenetv2_best.keras",
    "Fine-tuned": PROJECT_DIR / "models" / "mobilenetv2_finetuned.keras",
}

for name, model_path in models.items():
    print(f"\nEvaluating {name} model...")

    model = tf.keras.models.load_model(model_path)
    loss, accuracy = model.evaluate(val_ds, verbose=0)

    print(f"{name} validation loss: {loss:.4f}")
    print(f"{name} validation accuracy: {accuracy:.4%}")