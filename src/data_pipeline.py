from pathlib import Path
import tensorflow as tf


# ============================================================
# 1. Project Paths
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = PROJECT_DIR / "splits" / "train"
VAL_DIR = PROJECT_DIR / "splits" / "validation"
TEST_DIR = PROJECT_DIR / "splits" / "test"


# ============================================================
# 2. Settings
# ============================================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


# ============================================================
# 3. Load Datasets
# ============================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)


# Save class names before applying map()
class_names = train_ds.class_names


# ============================================================
# 4. Data Augmentation
#    Applied ONLY to training images
# ============================================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)
], name="data_augmentation")


# ============================================================
# 5. MobileNetV2 Preprocessing
# ============================================================

preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input


# Training data:
# Augmentation + MobileNetV2 preprocessing

train_ds = train_ds.map(
    lambda x, y: (
        preprocess_input(
            data_augmentation(
                tf.cast(x, tf.float32),
                training=True
            )
        ),
        y
    ),
    num_parallel_calls=tf.data.AUTOTUNE
)


# Validation data:
# Only MobileNetV2 preprocessing

val_ds = val_ds.map(
    lambda x, y: (
        preprocess_input(tf.cast(x, tf.float32)),
        y
    ),
    num_parallel_calls=tf.data.AUTOTUNE
)


# Test data:
# Only MobileNetV2 preprocessing

test_ds = test_ds.map(
    lambda x, y: (
        preprocess_input(tf.cast(x, tf.float32)),
        y
    ),
    num_parallel_calls=tf.data.AUTOTUNE
)


# ============================================================
# 6. Improve Data Loading Performance
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


# ============================================================
# 7. Pipeline Information
# ============================================================

print("\n========== DATA PIPELINE ==========")

print("Classes:", class_names)
print("Number of classes:", len(class_names))
print("Image size:", IMG_SIZE)
print("Batch size:", BATCH_SIZE)

print("\nData augmentation:")
print("- Random horizontal flip")
print("- Random rotation")
print("- Random zoom")
print("- Random contrast")

print("\nAugmentation applied to:")
print("- Training: YES")
print("- Validation: NO")
print("- Test: NO")

print("\nMobileNetV2 preprocessing: ENABLED")
print("Data pipeline ready.")


# ============================================================
# 8. Verify One Training Batch
# ============================================================

images, labels = next(iter(train_ds))

print("\n========== BATCH VERIFICATION ==========")

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)

print(
    "Pixel value range:",
    float(tf.reduce_min(images).numpy()),
    "to",
    float(tf.reduce_max(images).numpy())
)

print("First image label:", labels[0].numpy())
print("Class names:", class_names)

print("\nPipeline verification completed successfully.")