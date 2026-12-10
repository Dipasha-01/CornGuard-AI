import tensorflow as tf


# ============================================================
# 1. Model Settings
# ============================================================

IMG_SIZE = (224, 224)
NUM_CLASSES = 4


# ============================================================
# 2. Load Pretrained MobileNetV2
# ============================================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)


# ============================================================
# 3. Freeze MobileNetV2
# ============================================================

base_model.trainable = False


# ============================================================
# 4. Build Classification Model
# ============================================================

inputs = tf.keras.Input(
    shape=IMG_SIZE + (3,),
    name="input_image"
)

x = base_model(inputs, training=False)

x = tf.keras.layers.GlobalAveragePooling2D(
    name="global_average_pooling"
)(x)

x = tf.keras.layers.Dropout(
    0.3,
    name="dropout"
)(x)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="predictions"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="corn_leaf_disease_mobilenetv2"
)


# ============================================================
# 5. Compile Model
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# 6. Display Model Information
# ============================================================

print("\n========== MODEL INFORMATION ==========")

print("Model:", model.name)
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

print("\nMobileNetV2:")
print("- Pretrained weights: ImageNet")
print("- Base model frozen: Yes")

print("\nClassification:")
print("- Global Average Pooling")
print("- Dropout: 0.3")
print("- Output classes:", NUM_CLASSES)
print("- Activation: Softmax")

print("\nCompilation:")
print("- Optimizer: Adam")
print("- Learning rate: 0.001")
print("- Loss: Categorical Crossentropy")
print("- Metric: Accuracy")

print("\nTrainable parameters:", model.count_params() - base_model.count_params())
print("Total parameters:", model.count_params())

print("\nModel compiled successfully.")