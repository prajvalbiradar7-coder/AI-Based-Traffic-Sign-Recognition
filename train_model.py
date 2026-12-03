import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

# Dataset location
DATA_DIR = r"C:\Users\HP\Downloads\data\Train"

# Load training images
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(32, 32),
    batch_size=32,
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(32, 32),
    batch_size=32,
    label_mode="int"
)

num_classes = len(train_ds.class_names)

print("Number of classes:", num_classes)

# Normalize images
train_ds = train_ds.map(
    lambda x, y: (x / 255.0, y)
).prefetch(tf.data.AUTOTUNE)

val_ds = val_ds.map(
    lambda x, y: (x / 255.0, y)
).prefetch(tf.data.AUTOTUNE)

# Build CNN model
model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(num_classes, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train model
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# Save trained model
output_path = Path(__file__).resolve().parent / "traffic_sign_model.h5"

model.save(output_path)

print("Model saved successfully!")
print(output_path)