import argparse
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
AUTOTUNE = tf.data.AUTOTUNE

def make_datasets(data_dir, image_size, batch_size, seed):
    root = Path(data_dir)
    train_dir = root / "train"
    val_dir = root / "validation"
    if not val_dir.exists():
        val_dir = root / "test"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Expected {root}/train and {root}/validation (or test), each with seven class folders."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, class_names=CLASSES, label_mode="categorical",
        image_size=(image_size, image_size), batch_size=batch_size,
        color_mode="rgb", shuffle=True, seed=seed
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, class_names=CLASSES, label_mode="categorical",
        image_size=(image_size, image_size), batch_size=batch_size,
        color_mode="rgb", shuffle=False
    )
    return train_ds.prefetch(AUTOTUNE), val_ds.prefetch(AUTOTUNE)

def build_cnn(image_size):
    inputs = layers.Input((image_size, image_size, 3))
    x = layers.Rescaling(1./255)(inputs)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.20)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    return models.Model(inputs, outputs, name="mindcare_cnn")

def build_mobilenet(image_size):
    inputs = layers.Input((image_size, image_size, 3))
    x = layers.Rescaling(1./127.5, offset=-1)(inputs)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False, weights="imagenet"
    )
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    return models.Model(inputs, outputs, name="mindcare_mobilenetv2")

def train_one(model_name, data_dir, epochs, batch_size):
    image_size = 48 if model_name == "cnn" else 96
    train_ds, val_ds = make_datasets(data_dir, image_size, batch_size, seed=42)

    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.06),
        layers.RandomZoom(0.08),
        layers.RandomContrast(0.10),
    ], name="augmentation")

    if model_name == "cnn":
        model = build_cnn(image_size)
    else:
        model = build_mobilenet(image_size)

    # Apply augmentation to both models while training only.
    original_inputs = model.input
    augmented = augmentation(original_inputs)
    model = tf.keras.Model(original_inputs, model(augmented))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    os.makedirs("models", exist_ok=True)
    output_path = f"models/emotion_{model_name}.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(output_path, monitor="val_accuracy",
                                           save_best_only=True, mode="max"),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)
    ]
    print(f"\nTraining {model_name} at {image_size}x{image_size}...")
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    best_model = tf.keras.models.load_model(output_path)
    y_true, y_pred = [], []
    for images, labels in val_ds:
        probs = best_model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(probs, axis=1))
    report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True,
                                   zero_division=0)
    print(classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0))
    with open(f"models/{model_name}_evaluation.json", "w") as f:
        json.dump({"confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
                   "classification_report": report}, f, indent=2)
    print(f"Saved model: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Train MindCare AI facial-expression models.")
    parser.add_argument("--data", default="data/fer2013", help="Dataset root with train/ and validation/ or test/")
    parser.add_argument("--model", choices=["cnn", "mobilenetv2", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    selected = ["cnn", "mobilenetv2"] if args.model == "both" else [args.model]
    for name in selected:
        train_one(name, args.data, args.epochs, args.batch_size)

if __name__ == "__main__":
    main()
