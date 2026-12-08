"""
Street View: Google Landmark Recognition System
Replicates the complete CNN-based Google Street View Landmark Recognition pipeline
including hierarchical dataset loading, class filtering, undersampling/oversampling,
on-the-fly Keras data augmentation, 5-block CNN training, and evaluation.
"""

import os
import sys
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils import class_weight

SEED = 42
IMG_SIZE = 128
np.random.seed(SEED)
tf.random.set_seed(SEED)


def prepare_landmark_dataset(base_dir="./landmark-recognition-2021", num_classes=40, samples_per_class_range=(15, 95)):
    """Detects an existing Kaggle Landmark Recognition 2021 dataset or builds a structured sample dataset."""
    kaggle_paths = ["../input/landmark-recognition-2021", "/content/landmark-recognition-2021", base_dir]
    for p in kaggle_paths:
        if os.path.exists(os.path.join(p, "train.csv")):
            print(f"Using existing Landmark Recognition dataset at: {p}")
            return p

    print(f"Creating structured Street View landmark sample dataset at: {base_dir} ...")
    os.makedirs(base_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    records = []
    hex_chars = list("0123456789abcdef")
    landmark_ids = rng.choice(np.arange(1, 500), size=num_classes, replace=False)

    for idx, lm_id in enumerate(landmark_ids):
        n_samples = int(rng.integers(samples_per_class_range[0], samples_per_class_range[1]))
        sky_color = rng.integers(120, 240, size=3)
        structure_color = rng.integers(40, 210, size=3)
        accent_color = rng.integers(20, 250, size=3)
        arch_type = idx % 4

        for _ in range(n_samples):
            img_id = "".join(rng.choice(hex_chars, size=16))
            sub_dir = os.path.join(base_dir, "train", img_id[0], img_id[1], img_id[2])
            os.makedirs(sub_dir, exist_ok=True)
            img_path = os.path.join(sub_dir, f"{img_id}.jpg")

            img = np.zeros((160, 160, 3), dtype=np.uint8)
            jitter = rng.integers(-20, 21, size=3)
            bg = np.clip(sky_color + jitter, 0, 255).astype(np.uint8)
            fg = np.clip(structure_color + jitter, 0, 255).astype(np.uint8)
            ac = np.clip(accent_color + jitter, 0, 255).astype(np.uint8)
            img[:, :] = bg
            img[115:, :] = np.clip(fg * 0.6, 0, 255).astype(np.uint8)

            dx = int(rng.integers(-12, 13))
            dy = int(rng.integers(-8, 9))
            if arch_type == 0:
                cv2.rectangle(img, (62 + dx, 25 + dy), (98 + dx, 120), fg.tolist(), -1)
                cv2.polygon(img, [np.array([[62 + dx, 25 + dy], [80 + dx, 8 + dy], [98 + dx, 25 + dy]])], ac.tolist())
            elif arch_type == 1:
                cv2.ellipse(img, (80 + dx, 65 + dy), (35, 30), 0, 180, 360, ac.tolist(), -1)
                cv2.rectangle(img, (45 + dx, 65 + dy), (115 + dx, 120), fg.tolist(), -1)
            elif arch_type == 2:
                cv2.rectangle(img, (15, 75 + dy), (145, 92 + dy), fg.tolist(), -1)
                cv2.rectangle(img, (35 + dx, 45 + dy), (48 + dx, 120), ac.tolist(), -1)
                cv2.rectangle(img, (112 + dx, 45 + dy), (125 + dx, 120), ac.tolist(), -1)
            else:
                cv2.rectangle(img, (30 + dx, 40 + dy), (130 + dx, 55 + dy), ac.tolist(), -1)
                for col_x in range(38 + dx, 125 + dx, 20):
                    cv2.rectangle(img, (col_x, 55 + dy), (col_x + 8, 120), fg.tolist(), -1)

            noise = rng.normal(0, 6, img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            records.append({"id": img_id, "landmark_id": int(lm_id)})

    df = pd.DataFrame(records).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    df.to_csv(os.path.join(base_dir, "train.csv"), index=False)
    return base_dir


def load_traindf(dataset_dir):
    traindf = pd.read_csv(os.path.join(dataset_dir, "train.csv"))
    traindf["img_path"] = traindf["id"].apply(
        lambda r: os.path.join(dataset_dir, "train", r[0], r[1], r[2], r + ".jpg")
    )
    traindf["landmark_id"] = traindf["landmark_id"].apply(lambda x: np.int32(x))
    return traindf


def img_read_resize(img_path):
    img = plt.imread(img_path)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def create_model(n_class):
    kernelSize = (3, 3)
    paddingType = "same"
    activationF = "relu"
    poolSize = (2, 2)
    stridesSize = (2, 2)
    dropoutRate = 0.5
    lr = 0.01
    weightDecay = regularizers.L2(0.01)

    model = keras.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.RandomZoom(height_factor=(-0.2, 0.2)),
        layers.RandomContrast(0.4),
        layers.RandomTranslation(height_factor=(-0.2, 0.2), width_factor=(-0.2, 0.2)),
        layers.RandomRotation(factor=(-0.1, 0.1)),

        layers.Conv2D(32, kernelSize, strides=1, padding=paddingType, activation=activationF),
        layers.BatchNormalization(),
        layers.MaxPool2D(poolSize, strides=stridesSize, padding=paddingType),

        layers.Conv2D(64, kernelSize, strides=1, padding=paddingType, activation=activationF),
        layers.BatchNormalization(),
        layers.MaxPool2D(poolSize, strides=stridesSize, padding=paddingType),

        layers.Conv2D(128, kernelSize, strides=1, padding=paddingType, activation=activationF),
        layers.BatchNormalization(),
        layers.MaxPool2D(poolSize, strides=stridesSize, padding=paddingType),

        layers.Conv2D(256, kernelSize, strides=1, padding=paddingType, activation=activationF),
        layers.BatchNormalization(),
        layers.MaxPool2D(poolSize, strides=stridesSize, padding=paddingType),

        layers.Conv2D(512, kernelSize, strides=1, padding=paddingType, activation=activationF),
        layers.BatchNormalization(),
        layers.MaxPool2D(poolSize, strides=stridesSize, padding=paddingType),

        layers.Flatten(),
        layers.Dense(512, activation=activationF, kernel_regularizer=weightDecay),
        layers.Dropout(rate=dropoutRate, seed=SEED),
        layers.BatchNormalization(),
        layers.Dense(units=n_class, activation="softmax"),
    ])

    opt3 = tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9, nesterov=False)
    model.compile(
        optimizer=opt3,
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"],
    )
    return model


if __name__ == "__main__":
    dataset_dir = prepare_landmark_dataset()
    traindf = load_traindf(dataset_dir)

    MIN_CLASS, MAX_CLASS = 0, 500
    UNDERSAMPLING_THRESHOLD = 80
    traindf_s = traindf[(MIN_CLASS < traindf["landmark_id"]) & (traindf["landmark_id"] <= MAX_CLASS)]
    traindf_s = (
        traindf_s.groupby("landmark_id", group_keys=False)
        .apply(lambda x: x.sample(n=min(len(x), UNDERSAMPLING_THRESHOLD), random_state=SEED))
        .reset_index(drop=True)
    )

    clases = traindf_s["landmark_id"].unique()
    N_CLASS = len(clases)

    X = np.array([img_read_resize(p) / 255.0 for p in traindf_s["img_path"]], dtype=np.float32)
    y = traindf_s["landmark_id"].values
    LE = LabelEncoder()
    y_LE = LE.fit_transform(y)

    X_train, X_val, y_train, y_val = train_test_split(X, y_LE, test_size=0.10, random_state=SEED, shuffle=True)
    X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.05, random_state=SEED, shuffle=True)

    OVERSAMPLING_THRESHOLD = int(0.2 * UNDERSAMPLING_THRESHOLD)
    X_extra, y_extra = [], []
    for i in range(N_CLASS):
        img_class_i = X_train[y_train == i]
        cont = len(img_class_i)
        if 0 < cont < OVERSAMPLING_THRESHOLD:
            needed = OVERSAMPLING_THRESHOLD - cont
            idx = np.random.randint(0, cont, size=needed)
            X_extra.append(img_class_i[idx])
            y_extra.append(np.full(needed, i, dtype=y_train.dtype))
    if X_extra:
        X_train = np.concatenate([X_train] + X_extra, axis=0)
        y_train = np.concatenate([y_train] + y_extra, axis=0)

    cw = class_weight.compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    train_classWeights = dict(zip(np.unique(y_train), cw))

    model = create_model(N_CLASS)
    callbacks = [
        EarlyStopping(monitor="val_loss", min_delta=0.0001, patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.7, patience=10, cooldown=1, min_lr=0.0005, min_delta=0.001, verbose=1),
        ModelCheckpoint("best-weights.weights.h5", monitor="val_loss", save_best_only=True, save_weights_only=True),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        class_weight=train_classWeights,
        shuffle=True,
        batch_size=64,
        epochs=150,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.2%}")
