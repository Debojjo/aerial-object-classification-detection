"""Model builders. Each takes [0, 255] images and handles its own normalisation."""
import keras
from keras import layers
from data import IMG_SIZE, build_augmentation


def build_custom_cnn(img_size=IMG_SIZE, dropout=0.4):
    """Light CNN built for CPU training.

    Every conv block downsamples with stride 2 (instead of full-resolution conv + pooling),
    which cuts compute by roughly 5x versus a conv+MaxPool design while keeping the same
    ingredients: Conv, BatchNorm, ReLU, Dropout, dense sigmoid output.
    """
    inputs = keras.Input(shape=(*img_size, 3))
    x = build_augmentation()(inputs)          # active in training only
    x = layers.Rescaling(1.0 / 255)(x)        # normalise to [0, 1]

    for filters in (16, 32, 64, 128):
        x = layers.Conv2D(filters, 3, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

    x = layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")


def compile_model(model, lr=1e-3):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model
