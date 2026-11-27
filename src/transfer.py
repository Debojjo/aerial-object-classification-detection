"""Transfer-learning models (MobileNetV2, EfficientNetB0) with a two-phase training routine.

Phase 1: freeze the pre-trained base, train only the new head.
Phase 2: unfreeze the top layers of the base (BatchNorm layers stay frozen) and fine-tune at a tiny learning rate.
"""
import os, time
import keras
from keras import layers
from data import IMG_SIZE, build_augmentation
from train_utils import make_callbacks, MODELS_DIR

# "imagenet" on your machine. The env var only exists so the code can be tested offline.
WEIGHTS = None if os.environ.get("BASE_WEIGHTS", "imagenet").lower() == "none" else "imagenet"

# how many of the base's last layers to unfreeze in phase 2
UNFREEZE_LAST = {"mobilenetv2": 30, "efficientnetb0": 40}


def build_transfer_model(name, img_size=IMG_SIZE, dropout=0.3):
    inputs = keras.Input(shape=(*img_size, 3))
    x = build_augmentation()(inputs)                      # training-only

    if name == "mobilenetv2":
        base = keras.applications.MobileNetV2(include_top=False, weights=WEIGHTS, input_shape=(*img_size, 3))
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)     # MobileNetV2 expects [-1, 1]
    elif name == "efficientnetb0":
        base = keras.applications.EfficientNetB0(include_top=False, weights=WEIGHTS, input_shape=(*img_size, 3))
        # EfficientNet has its own rescaling built in and expects [0, 255]: nothing to add
    else:
        raise ValueError(f"unknown model: {name}")

    base.trainable = False
    x = base(x, training=False)                           # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs, name=name)
    return model, base


def _compile(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")],
    )


def unfreeze_top(base, n):
    base.trainable = True
    for layer in base.layers[:-n]:
        layer.trainable = False
    for layer in base.layers[-n:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


class _MergedHistory:
    """Joins the two phases so plot_history / evaluate_model can treat them as one run."""
    def __init__(self, h1, h2):
        self.history = {k: h1.history[k] + h2.history[k] for k in h1.history if k in h2.history}


def train_transfer(name, train_ds, val_ds, head_epochs=5, ft_epochs=8):
    model, base = build_transfer_model(name)
    t0 = time.time()

    print(f"\n=== {name}: phase 1 (frozen base, train head) ===")
    _compile(model, 1e-3)
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, callbacks=[es])

    print(f"\n=== {name}: phase 2 (fine-tune top {UNFREEZE_LAST[name]} layers) ===")
    unfreeze_top(base, UNFREEZE_LAST[name])
    _compile(model, 1e-5)                                  # must recompile after changing trainable
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs, callbacks=make_callbacks(name, patience=4))

    return model, _MergedHistory(h1, h2), time.time() - t0
