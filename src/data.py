"""Data loading + augmentation for the Bird vs Drone classifier.

Design notes
- Images are loaded as float32 in [0, 255], resized to 224x224 (source images are 416x416 squares, so no distortion).
- Normalisation to [0, 1] happens INSIDE each model (Rescaling layer), because the transfer-learning
  models need their own preprocessing (MobileNetV2 expects [-1, 1], EfficientNetB0 expects [0, 255]).
- Augmentation is a Keras layer stack placed at the start of each model. Keras only applies it
  during training, so validation/test images are never augmented.
"""
from pathlib import Path
import keras
from keras import layers
import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["bird", "drone"]   # bird -> 0, drone -> 1
SEED = 42


def project_root() -> Path:
    """Project root = parent of the folder this file lives in (src/)."""
    return Path(__file__).resolve().parent.parent


def load_datasets(data_dir=None, batch_size=BATCH_SIZE, img_size=IMG_SIZE):
    """Return (train_ds, val_ds, test_ds) as batched tf.data datasets."""
    data_dir = Path(data_dir) if data_dir else project_root() / "data" / "classification"

    def _load(split, shuffle):
        return keras.utils.image_dataset_from_directory(
            data_dir / split,
            labels="inferred",
            label_mode="binary",
            class_names=CLASS_NAMES,
            color_mode="rgb",
            batch_size=batch_size,
            image_size=img_size,
            shuffle=shuffle,
            seed=SEED,
        )

    train_ds = _load("train", True)
    val_ds = _load("valid", False)
    test_ds = _load("test", False)   # never shuffled, so predictions line up with labels

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)
    test_ds = test_ds.cache().prefetch(autotune)
    return train_ds, val_ds, test_ds


def build_augmentation(name="augmentation"):
    """Flip, rotation, zoom (zooming in = random cropping) and brightness (brief, step 3).

    Random translation was dropped on purpose: on CPU each geometric layer costs real time,
    and zoom already covers the cropping effect.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),            # about +/- 29 degrees
            layers.RandomZoom(0.15),                # zoom in/out up to 15% (acts as cropping)
            layers.RandomBrightness(0.2, value_range=(0, 255)),
        ],
        name=name,
    )
