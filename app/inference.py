"""Model loading and prediction helpers (no Streamlit code in here, so they are easy to test)."""
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

CLASSIFIERS = {
    "EfficientNetB0 (best)": "efficientnetb0.keras",
    "MobileNetV2 (lightest)": "mobilenetv2.keras",
    "Custom CNN (baseline)": "custom_cnn.keras",
}
YOLO_FILE = "yolov8n_aerial.pt"
IMG_SIZE = (224, 224)


def available_classifiers():
    return {label: MODELS / f for label, f in CLASSIFIERS.items() if (MODELS / f).exists()}


def detector_path():
    p = MODELS / YOLO_FILE
    return p if p.exists() else None


def load_classifier(path):
    import keras
    return keras.saving.load_model(str(path), compile=False)


def classify(model, image: Image.Image):
    """Returns (label, confidence, p_drone). Preprocessing matches training:
    RGB, bilinear resize to 224x224, pixel values left in [0, 255] (the models rescale internally)."""
    import keras
    arr = np.asarray(image.convert("RGB"), dtype="float32")[None]
    x = keras.ops.convert_to_numpy(
        keras.ops.image.resize(arr, IMG_SIZE, interpolation="bilinear", antialias=False)
    )
    p_drone = float(model.predict(x, verbose=0)[0][0])
    if p_drone >= 0.5:
        return "Drone", p_drone, p_drone
    return "Bird", 1.0 - p_drone, p_drone


def load_detector(path):
    from ultralytics import YOLO
    return YOLO(str(path))


def detect(model, image: Image.Image, conf=0.25):
    """Returns (annotated RGB image as numpy array, list of detections)."""
    r = model.predict(image.convert("RGB"), imgsz=416, conf=conf, device="cpu", verbose=False)[0]
    annotated = r.plot()[:, :, ::-1]            # ultralytics draws in BGR -> convert to RGB
    names = r.names
    dets = [
        {"class": names[int(c)], "confidence": round(float(s), 3), "box (x1,y1,x2,y2)": [round(v) for v in b]}
        for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())
    ]
    return annotated, dets
