"""Training callbacks, plots, evaluation and a shared results log for model comparison."""
import json, time
from pathlib import Path
import numpy as np
import keras
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score)
from data import CLASS_NAMES, project_root

MODELS_DIR = project_root() / "models"
REPORTS_DIR = project_root() / "reports"
RESULTS_FILE = REPORTS_DIR / "results.json"


def make_callbacks(name, patience=5, monitor="val_loss"):
    MODELS_DIR.mkdir(exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(monitor=monitor, patience=patience, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(MODELS_DIR / f"{name}.keras", monitor=monitor, save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=2, min_lr=1e-6),
    ]


def timed_fit(model, train_ds, val_ds, epochs, callbacks):
    """Run model.fit and return (history, training_seconds)."""
    t0 = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    return history, time.time() - t0


def plot_history(history, title=""):
    h = history.history
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h["accuracy"], label="train"); ax[0].plot(h["val_accuracy"], label="val")
    ax[0].set_title(f"{title} accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(h["loss"], label="train"); ax[1].plot(h["val_loss"], label="val")
    ax[1].set_title(f"{title} loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout()
    REPORTS_DIR.mkdir(exist_ok=True)
    plt.savefig(REPORTS_DIR / f"{title or 'model'}_curves.png", dpi=120)
    plt.show()


def evaluate_model(model, test_ds, name, train_seconds=None, history=None):
    """Confusion matrix + classification report on the test set; logs metrics to reports/results.json."""
    y_true = np.concatenate([y.numpy().ravel() for _, y in test_ds]).astype(int)
    y_prob = model.predict(test_ds, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"{name} - confusion matrix")
    REPORTS_DIR.mkdir(exist_ok=True)
    plt.savefig(REPORTS_DIR / f"{name}_confusion.png", dpi=120)
    plt.show()

    result = {
        "model": name,
        "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "test_precision": round(float(precision_score(y_true, y_pred)), 4),
        "test_recall": round(float(recall_score(y_true, y_pred)), 4),
        "test_f1": round(float(f1_score(y_true, y_pred)), 4),
        "params": int(model.count_params()),
        "train_seconds": round(train_seconds, 1) if train_seconds else None,
    }
    if history is not None:
        h = history.history
        result["epochs_run"] = len(h["loss"])
        result["final_train_acc"] = round(float(h["accuracy"][-1]), 4)
        result["best_val_acc"] = round(float(max(h["val_accuracy"])), 4)
    log_result(result)
    return result


def log_result(result):
    """Upsert one model's metrics into reports/results.json (used for the comparison step)."""
    REPORTS_DIR.mkdir(exist_ok=True)
    data = json.loads(RESULTS_FILE.read_text()) if RESULTS_FILE.exists() else {}
    data[result["model"]] = result
    RESULTS_FILE.write_text(json.dumps(data, indent=2))
    print("Saved to", RESULTS_FILE.name, "->", result)
