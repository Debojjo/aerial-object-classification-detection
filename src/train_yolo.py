"""Train + evaluate YOLOv8 on the Bird/Drone detection set (CPU).

Examples (run from the project root, with the aerial venv active):
    python src/train_yolo.py --epochs 1 --fraction 0.2 --name timing_test   # time one epoch on a fifth of the data
    python src/train_yolo.py --epochs 25                                    # the real run
"""
import argparse, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DET = ROOT / "data" / "object-detection"
RUNS = ROOT / "runs"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
IMG = {".jpg", ".jpeg", ".png"}


def write_data_yaml():
    """Roboflow's data.yaml has relative paths that break once the folder moves, so write our own."""
    for split in ("train", "valid", "test"):
        imgs = [f for f in (DET / split / "images").glob("*") if f.suffix.lower() in IMG]
        lbls = list((DET / split / "labels").glob("*.txt"))
        print(f"{split:6} images={len(imgs)} labels={len(lbls)}")
        assert imgs and len(imgs) == len(lbls), f"Problem with {split}: check data/object-detection/{split}"
    yaml_path = DET / "data_local.yaml"
    yaml_path.write_text(
        f"path: {DET.as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "names:\n  0: Bird\n  1: drone\n"
    )
    return yaml_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the train set to use (for timing tests)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cpu", help="cpu, or 0 for the first GPU")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--name", default="yolov8n_aerial")
    ap.add_argument("--cache", default="False", help="False | ram | disk")
    args = ap.parse_args()

    from ultralytics import YOLO

    data = write_data_yaml()
    cache = False if args.cache == "False" else args.cache

    model = YOLO(args.model)
    model.train(
        data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, patience=args.patience, fraction=args.fraction,
        project=str(RUNS), name=args.name, exist_ok=True, cache=cache, seed=42, plots=True,
    )

    best = RUNS / args.name / "weights" / "best.pt"
    MODELS.mkdir(exist_ok=True)
    shutil.copy(best, MODELS / f"{args.name}.pt")
    print("Best weights copied to", MODELS / f"{args.name}.pt")

    # ---- final evaluation on the held-out TEST split ----
    best_model = YOLO(str(best))
    m = best_model.val(data=str(data), split="test", imgsz=args.imgsz, batch=args.batch,
                       device=args.device, workers=args.workers, project=str(RUNS),
                       name=f"{args.name}_test", exist_ok=True, plots=True)
    names = best_model.names
    per_class = {
        names[int(c)]: {"precision": round(float(m.box.p[i]), 4), "recall": round(float(m.box.r[i]), 4),
                        "mAP50": round(float(m.box.ap50[i]), 4), "mAP50-95": round(float(m.box.ap[i]), 4)}
        for i, c in enumerate(m.box.ap_class_index)
    }
    result = {
        "model": args.name, "epochs_requested": args.epochs, "imgsz": args.imgsz,
        "test_precision": round(float(m.box.mp), 4), "test_recall": round(float(m.box.mr), 4),
        "test_mAP50": round(float(m.box.map50), 4), "test_mAP50-95": round(float(m.box.map), 4),
        "per_class": per_class,
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{args.name}_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
