from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data"
IMG = {".jpg", ".jpeg", ".png"}

def count_imgs(p):
    return sum(1 for f in p.rglob("*") if f.suffix.lower() in IMG) if p.exists() else -1

print("=== CLASSIFICATION ===")
expected = {
    "train": {"bird": 1414, "drone": 1248},
    "valid": {"bird": 217, "drone": 225},
    "test":  {"bird": 121, "drone": 94},
}
for split, classes in expected.items():
    for cls, exp in classes.items():
        got = count_imgs(ROOT / "classification" / split / cls)
        print(f"{split:6}{cls:6} got={got:5} expected={exp:5} {'OK' if got == exp else '<-- CHECK'}")

print("\n=== OBJECT DETECTION ===")
expected_det = {"train": 2662, "valid": 442, "test": 215}
for split, exp in expected_det.items():
    d = ROOT / "object-detection" / split
    imgs = count_imgs(d)
    lbls = sum(1 for _ in d.rglob("*.txt")) if d.exists() else -1
    print(f"{split:6} images={imgs:5} labels={lbls:5} expected={exp:5} "
          f"{'OK' if imgs == exp and lbls == exp else '<-- CHECK'}")

print("\n=== data.yaml ===")
print((ROOT / "object-detection" / "data.yaml").read_text())
