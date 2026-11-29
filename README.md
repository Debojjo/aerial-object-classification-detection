# Aerial Object Classification & Detection (Bird vs Drone)

Deep-learning project that tells **birds from drones** in images. It classifies a whole image (Bird / Drone) with three models, and locates every bird and drone in a scene with a YOLOv8 detector. Everything is wrapped in a Streamlit app.

**Live Demo:** https://aerial-object-classification-detection-72yhcqvyzriggdekzjzew6.streamlit.app/

**Author:** Debojjo Talukdar

![Project pipeline](images/pipeline.png)

## Why this matters
- **Wildlife protection:** detect birds near wind farms and airports to prevent accidents.
- **Security and defense surveillance:** identify drones in restricted airspace.
- **Airport bird-strike prevention:** monitor runway zones for bird activity.

## Results at a glance

| Task | Best model | Test result |
|---|---|---|
| Classification | **EfficientNetB0** (transfer learning) | **98.6% accuracy**, F1 0.984 (212 of 215 test images correct) |
| Detection | **YOLOv8n** | **mAP50 0.812**, mAP50-95 0.530 |

All numbers are on held-out **test** sets that were not used for training or early stopping.

## Demo (Streamlit app)

| Bird | Drone |
|---|---|
| ![Bird result](images/app_bird_result.png) | ![Drone result](images/app_drone_result.png) |

**One image, both objects.** A classifier gives one label per image, while the detector finds each object separately.

![Bird and drone together](images/app_bird_and_drone.png)

The sidebar also has a **Model performance** panel with the saved test results.

| Landing page | Model performance panel |
|---|---|
| ![Home](images/app_home.png) | ![Performance](images/app_model_performance.png) |

## Datasets

| Dataset | Source | Content |
|---|---|---|
| Classification | [Google Drive](https://drive.google.com/drive/folders/1nn1vqsh8juhafkJcleembrjQ9EqtIoMh?usp=sharing) | RGB `.jpg`, folders `train/valid/test` with `bird/` and `drone/` |
| Object detection | [Google Drive](https://drive.google.com/drive/folders/114wV_igIhWldcG0HftNIZZsivrs8G22p?usp=sharing) | YOLOv8 format (`images/` + `labels/`); a Roboflow export, license CC BY 4.0 |

Verified counts:

| Split | Classification (bird / drone) | Detection (images) |
|---|---|---|
| Train | 1414 / 1248 (2662) | 2728 |
| Valid | 217 / 225 (442) | 448 |
| Test | 121 / 94 (215) | 224 |

> The project brief lists 3319 images (2662 / 442 / 215) for detection. Those are actually the *classification* totals. The detection set that was provided contains 3400 images, and the numbers above are what we trained and evaluated on.

### EDA findings
- All 3319 classification images are RGB, 416x416, with **no corrupt files** and **no exact duplicates or leakage** across splits.
- Mild class imbalance (53% bird in train, ratio 1.13), so F1, precision and recall are reported next to accuracy.
- Detection labels: 4337 bird boxes and 1702 drone boxes, about 1.5 boxes per image. Many **bird boxes are very small**, which makes birds harder to detect.
- The images include illustrations and ads, not only real aerial footage.

![Class distribution](images/eda_class_distribution.png)
![Sample images](images/eda_samples.png)

## Approach

1. **Preprocessing:** resize to 224x224, normalise to [0, 1] (inside each model). Augmentation (flip, rotation, zoom/crop, brightness) is applied to training data only. Seed 42 everywhere.
2. **Custom CNN:** 5 conv blocks with BatchNorm, strided downsampling, dropout and a sigmoid output (254K parameters). Designed to be light enough to train on a CPU.
3. **Transfer learning:** MobileNetV2 and EfficientNetB0 with ImageNet weights. Phase 1 trains only the new head (base frozen). Phase 2 fine-tunes the top layers at learning rate 1e-5 (BatchNorm layers kept frozen).
4. **Training controls:** EarlyStopping, ModelCheckpoint and ReduceLROnPlateau on the validation set.
5. **Detection:** YOLOv8n fine-tuned from COCO weights, 416 px, 50 epochs.

![Augmentation preview](images/augmentation_preview.png)

## Classification results (test set, 215 images)

| Model | Accuracy | Precision | Recall | F1 | Errors | Params | Train time (CPU) |
|---|---|---|---|---|---|---|---|
| Custom CNN | 88.4% | 0.906 | 0.819 | 0.860 | 25 | 0.25 M | 31.8 min |
| MobileNetV2 | 97.7% | 0.979 | 0.968 | 0.973 | 5 | 2.26 M | 48.0 min |
| **EfficientNetB0** | **98.6%** | **0.989** | **0.979** | **0.984** | **3** | 4.05 M | 71.2 min |

Precision and recall are for the *drone* class. 95% confidence ranges on accuracy (Wilson): Custom CNN 83-92%, MobileNetV2 95-99%, EfficientNetB0 96-99.5%. The gap between the transfer models and the Custom CNN is real. The gap between MobileNetV2 and EfficientNetB0 (2 images) is within noise, and validation accuracy also favoured EfficientNetB0 (0.991 vs 0.984).

![Model comparison](reports/model_comparison.png)

| Custom CNN | MobileNetV2 | EfficientNetB0 |
|---|---|---|
| ![](reports/custom_cnn_confusion.png) | ![](reports/mobilenetv2_confusion.png) | ![](reports/efficientnetb0_confusion.png) |
| ![](reports/custom_cnn_curves.png) | ![](reports/mobilenetv2_curves.png) | ![](reports/efficientnetb0_curves.png) |

## Detection results (YOLOv8n, test set, 224 images)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **All** | 0.833 | 0.801 | **0.812** | **0.530** |
| Drone | 0.895 | 0.917 | 0.916 | 0.607 |
| Bird | 0.771 | 0.686 | 0.709 | 0.453 |

Drones are detected reliably. Birds are the weak class, mostly because many are tiny. Detection scores (mAP) and classification accuracy measure different things and should not be compared directly.

![YOLO sample predictions](reports/yolo/yolo_samples.png)

| Training curves | Normalised confusion matrix | Precision-Recall |
|---|---|---|
| ![](reports/yolo/train_results.png) | ![](reports/yolo/test_confusion_matrix_normalized.png) | ![](reports/yolo/test_BoxPR_curve.png) |

## Limitations and failure cases
- **Blurry or low-quality images.** A motion-blurred bird was called *Drone* (87% confidence) by EfficientNetB0 and (61%) by MobileNetV2, while YOLOv8 correctly boxed it as a bird. High confidence does not guarantee a correct answer on unusual images.

  ![Hazy bird](images/failure_hazy_bird.png)

- **Tiny, low-resolution objects.** A very small, hazy drone image (140x78 px) was classified correctly as a drone, but YOLOv8 found nothing, even at a 0.10 confidence threshold.

  ![Hazy drone](images/failure_hazy_drone.png)

- **Bird recall in detection is 69%.** Small birds are often missed.
- **One label per image.** The classifier cannot handle images with both a bird and a drone. Use the detector for those.
- **Dataset bias.** The data includes illustrations, product photos and ads, so real-world accuracy on aerial footage may be lower than the test scores.
- **Small test sets** (215 / 224 images): each mistake moves accuracy by about 0.5 points. Near-duplicate images (resized or cropped copies) across splits were not checked.

## Project structure

```
aerial-object-detection/
├── app/                    # Streamlit app (app.py, ui.py, inference.py)
├── data/                   # datasets (not in Git, see Datasets)
├── images/                 # README images
├── models/                 # trained models (.keras, .pt)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing_and_custom_cnn.ipynb
│   ├── 03_transfer_learning.ipynb
│   ├── 04_model_comparison.ipynb
│   └── colab_yolo_training.ipynb
├── reports/                # metrics, curves, confusion matrices, results.json
├── src/                    # data.py, models.py, transfer.py, train_utils.py, train_yolo.py, verify_data.py
├── requirements.txt
└── README.md
```

## Setup

Tested with Python 3.13, TensorFlow 2.21, Keras 3.15, ultralytics 8.4 and Streamlit 1.67 on Windows.

```bash
git clone <repo-url>
cd aerial-object-detection
python -m venv venv
venv\Scripts\activate          # Windows;  source venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

> **Windows tip:** TensorFlow's install can fail on long paths. Keep the virtual environment at a short path, e.g. `python -m venv C:\ve\aerial`.

1. Download both datasets (links above) into `data/classification/` and `data/object-detection/`.
2. Check them: `python src/verify_data.py`

## Run the notebooks (in order)

| Notebook | What it does |
|---|---|
| `01_eda.ipynb` | Class counts, image quality, duplicate/leakage check, detection label stats |
| `02_preprocessing_and_custom_cnn.ipynb` | Pipeline, augmentation preview, trains and evaluates the Custom CNN |
| `03_transfer_learning.ipynb` | Trains and evaluates MobileNetV2 and EfficientNetB0 |
| `04_model_comparison.ipynb` | Comparison table and charts from `reports/results.json` |

## Train the detector

The detector was trained on a **free Colab T4 GPU**: 50 epochs took about 19 minutes. On the local CPU (AMD Athlon Silver 3050U) one epoch took about 30 minutes, which was not practical.

- Colab: upload `object-detection.zip` to Drive and run `notebooks/colab_yolo_training.ipynb`.
- Or locally: `python src/train_yolo.py --epochs 50` (add `--device 0` on a GPU).

The best weights are saved as `models/yolov8n_aerial.pt`.

## Run the app

```bash
streamlit run app/app.py
```

Choose Classification, Detection or both, pick the classifier (EfficientNetB0, MobileNetV2 or Custom CNN) and set the detection confidence threshold (default 0.25). You can upload one or more images. Inference runs on CPU, so the first prediction is slow while the models load.

## Deliverables checklist
- [x] Trained models: Custom CNN, transfer learning (MobileNetV2, EfficientNetB0), YOLOv8n
- [x] Streamlit app for classification and detection
- [x] Scripts and notebooks for preprocessing, training and evaluation
- [x] Model comparison (`notebooks/04_model_comparison.ipynb`, `reports/`)
- [x] Documentation (this README)

## Credits
- Detection dataset: Roboflow "drones-and-birds" export (CC BY 4.0).
- Models: Keras Applications (MobileNetV2, EfficientNetB0) and Ultralytics YOLOv8.
