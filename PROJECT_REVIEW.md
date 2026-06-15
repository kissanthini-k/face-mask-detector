# 🔒 Face Mask Detector — Full Project Review

## Project Overview

This is a **binary image classification** project that detects whether a person's face is **covered** (by a mask, helmet, sunglasses, face paint, etc.) or **clear** (no face covering). It is a complete end-to-end deep learning pipeline with three distinct stages: **data preparation & training**, **CLI-based prediction**, and a **Streamlit web UI**.

---

## 📁 Project Structure

```
face_mask_detector/
├── dataset/                    # Training images (11 categories)
│   ├── covered/
│   ├── eyecover/
│   ├── facepaint/
│   ├── fullmask/
│   ├── helmet/
│   ├── no_eyewear/
│   ├── no_facewear/
│   ├── no_headwear/
│   ├── sunglasses/
│   ├── with_mask/
│   └── without_mask/
├── model/
│   ├── mask_detector.h5        # Saved trained Keras model (~10.5 MB)
│   └── training_metrics.png    # Accuracy & loss curve plot
├── train.py                    # Model training script
├── predict.py                  # CLI prediction script
├── app.py                      # Streamlit web application
├── requirements.txt            # Project dependencies
├── PROJECT_REVIEW.md           # This file
└── README.md                   # Project readme
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Language** | Python 3.x | All scripts |
| **Deep Learning** | TensorFlow / Keras | CNN model building, training, inference |
| **Image Processing** | OpenCV (cv2) | Reading, resizing, color conversion |
| **Image Handling (UI)** | Pillow (PIL) | Opening uploads in Streamlit |
| **Numerical Computing** | NumPy | Array operations, normalization |
| **Data Splitting** | Scikit-learn | train_test_split |
| **Visualization** | Matplotlib | Plotting training metrics |
| **Web App** | Streamlit | Browser-based UI for prediction |
| **Model Persistence** | Keras .h5 format | Save and reload trained model |

---

## 📦 Modules & Files

---

### 1. train.py — Training Pipeline

This is the **core ML script** that loads data, builds the CNN, trains it, and saves the model.

#### load_data(data_dir) — Data Loading & Preprocessing

Steps:
1. **Category Mapping** — Maps all 11 dataset folders into 2 binary classes:
   - Label = 1 (Covered): covered, eyecover, facepaint, fullmask, helmet, sunglasses, with_mask
   - Label = 0 (Clear): without_mask, no_eyewear, no_facewear, no_headwear
2. **Image Reading** — Uses cv2.imread() to load each image from disk.
3. **Color Space Conversion** — Converts BGR → RGB using cv2.cvtColor().
4. **Resizing** — Resizes all images to a uniform 100×100 pixels.
5. **Normalization** — Divides pixel values by 255.0 to scale into [0, 1].
6. **Error Handling** — try/except skips corrupted or unreadable files.

#### build_model() — CNN Architecture

The model is a custom CNN using tf.keras.models.Sequential with Conv → BN → Pool pattern.

Architecture:
  Input (100×100×3)
  │
  DATA AUGMENTATION:
    RandomFlip("horizontal")
    RandomRotation(0.1)
    RandomZoom(0.1)
  │
  CONV BLOCK 1: Conv2D(32, 3×3, ReLU) → BatchNorm → MaxPool(2×2)
  CONV BLOCK 2: Conv2D(64, 3×3, ReLU) → BatchNorm → MaxPool(2×2)
  CONV BLOCK 3: Conv2D(128, 3×3, ReLU) → BatchNorm → MaxPool(2×2)
  CONV BLOCK 4: Conv2D(256, 3×3, ReLU) → BatchNorm → MaxPool(2×2)
  │
  Flatten → Dense(128, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)

Compilation:
  Loss     : binary_crossentropy
  Optimizer: adam
  Metrics  : accuracy

#### plot_metrics(history) — Training Visualization

Saves a 2-panel Matplotlib figure (model/training_metrics.png):
  - Left : Training accuracy vs. Validation accuracy per epoch
  - Right: Training loss vs. Validation loss per epoch

#### Training Config

| Parameter | Value | Meaning |
|---|---|---|
| test_size | 0.2 | 80/20 train-test split |
| random_state | 42 | Reproducible splits |
| epochs | 15 | Full passes over training data |
| batch_size | 32 | Images per gradient update |

---

### 2. predict.py — CLI Inference Script

Usage: python predict.py <path_to_image>

#### predict_image(model_path, image_path)

Pipeline:
  1. Load .h5 model
  2. cv2.imread → BGR to RGB → resize 100×100 → normalize → expand_dims
  3. model.predict() → scalar p in [0, 1]
  4. p > 0.5  → Face Covered (confidence = p × 100%)
     p <= 0.5 → Face Clear   (confidence = (1-p) × 100%)

---

### 3. app.py — Streamlit Web Application

Run: streamlit run app.py

#### load_keras_model(model_path, mtime) — Cached Model Loader
  - @st.cache_resource: model loaded once and reused across reruns
  - mtime as cache key: auto-reloads if model file changes on disk

#### preprocess_image(image) — Streamlit-Compatible Preprocessing
  - PIL image → convert('RGB') → resize 100×100 → normalize → expand_dims
  - Returns shape (1, 100, 100, 3)

#### main() — UI Entry Point
  1. Page config: title, icon, centered layout
  2. Custom CSS: dark mode, gradient heading, animated result cards
  3. Model loading with warning if .h5 not found
  4. File uploader: jpg, jpeg, png
  5. Centered image display (3-column layout)
  6. Spinner during inference
  7. Result card:
       🔒 Face Covered → blue gradient card + confidence %
       🔓 Face Clear   → green gradient card + confidence %

---

## 🧠 Algorithm Flow

TRAINING:
  Dataset (11 folders)
  → Binary label mapping (covered=1, clear=0)
  → Load, resize (100×100), normalize [0,1]
  → 80/20 train-test split
  → Data augmentation (flip, rotate, zoom) inside model
  → CNN forward pass + Binary Cross-Entropy loss + Adam optimizer
  → 15 epochs, batch size 32
  → Save mask_detector.h5 + training_metrics.png

INFERENCE:
  Input image
  → Preprocess (resize, normalize, expand dims)
  → model.predict() → p in [0,1]
  → p > 0.5  : Face Covered (confidence = p × 100%)
  → p <= 0.5 : Face Clear   (confidence = (1-p) × 100%)

---

## 📊 Dataset Categories & Label Mapping

| Folder | Assigned Label | Reasoning |
|---|---|---|
| with_mask | 1 (Covered) | Surgical / cloth mask |
| fullmask | 1 (Covered) | Full face mask |
| covered | 1 (Covered) | Generic face covering |
| eyecover | 1 (Covered) | Eyes covered |
| facepaint | 1 (Covered) | Painted face |
| helmet | 1 (Covered) | Helmet covering face |
| sunglasses | 1 (Covered) | Eyes obscured |
| without_mask | 0 (Clear) | Bare face |
| no_eyewear | 0 (Clear) | Bare face (no eyewear worn) |
| no_facewear | 0 (Clear) | Bare face (no face covering) |
| no_headwear | 0 (Clear) | Bare face (no headwear worn) |

---

## ✅ Strengths

- Data augmentation is inside the model (modern Keras practice — active only during training, not inference)
- BatchNormalization after every Conv layer for stable, faster convergence
- Dropout(0.5) guards against overfitting on the dense layer
- All 11 dataset folders are used — no_eyewear, no_facewear, no_headwear are label 0 (Clear)
- Cache-aware model loading in Streamlit (mtime cache key, auto-reloads on retrain)
- Broad definition of covered: helmets, face paint, sunglasses included
- Graceful error handling for missing/corrupted files and models

## ⚠️ Areas for Improvement

- No face detection pre-step: model classifies whole image, not a cropped face region
- No real-time webcam support: add st.camera_input() for live detection
- No class imbalance handling: consider class_weight in model.fit()
- Legacy .h5 format: use model.save('model/mask_detector.keras') for TF 2.x+
