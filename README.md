# 🔒 Face Mask Detector

A deep learning project that detects whether a person's face is **covered** (mask, helmet, sunglasses, face paint, etc.) or **clear** (bare face), using a custom Convolutional Neural Network trained on 11 image categories.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py
```

Trains the CNN on the dataset and saves:
- `model/mask_detector.h5` — trained model weights
- `model/training_metrics.png` — accuracy & loss curves

### 3. Run the Web App

```bash
streamlit run app.py
```

Opens a browser UI where you can upload an image and get an instant prediction.

### 4. CLI Prediction (Optional)

```bash
python predict.py <path_to_image>
```

Example:
```bash
python predict.py dataset/with_mask/img001.jpg
```

---

## 📁 Project Structure

```
face_mask_detector/
├── dataset/                    # Training images (11 categories)
│   ├── with_mask/              # → Label 1 (Covered)
│   ├── fullmask/               # → Label 1 (Covered)
│   ├── covered/                # → Label 1 (Covered)
│   ├── eyecover/               # → Label 1 (Covered)
│   ├── facepaint/              # → Label 1 (Covered)
│   ├── helmet/                 # → Label 1 (Covered)
│   ├── sunglasses/             # → Label 1 (Covered)
│   ├── without_mask/           # → Label 0 (Clear)
│   ├── no_eyewear/             # → Label 0 (Clear)
│   ├── no_facewear/            # → Label 0 (Clear)
│   └── no_headwear/            # → Label 0 (Clear)
├── model/
│   ├── mask_detector.h5        # Trained Keras model
│   └── training_metrics.png    # Training plots
├── train.py                    # Training pipeline
├── predict.py                  # CLI inference tool
├── app.py                      # Streamlit web application
├── requirements.txt            # Python dependencies
├── PROJECT_REVIEW.md           # Full technical review
└── README.md                   # This file
```

---

## 🧠 How It Works

### Model Architecture

A custom **4-block CNN** with built-in data augmentation:

```
Input (100×100×3)
  ↓ RandomFlip / RandomRotation / RandomZoom (augmentation)
  ↓ Conv2D(32) → BatchNorm → MaxPool
  ↓ Conv2D(64) → BatchNorm → MaxPool
  ↓ Conv2D(128) → BatchNorm → MaxPool
  ↓ Conv2D(256) → BatchNorm → MaxPool
  ↓ Flatten → Dense(128, ReLU) → Dropout(0.5)
  ↓ Dense(1, Sigmoid) → prediction in [0, 1]
```

- Output **> 0.5** → 🔒 **Face Covered**
- Output **≤ 0.5** → 🔓 **Face Clear**

### Training Configuration

| Setting | Value |
|---|---|
| Image size | 100 × 100 px |
| Epochs | 15 |
| Batch size | 32 |
| Train / Test split | 80% / 20% |
| Loss function | Binary Cross-Entropy |
| Optimizer | Adam |

---

## 🛠️ Tech Stack

| Technology | Role |
|---|---|
| TensorFlow / Keras | CNN model |
| OpenCV | Image reading & preprocessing |
| Pillow | Image handling in Streamlit |
| NumPy | Array operations |
| Scikit-learn | Train/test split |
| Matplotlib | Training metrics plot |
| Streamlit | Web application UI |

---

## 📊 Dataset Label Mapping

| Category | Label |
|---|---|
| with_mask, fullmask, covered, eyecover, facepaint, helmet, sunglasses | 1 — Covered |
| without_mask, no_eyewear, no_facewear, no_headwear | 0 — Clear |

---

## 📄 Documentation

See [PROJECT_REVIEW.md](PROJECT_REVIEW.md) for a full technical breakdown including:
- Detailed function explanations
- CNN architecture diagram
- Algorithm flow
- Strengths & areas for improvement
