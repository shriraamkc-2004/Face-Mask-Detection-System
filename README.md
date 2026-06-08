# MaskGuard — Real-Time Face Mask Detector

A real-time face mask detection system that uses your webcam to instantly detect faces and classify them as **wearing a mask** or **not wearing a mask**, with confidence scores displayed live on screen.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)

---

## How It Works

```
Webcam Frame (live)
    │
    ▼
Face Detection ── OpenCV DNN (ResNet-10 SSD)
    │  locates every face → bounding box coordinates
    ▼
Mask Classification ── MobileNetV2 (fine-tuned)
    │  each face → mask_on or no_mask + confidence %
    ▼
MaskGuard HUD Overlay
    │  corner boxes + label tags + confidence bars
    ▼
Live Display (OpenCV window)
```

**Detection pipeline per frame:**
1. Read frame from webcam and mirror-flip it
2. Run ResNet-10 SSD to locate all faces
3. Crop each face, resize to 224x224, preprocess
4. Pass through MobileNetV2 classifier
5. Draw corner-accent bounding boxes with labels and confidence bars
6. Render HUD with FPS ring, face counts, status indicators

---

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| Webcam capture | OpenCV (MSMF) | Read live video frames |
| Face detection | OpenCV DNN + ResNet-10 SSD | Locate faces in each frame |
| Mask classification | TensorFlow / Keras MobileNetV2 | Predict mask / no mask |
| Model training | Transfer learning + ImageDataGenerator | Fine-tune on mask dataset |
| Data split | scikit-learn | Stratified train/test split |
| Runtime | Python venv | Isolated dependencies |

---

## Project Structure

```
Face-Mask-Detection-System/
├── detect.py               ← Live webcam detection (run this)
├── train_model.py          ← Train the model (run once)
├── test_camera.py          ← Find your correct camera index
├── requirements.txt        ← Python dependencies
├── mask_detector.keras     ← Trained model (created after training)
├── label_map.txt           ← Label mapping (created after training)
├── dataset/                ← Image dataset
│   ├── with_mask/
│   └── without_mask/
└── face_detector/          ← OpenCV DNN weights (auto-downloaded)
    ├── deploy.prototxt
    └── res10_300x300_ssd_iter_140000.caffemodel
```

---

## Setup & Installation

### Prerequisites

- **Python 3.10+**
- A working webcam
- ~500 MB free disk space (for TensorFlow + dataset)

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Face-Mask-Detection-System.git
cd Face-Mask-Detection-System
```

### Step 2 — Create a virtual environment

```bash
python -m venv venv

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Windows (CMD)
venv\Scripts\activate.bat

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Train the model (one time only)

```bash
python train_model.py
```

This will:
- Download the face mask dataset automatically (if not already present)
- Load and preprocess all images using OpenCV
- Train MobileNetV2 for 20 epochs with data augmentation
- Run a sanity check on test samples
- Save the trained model as `mask_detector.keras`

Training takes approximately **5–10 minutes** on CPU.

### Step 5 — Run live detection

```bash
python detect.py
```

A window titled **MaskGuard — Face Mask Detector** will open with your live camera feed.

---

## Controls

| Key | Action |
|---|---|
| `Q` | Quit the detector |
| `S` | Save a screenshot of the current frame |

---

## UI Features (MaskGuard v2)

The detection overlay includes a modern heads-up display:

- **Corner-accent bounding boxes** — clean L-shaped corners with a soft glow
- **Label tags** — coloured tags showing `Mask On` or `No Mask` with confidence percentage
- **Confidence bars** — thin progress bars beneath each label
- **FPS ring** — circular gauge in the HUD that changes colour based on performance
- **Status indicators** — live dots showing camera and detection state
- **Session timer** — elapsed time counter in the top-right corner
- **Startup animation** — brief splash screen with progress bar before detection begins

### Detection colours

| Label | Colour | Meaning |
|---|---|---|
| `Mask On` | Green | Face is wearing a mask |
| `No Mask` | Red | Face is not wearing a mask |

---

## Camera Troubleshooting

If `detect.py` cannot open your webcam, run the camera scanner:

```bash
python test_camera.py
```

It will test indices 0–4 and report which one works. Then update `CAMERA_INDEX` at the top of `detect.py`:

```python
CAMERA_INDEX = 0   # change to your working index
```

---

## Model Details

| Property | Value |
|---|---|
| Base model | MobileNetV2 (ImageNet weights) |
| Input size | 224 x 224 x 3 |
| Output | 2 classes (with_mask / without_mask) |
| Optimizer | Adam (lr = 1e-4) |
| Epochs | 20 |
| Batch size | 32 |
| Augmentation | Rotation, zoom, flip, shift, shear |

### Label mapping

```
Index 0  =  with_mask    ->  Green box
Index 1  =  without_mask ->  Red box
```

---

## Common Issues

**Wrong camera / black screen**
Run `python test_camera.py` and set `CAMERA_INDEX` to the working index.

**Model predicts wrong labels**
Delete `mask_detector.keras` and retrain:
```bash
del mask_detector.keras
python train_model.py
```

**Images fail to load during training**
The project uses OpenCV (`cv2.imdecode`) instead of PIL for image loading, which handles Windows file paths correctly.

---

## Dependencies

```
opencv-python
numpy
tensorflow
scikit-learn
```

---

## License

MIT License — free to use, modify, and distribute.
