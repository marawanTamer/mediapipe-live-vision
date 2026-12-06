# 🎥 MediaPipe Live Vision

A real-time computer vision app that runs on your webcam and combines **four MediaPipe models** in one window: object detection, hand tracking with gesture recognition, face tracking with emotion estimation, and full-body pose tracking with raised-hand detection.

Built with Python, OpenCV, and the [MediaPipe Tasks API](https://ai.google.dev/edge/mediapipe/solutions/guide). Runs on CPU, no GPU needed.

![Demo](assets/demo.png)

---

## ✨ Features

| Feature | What it does |
|---|---|
| 🧍 **Object detection** | Detects everyday objects (people, phones, cups, chairs, and more) with bounding boxes and confidence scores (EfficientDet-Lite0) |
| ✋ **Hand tracking + gestures** | Draws the 21 hand landmarks for up to 2 hands and recognizes gestures such as 👍 LIKE, ✌️ PEACE, and ✊ FIST |
| 🙂 **Face emotion estimation** | Tracks the face and labels the expression: SMILE, SAD, SURPRISED, ANGRY, EYES CLOSED, or NEUTRAL |
| 🕺 **Pose tracking** | Draws the body skeleton (33 landmarks) and shows **HAND RAISED!** when your wrist goes above your shoulder |
| 🎛️ **Live toggles** | Turn any feature on or off while the app is running to save CPU |
| 📊 **FPS counter + screenshots** | See the real-time speed and save frames with one key |
| 🪞 **Mirror view** | The camera image is flipped so it behaves like a mirror |

---

## 🧠 How it works

```
Webcam frame
     │
     ├─ flip (mirror) ─ convert BGR → RGB ─ mp.Image
     │
     ├──► ObjectDetector      → bounding boxes + labels
     ├──► GestureRecognizer   → hand landmarks + gesture name
     ├──► FaceLandmarker      → face landmarks + 52 blendshape scores → emotion rules
     └──► PoseLandmarker      → body landmarks → raised-hand check
                │
                ▼
     Draw results with OpenCV ─► show window
```

All models run in MediaPipe's `VIDEO` running mode, which uses timestamps to track smoothly between frames instead of detecting from scratch every time.

---

## 📁 Project structure

```
mediapipe-live-vision/
├── app_live.py          # Main application
├── download_models.py   # Downloads the required model files into Models/
├── requirements.txt     # Python dependencies
├── README.md
├── LICENSE
├── .gitignore
├── assets/
│   └── demo.png         # Screenshot shown in this README
└── Models/              # Created by download_models.py (not tracked by git)
    ├── efficientdet_lite0.tflite
    ├── gesture_recognizer.task
    ├── face_landmarker.task
    └── pose_landmarker_lite.task
```

---

## 🧰 Requirements

- **Python 3.9 – 3.12** (3.11 recommended; MediaPipe does not publish wheels for every new Python release)
- A working **webcam**
- Windows, macOS, or Linux
- Python packages: `mediapipe`, `opencv-python`, `numpy` (see `requirements.txt`)

> ⚠️ Do **not** install TensorFlow in the same environment unless you need it. MediaPipe does not require it, and on some Windows machines a blocked TensorFlow DLL can crash the import (see [Troubleshooting](#-troubleshooting)).

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/mediapipe-live-vision.git
cd mediapipe-live-vision
```

### 2. Create a clean environment

**Using conda (recommended):**

```bash
conda create -n mp python=3.11 -y
conda activate mp
```

**Or using venv:**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the models

```bash
python download_models.py
```

This downloads about 40 MB of model files into the `Models/` folder. Files that already exist are skipped.

---

## ▶️ Usage

Run the app **from the project folder** (the model paths are relative):

```bash
python app_live.py
```

### Keyboard controls

| Key | Action |
|---|---|
| `o` | Toggle **o**bject detection |
| `h` | Toggle **h**and tracking and gestures |
| `f` | Toggle **f**ace and emotion |
| `p` | Toggle **p**ose tracking (off by default, it is the heaviest) |
| `s` | Save a **s**creenshot (`screenshot_<time>.png`) |
| `q` | **Q**uit |

### Supported hand gestures

| Gesture | Label on screen |
|---|---|
| 👍 Thumbs up | LIKE |
| 👎 Thumbs down | DISLIKE |
| ✌️ Victory | PEACE |
| ✋ Open palm | OPEN PALM |
| ✊ Closed fist | FIST |
| ☝️ Pointing up | POINTING UP |
| 🤟 I love you | I LOVE YOU |

### Emotions

Emotions are estimated from MediaPipe's face **blendshape** scores (how much the mouth is smiling, how raised the eyebrows are, and so on):

| Label | Rule of thumb |
|---|---|
| SMILE | Both mouth corners raised |
| SURPRISED | Jaw open and inner eyebrows raised |
| ANGRY | Eyebrows pulled down |
| SAD | Mouth corners down and inner eyebrows raised |
| EYES CLOSED | Both eyes blinking or closed |
| NEUTRAL | None of the above |

> **Note:** This is a simple rule-based estimate, not a trained emotion classifier. Smiles are detected reliably. Sad and angry are less accurate, and the app detects *sad-looking faces*, not tears. Please do not use it for anything serious.

### Tuning the thresholds

If a label is too sensitive or too weak for your face and lighting, change these values at the top of `app_live.py`:

```python
SMILE_T = 0.5
SURPRISE_JAW_T = 0.4
SURPRISE_BROW_T = 0.4
ANGRY_T = 0.5
SAD_T = 0.35
EYES_CLOSED_T = 0.6
```

Lower value = triggers more easily.

### Other settings

```python
CAMERA_INDEX = 0        # try 1 or 2 if you have several cameras
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
```

---

## 🛠️ Troubleshooting

**`ModuleNotFoundError: No module named 'mediapipe'`**
You are in the wrong environment. Activate the one where you installed the requirements, then run `pip install -r requirements.txt`.

**`ImportError: DLL load failed ... An Application Control policy has blocked this file`**
Windows is blocking a TensorFlow DLL that MediaPipe tries to import. Use a fresh environment (see [Installation](#-installation)) and do not install TensorFlow in it.

**`FileNotFoundError: Unable to open file at Models/...`**
The models are missing, or you ran the script from a different folder. Run `python download_models.py` and start the app from the project root.

**The camera does not open**
Change `CAMERA_INDEX` (0, 1, 2...), close other apps that use the camera (Zoom, Teams, the Camera app), and check your OS camera privacy permissions.

**The image looks mirrored or upside down**
The app already mirrors the image with `cv2.flip(frame, 1)`. Use `0` for a vertical flip or `-1` for both, or remove the line to see the raw camera image.

**Low FPS**
Turn off features you do not need with `o`, `h`, `f`, `p`, and lower `CAMERA_WIDTH` and `CAMERA_HEIGHT`.

**NumPy version errors after installing**
Try `pip install "numpy<2"`.

---

## 🗺️ Roadmap

- [ ] Eye-blink counter
- [ ] Draw in the air with the index finger
- [ ] Control the mouse or volume with hand gestures
- [ ] Record the annotated output to a video file
- [ ] Simple GUI with Streamlit
- [ ] Custom gesture training

Ideas and pull requests are welcome.

---

## 🧱 Tech stack

- [Python](https://www.python.org/)
- [MediaPipe Tasks](https://ai.google.dev/edge/mediapipe/solutions/guide) (Object Detector, Gesture Recognizer, Face Landmarker, Pose Landmarker)
- [OpenCV](https://opencv.org/)
- [NumPy](https://numpy.org/)

---

## 🙏 Credits

The models are provided by Google through MediaPipe and are released under the Apache 2.0 license. This project only uses them and does not modify them.

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
