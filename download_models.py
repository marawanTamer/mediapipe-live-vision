"""Download the MediaPipe model files needed by app_live.py into the Models/ folder."""

import os
import urllib.request

MODELS_DIR = "Models"

MODELS = {
    "efficientdet_lite0.tflite": (
        "https://storage.googleapis.com/mediapipe-models/object_detector/"
        "efficientdet_lite0/float32/latest/efficientdet_lite0.tflite"
    ),
    "gesture_recognizer.task": (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
        "gesture_recognizer/float16/latest/gesture_recognizer.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
}


def download(name, url):
    path = os.path.join(MODELS_DIR, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"[skip] {name} already exists")
        return True

    print(f"[download] {name} ...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as e:
        print(f"[error] Could not download {name}: {e}")
        if os.path.exists(path):
            os.remove(path)
        return False

    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"[ok] {name} ({size_mb:.1f} MB)")
    return True


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    results = [download(name, url) for name, url in MODELS.items()]

    if all(results):
        print("\nAll models are ready. Run: python app_live.py")
    else:
        print("\nSome downloads failed. Check your internet connection and run this script again.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
