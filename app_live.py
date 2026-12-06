import os
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ======================= Settings =======================
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

MODELS = {
    "objects": "Models/efficientdet_lite0.tflite",
    "gestures": "Models/gesture_recognizer.task",
    "face": "Models/face_landmarker.task",
    "pose": "Models/pose_landmarker_lite.task",
}

# Emotion thresholds (tune these if detection is too sensitive or too weak)
SMILE_T = 0.5
SURPRISE_JAW_T = 0.4
SURPRISE_BROW_T = 0.4
ANGRY_T = 0.5
SAD_T = 0.35
EYES_CLOSED_T = 0.6

GREEN = (0, 255, 0)
RED = (255, 60, 60)
BLUE = (80, 160, 255)
YELLOW = (255, 220, 0)
WHITE = (255, 255, 255)

# Gesture names returned by the model -> text shown on screen
GESTURE_LABELS = {
    "Thumb_Up": "LIKE",
    "Thumb_Down": "DISLIKE",
    "Victory": "PEACE",
    "Open_Palm": "OPEN PALM",
    "Closed_Fist": "FIST",
    "Pointing_Up": "POINTING UP",
    "ILoveYou": "I LOVE YOU",
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
    (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31),
    (27, 31), (28, 30), (30, 32), (28, 32), (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
]


# ======================= Helper functions =======================
def put_text(img, text, org, color=GREEN, scale=0.7, thickness=2):
    """Draw text with a black outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def to_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)


def draw_landmarks(img, landmarks, connections, color, point_color=WHITE, radius=3):
    h, w = img.shape[:2]
    pts = [to_px(lm, w, h) for lm in landmarks]
    for a, b in connections:
        cv2.line(img, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(img, p, radius, point_color, -1)


def draw_objects(img, result):
    for det in result.detections:
        bbox = det.bounding_box
        start = (bbox.origin_x, bbox.origin_y)
        end = (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height)
        cv2.rectangle(img, start, end, GREEN, 3)
        cat = det.categories[0]
        text = f"{cat.category_name} ({cat.score:.2f})"
        put_text(img, text, (bbox.origin_x + 5, bbox.origin_y + 22), GREEN, 0.6, 1)


def draw_hands(img, result):
    h, w = img.shape[:2]
    for i, landmarks in enumerate(result.hand_landmarks):
        draw_landmarks(img, landmarks, HAND_CONNECTIONS, BLUE, YELLOW)
        if result.gestures and i < len(result.gestures) and result.gestures[i]:
            g = result.gestures[i][0]
            if g.category_name != "None":
                label = GESTURE_LABELS.get(g.category_name, g.category_name)
                top = min(to_px(lm, w, h)[1] for lm in landmarks)
                left = min(to_px(lm, w, h)[0] for lm in landmarks)
                put_text(img, f"{label} ({g.score:.2f})", (left, max(top - 10, 20)), YELLOW, 0.8)


def get_emotion(blendshapes):
    """Convert face blendshape scores into a simple emotion label.
    This is an estimate, not an exact science."""
    s = {b.category_name: b.score for b in blendshapes}
    smile = (s.get("mouthSmileLeft", 0) + s.get("mouthSmileRight", 0)) / 2
    frown = (s.get("mouthFrownLeft", 0) + s.get("mouthFrownRight", 0)) / 2
    brow_up = s.get("browInnerUp", 0)
    brow_down = (s.get("browDownLeft", 0) + s.get("browDownRight", 0)) / 2
    jaw_open = s.get("jawOpen", 0)
    blink = (s.get("eyeBlinkLeft", 0) + s.get("eyeBlinkRight", 0)) / 2
    sad_score = frown * 0.6 + brow_up * 0.4

    if smile > SMILE_T:
        return "SMILE", GREEN
    if jaw_open > SURPRISE_JAW_T and brow_up > SURPRISE_BROW_T:
        return "SURPRISED", YELLOW
    if brow_down > ANGRY_T:
        return "ANGRY", RED
    if sad_score > SAD_T:
        return "SAD", BLUE
    if blink > EYES_CLOSED_T:
        return "EYES CLOSED", WHITE
    return "NEUTRAL", WHITE


def draw_faces(img, result):
    h, w = img.shape[:2]
    for i, landmarks in enumerate(result.face_landmarks):
        if result.face_blendshapes and i < len(result.face_blendshapes):
            text, color = get_emotion(result.face_blendshapes[i])
            xs = [to_px(lm, w, h)[0] for lm in landmarks]
            ys = [to_px(lm, w, h)[1] for lm in landmarks]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            put_text(img, text, (x1, max(y1 - 10, 20)), color, 0.9)


def draw_pose(img, result):
    for landmarks in result.pose_landmarks:
        draw_landmarks(img, landmarks, POSE_CONNECTIONS, GREEN, RED, 4)
        # Raised hand: wrist is above the shoulder
        raised = []
        if landmarks[15].visibility > 0.5 and landmarks[15].y < landmarks[11].y:
            raised.append("HAND")
        if landmarks[16].visibility > 0.5 and landmarks[16].y < landmarks[12].y:
            raised.append("HAND")
        if raised:
            put_text(img, "HAND RAISED!", (10, img.shape[0] - 20), YELLOW, 1.0, 2)


# ======================= Load models =======================
missing = [p for p in MODELS.values() if not os.path.exists(p)]
if missing:
    print("Missing model files:")
    for p in missing:
        print("  -", p)
    print("Download them first (see the PowerShell commands).")
    raise SystemExit(1)

print("Loading models...🕰️")
VIDEO = vision.RunningMode.VIDEO

object_detector = vision.ObjectDetector.create_from_options(
    vision.ObjectDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=MODELS["objects"]),
        running_mode=VIDEO,
        score_threshold=0.5,
    )
)
gesture_recognizer = vision.GestureRecognizer.create_from_options(
    vision.GestureRecognizerOptions(
        base_options=python.BaseOptions(model_asset_path=MODELS["gestures"]),
        running_mode=VIDEO,
        num_hands=2,
    )
)
face_landmarker = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODELS["face"]),
        running_mode=VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )
)
pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODELS["pose"]),
        running_mode=VIDEO,
    )
)
print("Models loaded successfully! ✅")

# ======================= Camera =======================
print("Starting webcam...📷")
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    raise SystemExit(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
print("Webcam started successfully! ✅")

# Each feature can be toggled on/off with a key
enabled = {"objects": True, "hands": True, "face": True, "pose": False}
KEYS = {"o": "objects", "h": "hands", "f": "face", "p": "pose"}

start_time = time.time()
last_ts = -1
fps = 0.0
prev = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break
    frame = cv2.flip(frame, 1)  # Mirror the image

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # Timestamps must be strictly increasing in VIDEO mode
    ts = int((time.time() - start_time) * 1000)
    if ts <= last_ts:
        ts = last_ts + 1
    last_ts = ts

    out = rgb.copy()

    if enabled["objects"]:
        draw_objects(out, object_detector.detect_for_video(mp_image, ts))
    if enabled["pose"]:
        draw_pose(out, pose_landmarker.detect_for_video(mp_image, ts))
    if enabled["hands"]:
        draw_hands(out, gesture_recognizer.recognize_for_video(mp_image, ts))
    if enabled["face"]:
        draw_faces(out, face_landmarker.detect_for_video(mp_image, ts))

    # FPS (smoothed)
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
    prev = now

    status = " ".join(f"[{k}]{n}:{'ON' if enabled[n] else 'off'}" for k, n in KEYS.items())
    put_text(out, f"FPS: {fps:.0f}", (10, 25), GREEN, 0.7, 2)
    put_text(out, status, (10, 50), WHITE, 0.5, 1)
    put_text(out, "s: screenshot | q: quit", (10, 72), WHITE, 0.5, 1)

    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    cv2.imshow("MediaPipe Live", bgr)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        print("Quitting...")
        break
    elif chr(key) in KEYS:
        name = KEYS[chr(key)]
        enabled[name] = not enabled[name]
    elif key == ord("s"):
        fname = f"screenshot_{int(time.time())}.png"
        cv2.imwrite(fname, bgr)
        print(f"Saved {fname}")

cap.release()
cv2.destroyAllWindows()
object_detector.close()
gesture_recognizer.close()
face_landmarker.close()
pose_landmarker.close()

print("Webcam released and all windows closed. ✅")
print("Done!✅")