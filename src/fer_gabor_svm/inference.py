from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import joblib
import numpy as np

from .config import IMAGE_SIZE, MODEL_PATH
from .dataset import load_image
from .features import extract_gabor_features


def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train the model first using 'python run.py train'."
        )
    return joblib.load(MODEL_PATH)


def predict_emotion(image: np.ndarray, artifact=None) -> Tuple[str, float]:
    if artifact is None:
        artifact = load_artifact()
    filters = artifact["filters"]
    class_names = artifact["class_names"]
    model = artifact["model"]

    resized = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    feature_vector = extract_gabor_features(resized, filters).reshape(1, -1)

    prediction = model.predict(feature_vector)[0]
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(feature_vector)[0]
        confidence = float(np.max(probabilities))
    else:
        decision = model.decision_function(feature_vector)
        decision = np.atleast_2d(decision)
        shifted = decision - np.max(decision, axis=1, keepdims=True)
        scores = np.exp(shifted)
        probabilities = scores / np.sum(scores, axis=1, keepdims=True)
        confidence = float(np.max(probabilities))

    return class_names[prediction], confidence


def load_face_cascades() -> List[cv2.CascadeClassifier]:
    cascade_names = [
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
    ]
    cascades = []
    for name in cascade_names:
        cascade_path = cv2.data.haarcascades + name
        cascade = cv2.CascadeClassifier(cascade_path)
        if not cascade.empty():
            cascades.append(cascade)
    if not cascades:
        raise RuntimeError("Failed to load OpenCV Haar face cascades.")
    return cascades


def smooth_rect(previous_rect, current_rect, alpha: float = 0.7):
    if previous_rect is None:
        return current_rect
    px, py, pw, ph = previous_rect
    cx, cy, cw, ch = current_rect
    return (
        int(alpha * px + (1 - alpha) * cx),
        int(alpha * py + (1 - alpha) * cy),
        int(alpha * pw + (1 - alpha) * cw),
        int(alpha * ph + (1 - alpha) * ch),
    )


def expand_rect(rect, shape, pad_ratio: float = 0.18):
    x, y, w, h = rect
    pad = int(max(w, h) * pad_ratio)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(shape[1], x + w + pad)
    y1 = min(shape[0], y + h + pad)
    return x0, y0, x1, y1


def detect_faces(gray: np.ndarray, cascades: List[cv2.CascadeClassifier], min_size=(60, 60)):
    for cascade in cascades:
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=6,
            minSize=min_size,
        )
        if len(faces) > 0:
            return faces
    return []


def detect_largest_face(frame: np.ndarray, cascades: List[cv2.CascadeClassifier], previous_rect=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = []
    if previous_rect is not None:
        x, y, w, h = previous_rect
        search_pad = int(max(w, h) * 0.5)
        x0 = max(0, x - search_pad)
        y0 = max(0, y - search_pad)
        x1 = min(gray.shape[1], x + w + search_pad)
        y1 = min(gray.shape[0], y + h + search_pad)
        roi = gray[y0:y1, x0:x1]
        roi_faces = detect_faces(roi, cascades, min_size=(50, 50))
        if len(roi_faces) > 0:
            faces = [(fx + x0, fy + y0, fw, fh) for fx, fy, fw, fh in roi_faces]

    if len(faces) == 0:
        faces = detect_faces(gray, cascades, min_size=(60, 60))

    if len(faces) == 0:
        return None, gray

    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    return (x, y, w, h), gray


def open_webcam():
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
        cap.release()
    raise RuntimeError("Unable to access webcam.")


def run_webcam() -> None:
    artifact = load_artifact()
    cascades = load_face_cascades()
    cap = open_webcam()
    last_prediction = "No face"
    last_confidence = 0.0
    frame_count = 0
    previous_rect = None
    missing_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        face_rect, gray = detect_largest_face(frame, cascades, previous_rect=previous_rect)
        if face_rect is not None:
            previous_rect = smooth_rect(previous_rect, face_rect)
            x, y, w, h = previous_rect
            x0, y0, x1, y1 = expand_rect((x, y, w, h), gray.shape)
            face = gray[y0:y1, x0:x1]
            missing_frames = 0

            # Predict every few frames to keep the webcam responsive.
            if frame_count % 4 == 0:
                last_prediction, last_confidence = predict_emotion(face, artifact=artifact)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.putText(
                frame,
                f"{last_prediction} ({last_confidence:.2f})",
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        else:
            missing_frames += 1
            if previous_rect is not None and missing_frames <= 8:
                x, y, w, h = previous_rect
                x0, y0, x1, y1 = expand_rect((x, y, w, h), gray.shape)
                cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 180, 255), 2)
                cv2.putText(
                    frame,
                    f"Tracking last face: {last_prediction} ({last_confidence:.2f})",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 180, 255),
                    2,
                )
            else:
                previous_rect = None
            cv2.putText(
                frame,
                "No face detected",
                (20, 70 if previous_rect is None else 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 220, 255),
                2,
            )

        cv2.imshow("Emotion Recognition", frame)
        frame_count += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main(image_path: Optional[str] = None, use_webcam: bool = False) -> None:
    if use_webcam:
        run_webcam()
        return

    if not image_path:
        raise ValueError("An image path must be provided for prediction mode.")

    image = load_image(Path(image_path))
    label, confidence = predict_emotion(image)
    print(f"Predicted emotion: {label}")
    print(f"Confidence: {confidence:.4f}")
