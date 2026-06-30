"""
Gender and Age Detection using OpenCV Deep Learning.

This module detects faces in images or webcam streams and classifies each
detected face by gender (Male / Female) and age range using pre-trained
Caffe and TensorFlow models from the Adience benchmark.

Architecture:
  - Face Detection : TensorFlow-based SSD model (opencv_face_detector)
  - Gender Classification : Caffe CNN → 2 classes  (Male, Female)
  - Age Classification   : Caffe CNN → 8 classes  (age ranges)

Usage:
  # Single image
  python detect.py --image path/to/photo.jpg

  # Webcam (live)
  python detect.py

  # Save output instead of displaying
  python detect.py --image photo.jpg --output result.jpg

Author : Your Name
Dataset: Adience Benchmark (Eidinger, Enbar & Hassner, 2014)
License: MIT
"""

import os
import sys
import argparse
import cv2
import numpy as np

# ── Constants ────────────────────────────────────────────────────────────────

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Face detector files
FACE_PROTO = os.path.join(MODEL_DIR, "opencv_face_detector.pbtxt")
FACE_MODEL = os.path.join(MODEL_DIR, "opencv_face_detector_uint8.pb")

# Age classifier files
AGE_PROTO = os.path.join(MODEL_DIR, "age_deploy.prototxt")
AGE_MODEL = os.path.join(MODEL_DIR, "age_net.caffemodel")

# Gender classifier files
GENDER_PROTO = os.path.join(MODEL_DIR, "gender_deploy.prototxt")
GENDER_MODEL = os.path.join(MODEL_DIR, "gender_net.caffemodel")

# Mean values for the model (required for preprocessing)
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# Classification labels
AGE_RANGES = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)",
]
GENDER_LIST = ["Male", "Female"]

# Detection thresholds
CONFIDENCE_THRESHOLD = 0.7
PADDING = 20


# ── Helper Functions ─────────────────────────────────────────────────────────

def check_model_files() -> None:
    """Verify that all required model files exist."""
    required = [FACE_PROTO, FACE_MODEL, AGE_PROTO, AGE_MODEL, GENDER_PROTO, GENDER_MODEL]
    missing = [f for f in required if not os.path.isfile(f)]

    if missing:
        print("ERROR: Missing model file(s):")
        for f in missing:
            print(f"  - {os.path.basename(f)}")
        print("\nRun 'python download_models.py' to download them.")
        sys.exit(1)


def load_networks():
    """
    Load the three DNN networks used for detection and classification.

    Returns:
        tuple: (face_net, age_net, gender_net) — loaded cv2.dnn.Net objects.
    """
    print("[INFO] Loading neural networks...")
    face_net = cv2.dnn.readNet(FACE_MODEL, FACE_PROTO)
    age_net = cv2.dnn.readNet(AGE_MODEL, AGE_PROTO)
    gender_net = cv2.dnn.readNet(GENDER_MODEL, GENDER_PROTO)
    print("[INFO] All networks loaded successfully.")
    return face_net, age_net, gender_net


def highlight_faces(net, frame, conf_threshold=CONFIDENCE_THRESHOLD):
    """
    Detect faces in a frame using the DNN face detector.

    Args:
        net: The face detection network.
        frame: Input BGR image (numpy array).
        conf_threshold: Minimum confidence to consider a detection valid.

    Returns:
        result_img: Copy of the input frame with rectangles drawn around faces.
        face_boxes: List of [x1, y1, x2, y2] bounding boxes for detected faces.
    """
    result_img = frame.copy()
    h, w = result_img.shape[:2]

    # Create a blob and run forward pass
    blob = cv2.dnn.blobFromImage(
        result_img, 1.0, (300, 300),
        [104, 117, 123], True, False
    )
    net.setInput(blob)
    detections = net.forward()

    face_boxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            face_boxes.append([x1, y1, x2, y2])

            # Draw bounding box
            cv2.rectangle(
                result_img, (x1, y1), (x2, y2),
                (0, 255, 0), max(int(h / 150), 2)
            )

    return result_img, face_boxes


def classify_face(face_img, age_net, gender_net):
    """
    Classify a single face crop for gender and age.

    Args:
        face_img: Cropped face region (BGR numpy array).
        age_net: The age classification network.
        gender_net: The gender classification network.

    Returns:
        gender: Predicted gender string ("Male" or "Female").
        gender_conf: Confidence score for the gender prediction.
        age: Predicted age range string (e.g., "(25-32)").
        age_conf: Confidence score for the age prediction.
    """
    blob = cv2.dnn.blobFromImage(
        face_img, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False
    )

    # Gender prediction
    gender_net.setInput(blob)
    gender_preds = gender_net.forward()
    gender_idx = gender_preds[0].argmax()
    gender = GENDER_LIST[gender_idx]
    gender_conf = gender_preds[0][gender_idx]

    # Age prediction
    age_net.setInput(blob)
    age_preds = age_net.forward()
    age_idx = age_preds[0].argmax()
    age = AGE_RANGES[age_idx]
    age_conf = age_preds[0][age_idx]

    return gender, gender_conf, age, age_conf


def annotate_frame(frame, face_boxes, age_net, gender_net):
    """
    For each detected face, classify gender/age and annotate the frame.

    Args:
        frame: The original BGR frame.
        face_boxes: List of [x1, y1, x2, y2] bounding boxes.
        age_net: The age classification network.
        gender_net: The gender classification network.

    Returns:
        result_img: Annotated frame with labels drawn.
        results: List of dicts with detection results.
    """
    result_img = frame.copy()
    h, w = frame.shape[:2]
    results = []

    for box in face_boxes:
        # Extract face ROI with padding
        x1 = max(0, box[0] - PADDING)
        y1 = max(0, box[1] - PADDING)
        x2 = min(w - 1, box[2] + PADDING)
        y2 = min(h - 1, box[3] + PADDING)
        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            continue

        gender, gender_conf, age, age_conf = classify_face(face, age_net, gender_net)

        label = f"{gender}, {age}"
        results.append({
            "box": box,
            "gender": gender,
            "gender_confidence": float(gender_conf),
            "age": age,
            "age_confidence": float(age_conf),
        })

        # Draw bounding box
        cv2.rectangle(
            result_img, (box[0], box[1]), (box[2], box[3]),
            (0, 255, 0), max(int(h / 150), 2)
        )

        # Draw label background
        label_size, baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
        )
        y_label = max(box[1] - 10, label_size[1] + 10)
        cv2.rectangle(
            result_img,
            (box[0], y_label - label_size[1] - 10),
            (box[0] + label_size[0] + 10, y_label + baseline - 5),
            (0, 255, 0), cv2.FILLED,
        )
        cv2.putText(
            result_img, label,
            (box[0] + 5, y_label - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA,
        )

        print(f"  -> {label}  (gender: {gender_conf:.1%}, age: {age_conf:.1%})")

    return result_img, results


# ── Main Entry Points ────────────────────────────────────────────────────────

def process_image(image_path, face_net, age_net, gender_net, output_path=None):
    """
    Process a single image file.

    Args:
        image_path: Path to the input image.
        face_net, age_net, gender_net: Loaded DNN networks.
        output_path: Optional path to save the result image.
    """
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"ERROR: Could not read image: {image_path}")
        sys.exit(1)

    print(f"[INFO] Processing: {image_path}")
    _, face_boxes = highlight_faces(face_net, frame)

    if not face_boxes:
        print("[WARN] No faces detected in the image.")
    else:
        print(f"[INFO] Detected {len(face_boxes)} face(s):")

    result_img, results = annotate_frame(frame, face_boxes, age_net, gender_net)

    if output_path:
        cv2.imwrite(output_path, result_img)
        print(f"[INFO] Result saved to: {output_path}")
    else:
        cv2.imshow("Gender & Age Detection", result_img)
        print("[INFO] Press any key to close the window.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_webcam(face_net, age_net, gender_net):
    """
    Process live webcam stream.

    Args:
        face_net, age_net, gender_net: Loaded DNN networks.
    """
    print("[INFO] Starting webcam... Press 'q' to quit.")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        sys.exit(1)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to grab frame. Exiting.")
            break

        _, face_boxes = highlight_faces(face_net, frame)
        result_img, _ = annotate_frame(frame, face_boxes, age_net, gender_net)

        cv2.imshow("Gender & Age Detection (Press 'q' to quit)", result_img)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Webcam released.")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Detect gender and age from faces in images or webcam.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python detect.py --image photo.jpg
  python detect.py --image photo.jpg --output result.jpg
  python detect.py                        # webcam mode
        """,
    )
    parser.add_argument(
        "--image", "-i",
        type=str,
        help="Path to input image. If omitted, webcam is used.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Path to save the result image (optional).",
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    check_model_files()
    face_net, age_net, gender_net = load_networks()

    if args.image:
        process_image(args.image, face_net, age_net, gender_net, args.output)
    else:
        process_webcam(face_net, age_net, gender_net)


if __name__ == "__main__":
    main()
