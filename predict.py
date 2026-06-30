import os
import sys
import argparse
from collections import deque
import cv2
import torch
from torchvision import transforms
from PIL import Image

from dataset import AGE_RANGES, GENDER_LABELS
from model import build_model

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(PROJECT_DIR, "output", "saved_models", "final_model_mobilenet_both.pt")
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
IMG_SIZE = 227

inference_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

BOX_COLOR  = (0, 255, 0)
LABEL_BG   = (0, 200, 0)
TEXT_COLOR = (255, 255, 255)


def load_model(model_path, device):
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found: {model_path}")
        sys.exit(1)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    arch = checkpoint.get("architecture", "mobilenet")
    task = checkpoint.get("task", "both")

    model = build_model(architecture=arch, task=task, device=str(device))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, task


def predict_face(model, face_img, device, task="both"):
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    tensor = inference_transform(Image.fromarray(face_rgb)).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)

    result = {}
    if task in ("gender", "both"):
        probs = torch.softmax(outputs["gender"], dim=1)[0]
        idx = probs.argmax().item()
        result["gender"] = GENDER_LABELS[idx]
        result["gender_conf"] = probs[idx].item()
    if task in ("age", "both"):
        probs = torch.softmax(outputs["age"], dim=1)[0]
        idx = probs.argmax().item()
        result["age"] = AGE_RANGES[idx]
        result["age_conf"] = probs[idx].item()

    return result


def annotate_frame(frame, faces, model, device, task):
    result_img = frame.copy()
    h, w = frame.shape[:2]
    results = []

    for (x, y, fw, fh) in faces:
        x1 = max(0, x - 20); y1 = max(0, y - 20)
        x2 = min(w, x + fw + 20); y2 = min(h, y + fh + 20)
        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        pred = predict_face(model, face_crop, device, task)
        results.append(pred)

        parts = []
        if "gender" in pred: parts.append(f"{pred['gender']} ({pred['gender_conf']:.0%})")
        if "age" in pred:    parts.append(f"{pred['age']} ({pred['age_conf']:.0%})")
        label = ", ".join(parts)

        cv2.rectangle(result_img, (x, y), (x + fw, y + fh), BOX_COLOR, 2)
        label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_y = max(y - 10, label_size[1] + 10)
        cv2.rectangle(result_img, (x, label_y - label_size[1] - 8),
                      (x + label_size[0] + 10, label_y + baseline), LABEL_BG, cv2.FILLED)
        cv2.putText(result_img, label, (x + 5, label_y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2, cv2.LINE_AA)

    return result_img, results


def process_image(image_path, model, face_cascade, device, task, output_path=None):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"ERROR: Could not read image: {image_path}")
        sys.exit(1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    print(f"[INFO] Detected {len(faces)} face(s)")

    result_img, results = annotate_frame(frame, faces, model, device, task)
    for i, r in enumerate(results):
        print(f"  Face {i+1}: {r.get('gender', '')} {r.get('age', '')}")

    if output_path:
        cv2.imwrite(output_path, result_img)
        print(f"[INFO] Saved to: {output_path}")
    else:
        cv2.imshow("Result", result_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def detect_cameras(max_check=10):
    cameras = []
    for i in range(max_check):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cameras.append((i, f"Camera {i} ({w}x{h})"))
            cap.release()
    return cameras


def select_camera():
    print("\n" + "=" * 50)
    print("  CAMERA SELECTION")
    print("=" * 50)
    print("\nScanning cameras...\n")

    cameras = detect_cameras()
    if not cameras:
        print("No cameras found!")
        sys.exit(1)

    if len(cameras) == 1:
        print(f"  Found: {cameras[0][1]}")
        return cameras[0][0]

    for i, (idx, name) in enumerate(cameras):
        print(f"  [{i+1}] {name}")

    print()
    while True:
        try:
            choice = int(input(f"Select (1-{len(cameras)}): ").strip())
            if 1 <= choice <= len(cameras):
                idx = cameras[choice-1][0]
                print(f"\n[INFO] Selected: {cameras[choice-1][1]}\n")
                return idx
        except (ValueError, EOFError):
            pass


def process_webcam(model, face_cascade, device, task, camera_id=0):
    print(f"[INFO] Starting camera {camera_id}... Press 'q' to quit.")
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        sys.exit(1)

    SMOOTH_FRAMES = 5
    BOX_ALPHA = 0.4
    DETECT_EVERY = 3
    TEMPERATURE = 0.5

    pred_history = deque(maxlen=SMOOTH_FRAMES)
    smooth_box = None
    last_faces = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % DETECT_EVERY == 0 or frame_count == 1:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detected = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=6,
                minSize=(70, 70), flags=cv2.CASCADE_SCALE_IMAGE
            )
            last_faces = detected if len(detected) > 0 else last_faces

        result_img = frame.copy()

        if len(last_faces) > 0:
            (x, y, fw, fh) = last_faces[0]

            if smooth_box is None:
                smooth_box = (float(x), float(y), float(fw), float(fh))
            else:
                sx, sy, sw, sh = smooth_box
                smooth_box = (
                    sx + BOX_ALPHA * (x - sx),
                    sy + BOX_ALPHA * (y - sy),
                    sw + BOX_ALPHA * (fw - sw),
                    sh + BOX_ALPHA * (fh - sh),
                )

            sx, sy, sw, sh = [int(v) for v in smooth_box]
            h, w = frame.shape[:2]
            face_crop = frame[max(0,sy-20):min(h,sy+sh+20), max(0,sx-20):min(w,sx+sw+20)]

            if face_crop.size > 0:
                face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                tensor = inference_transform(Image.fromarray(face_rgb)).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = model(tensor)

                frame_pred = {}
                if task in ("gender", "both"):
                    frame_pred["gender_probs"] = torch.softmax(outputs["gender"] / TEMPERATURE, dim=1)[0].cpu()
                if task in ("age", "both"):
                    frame_pred["age_probs"] = torch.softmax(outputs["age"] / TEMPERATURE, dim=1)[0].cpu()
                pred_history.append(frame_pred)

                parts = []
                if "gender_probs" in frame_pred:
                    avg_g = torch.stack([p["gender_probs"] for p in pred_history]).mean(0)
                    gi = avg_g.argmax().item()
                    parts.append(f"{GENDER_LABELS[gi]} ({avg_g[gi]:.0%})")
                if "age_probs" in frame_pred:
                    avg_a = torch.stack([p["age_probs"] for p in pred_history]).mean(0)
                    ai = avg_a.argmax().item()
                    parts.append(f"{AGE_RANGES[ai]} ({avg_a[ai]:.0%})")

                label = ", ".join(parts)
                cv2.rectangle(result_img, (sx, sy), (sx+sw, sy+sh), BOX_COLOR, 2)
                label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                label_y = max(sy - 10, label_size[1] + 10)
                cv2.rectangle(result_img, (sx, label_y - label_size[1] - 8),
                              (sx + label_size[0] + 10, label_y + baseline), LABEL_BG, cv2.FILLED)
                cv2.putText(result_img, label, (sx + 5, label_y - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_COLOR, 2, cv2.LINE_AA)
        else:
            smooth_box = None
            pred_history.clear()

        cv2.imshow("Gender & Age Detection - Press 'q' to quit", result_img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", "-i", help="Path to image (skip for webcam)")
    p.add_argument("--output", "-o", help="Save result image to path")
    p.add_argument("--model", "-m", default=DEFAULT_MODEL)
    p.add_argument("--camera", "-c", type=int, default=None, help="Camera index (skip to show menu)")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, task = load_model(args.model, device)
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

    if args.image:
        process_image(args.image, model, face_cascade, device, task, args.output)
    else:
        camera_id = args.camera if args.camera is not None else select_camera()
        process_webcam(model, face_cascade, device, task, camera_id=camera_id)


if __name__ == "__main__":
    main()
