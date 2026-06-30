"""
Download pre-trained model files for Gender & Age Detection.

This script downloads the required DNN model files:
  - Face detector (TensorFlow-based)
  - Age classifier (Caffe-based)
  - Gender classifier (Caffe-based)

Models are sourced from the original authors' public repositories.
"""

import os
import sys
import urllib.request
import hashlib

# ── Model file URLs ──────────────────────────────────────────────────────────

MODEL_FILES = {
    # Face detection model (OpenCV DNN)
    "opencv_face_detector.pbtxt": (
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/"
        "face_detector/opencv_face_detector.pbtxt"
    ),
    "opencv_face_detector_uint8.pb": (
        "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/"
        "opencv_face_detector_uint8.pb"
    ),
    # Age prediction model (Caffe)
    "age_deploy.prototxt": (
        "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/"
        "models/age_net/age_deploy.prototxt"  
    ),
    "age_net.caffemodel": (
        "https://drive.usercontent.google.com/download?id=1kiusFljZc9QfcIYdU2s7xrtWHTraHwmW&confirm=t"
    ),
    # Gender prediction model (Caffe)
    "gender_deploy.prototxt": (
        "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/"
        "models/gender_net/gender_deploy.prototxt"
    ),
    "gender_net.caffemodel": (
        "https://drive.usercontent.google.com/download?id=1W_moLzMlGiELyPxWiYQJ9KFaXroQ_PFA&confirm=t"
    ),
}

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def download_file(url: str, dest_path: str) -> None:
    """Download a file from a URL with a progress indicator."""
    filename = os.path.basename(dest_path)

    if os.path.exists(dest_path):
        print(f"  [SKIP] {filename} already exists.")
        return

    print(f"  [DOWN] {filename} ... ", end="", flush=True)
    try:
        urllib.request.urlretrieve(url, dest_path)
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"OK ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"FAILED\n         Error: {e}")
        # Clean up partial download
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise


def main():
    """Download all required model files."""
    print("=" * 60)
    print("  Gender & Age Detection — Model Downloader")
    print("=" * 60)
    print()

    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Model directory: {MODEL_DIR}\n")

    failed = []
    for filename, url in MODEL_FILES.items():
        dest = os.path.join(MODEL_DIR, filename)
        try:
            download_file(url, dest)
        except Exception:
            failed.append(filename)

    print()
    if failed:
        print(f"[!] {len(failed)} file(s) failed to download: {', '.join(failed)}")
        print("   You may need to download them manually.")
        print("   See README.md for manual download links.")
        sys.exit(1)
    else:
        print("[OK] All model files downloaded successfully!")
        print("   You can now run:  python detect.py --image <path_to_image>")


if __name__ == "__main__":
    main()
