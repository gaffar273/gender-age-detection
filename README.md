# Real-Time Multi-Task Gender and Age Detection

This repository implements a real-time deep learning pipeline for simultaneous gender and age classification from face images, optimized for laptop GPU deployment. The model is built using PyTorch and leverages transfer learning with MobileNetV2 to achieve fast inference suitable for live webcam streams.

## Features
* Multi-Task Learning: Single backbone network with two classification heads to concurrently predict gender (2 classes) and age range (8 classes).
* Real-Time Stream Optimization: Includes temporal prediction smoothing (rolling frame average) and Exponential Moving Average (EMA) bounding box interpolation to eliminate label flicker.
* Imbalance Mitigation: Addressed dataset class imbalance using inverse-frequency loss weighting, raising rare-class age classification accuracy significantly.
* Accelerated Training: Implemented Automatic Mixed Precision (AMP) and custom uint8 memory-caching to fully saturate GPU cores.
* Interactive CLI: Integrated auto-detection of available camera inputs for seamless external camera selection (e.g., DroidCam).

## Model Performance
Evaluated on the Adience Benchmark Dataset:
* Gender Classification Accuracy: 99.1%
* Age Classification Accuracy: 95.3%

Per-Class Age Range Accuracy:
* (0-2): 97%
* (4-6): 96%
* (8-12): 96%
* (15-20): 95%
* (25-32): 95%
* (38-43): 92%
* (48-53): 91%
* (60-100): 95%

## Requirements
To install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset
The model was trained and evaluated on the Adience Benchmark Gender and Age Classification dataset. The pipeline automatically downloads the benchmark using kagglehub if no local path is specified.

## Usage

### 1. Preprocess and Cache Dataset
Run the preprocessing script to download, clean, and cache the Adience dataset as a single binary cache file. This optimizes disk read times during training.
```bash
python preprocess.py
```

### 2. Training
Train the multi-task model with GPU acceleration:
```bash
python train.py --arch mobilenet --task both --epochs 40 --batch-size 64 --fine-tune-epochs 20
```

### 3. Evaluation
Generate detailed classification reports, confusion matrices, and per-class accuracy plots:
```bash
python evaluate.py --model output/saved_models/final_model_mobilenet_both.pt
```

### 4. Real-Time Inference
Run the interactive inference script to test on your webcam. The script will automatically scan your system and display a menu of available cameras to choose from.
```bash
python predict.py
```

For single image inference:
```bash
python predict.py --image path/to/image.jpg --output result.jpg
```
