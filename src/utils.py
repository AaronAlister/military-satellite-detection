import os
import json
import cv2
import torch
from ultralytics import YOLO

def load_model(model_path="models/best.pt", device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(model_path).to(device)
    print(f"Model loaded on {device}")
    return model

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def save_plot(image_array, save_path):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10,10))
    plt.imshow(image_array)
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def save_metrics(metrics, path="outputs/metrics.json"):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {path}")