import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ultralytics import YOLO
from utils import save_metrics

def evaluate(model_path, data_yaml):
    model = YOLO(model_path)
    metrics = model.val(data=data_yaml)
    results = {
        "mAP50_95": float(metrics.box.map),
        "mAP50": float(metrics.box.map50),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
    }
    save_metrics(results)
    print(f"mAP50-95: {results['mAP50_95']:.4f}")
    print(f"mAP50: {results['mAP50']:.4f}")
    return results

if __name__ == "__main__":
    evaluate("models/best.pt", "data/SkyFusion/data.yaml")