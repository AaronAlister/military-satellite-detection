import os
import sys
# Add parent directory to path so utils can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from sahi.utils.cv import read_image
from utils import ensure_dir

def run_sahi(model_path, img_dir, output_dir, conf=0.25, max_images=10):
    ensure_dir(output_dir)
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=model_path,
        confidence_threshold=conf,
        device="cuda" if __import__('torch').cuda.is_available() else "cpu"
    )
    image_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png'))]
    image_files = image_files[:max_images]
    
    for fname in image_files:
        img_path = os.path.join(img_dir, fname)
        image = read_image(img_path)
        result = get_sliced_prediction(
            image,
            detection_model,
            slice_height=256,
            slice_width=256,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            postprocess_type="NMS"
        )
        result.export_visuals(output_dir=output_dir, file_name=f"sahi_{fname}")
        print(f"SAHI processed: {fname}")

if __name__ == "__main__":
    run_sahi("models/best.pt", "data/SkyFusion/test", "outputs/sahi_detections", max_images=10)