import os
import cv2
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import load_model, ensure_dir, save_plot

def run_inference(model, img_dir, output_dir, conf=0.25, max_images=10):
    ensure_dir(output_dir)
    # Get list of image files and limit to max_images
    image_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    image_files = image_files[:max_images]  # take only first N
    
    for fname in image_files:
        img_path = os.path.join(img_dir, fname)
        results = model(img_path, conf=conf)
        for r in results:
            im_array = r.plot()
            im_array = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB)
            out_path = os.path.join(output_dir, f"std_{fname}")
            save_plot(im_array, out_path)
            print(f"Saved: {out_path}")

if __name__ == "__main__":
    model = load_model()
    run_inference(model, "data/SkyFusion/test", "outputs/detections", max_images=10)