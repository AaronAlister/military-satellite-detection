import folium
import cv2
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import load_model

def pixel_to_latlon(x, y, img_w, img_h, lat_min, lat_max, lon_min, lon_max):
    lat = lat_min + (y / img_h) * (lat_max - lat_min)
    lon = lon_min + (x / img_w) * (lon_max - lon_min)
    return lat, lon

def create_map(image_path, model, lat_range=(12.97, 12.98), lon_range=(77.59, 77.60), output_path="outputs/map.html"):
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    results = model(image_path, conf=0.25)[0]

    center_lat = (lat_range[0] + lat_range[1]) / 2
    center_lon = (lon_range[0] + lon_range[1]) / 2
    m = folium.Map(location=[center_lat, center_lon], zoom_start=18)

    class_names = ['vehicle', 'ship', 'aircraft']
    colors = {'vehicle': 'red', 'ship': 'blue', 'aircraft': 'green'}

    if results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            lat, lon = pixel_to_latlon(cx, cy, w, h, lat_range[0], lat_range[1], lon_range[0], lon_range[1])
            popup = f"{class_names[cls]} ({conf:.2f})"
            folium.Marker([lat, lon], popup=popup, icon=folium.Icon(color=colors[class_names[cls]], icon='info-sign')).add_to(m)

    m.save(output_path)
    print(f"Map saved to {output_path}")
    return m

if __name__ == "__main__":
    model = load_model()
    test_dir = "data/SkyFusion/test"
    test_images = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.png'))]
    if test_images:
        # Pick the first image from the first 10 (or whatever exists)
        test_img = os.path.join(test_dir, test_images[0])
        create_map(test_img, model)
    else:
        print("No test images found in data/SkyFusion/test")