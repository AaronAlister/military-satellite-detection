import os
import json
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "SkyFusion")

def convert_coco_to_yolo(coco_json_path, output_label_dir):
    os.makedirs(output_label_dir, exist_ok=True)
    with open(coco_json_path, 'r') as f:
        coco = json.load(f)

    # Map image id -> (file_name, width, height)
    img_info = {}
    for img in coco['images']:
        img_info[img['id']] = (img['file_name'], img['width'], img['height'])

    # Map category id -> 0-based index
    cat_map = {}
    for idx, cat in enumerate(coco['categories']):
        cat_map[cat['id']] = idx

    # Group annotations by image id
    ann_by_img = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        if img_id not in ann_by_img:
            ann_by_img[img_id] = []
        ann_by_img[img_id].append(ann)

    for img_id, anns in tqdm(ann_by_img.items(), desc=f"Converting {os.path.basename(coco_json_path)}"):
        fname, img_w, img_h = img_info[img_id]
        label_fname = os.path.splitext(fname)[0] + ".txt"
        label_path = os.path.join(output_label_dir, label_fname)
        with open(label_path, 'w') as out:
            for ann in anns:
                cat_idx = cat_map[ann['category_id']]
                x, y, w, h = ann['bbox']
                # Convert COCO bbox (x,y,width,height) to YOLO format (x_center, y_center, width, height)
                x_center = (x + w/2) / img_w
                y_center = (y + h/2) / img_h
                w_norm = w / img_w
                h_norm = h / img_h
                out.write(f"{cat_idx} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
    print(f"Labels saved to {output_label_dir}")

if __name__ == "__main__":
    for split in ['train', 'valid', 'test']:
        coco_json = os.path.join(DATA_DIR, split, "_annotations.coco.json")
        if os.path.exists(coco_json):
            label_dir = os.path.join(DATA_DIR, split, "labels")
            convert_coco_to_yolo(coco_json, label_dir)
        else:
            print(f"No COCO file for {split}")