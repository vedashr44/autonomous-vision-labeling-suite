import os
import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO

# ---------------- CONFIG ----------------
MODEL_PATH = r"C:\Users\vedas\road_scene_labelling\runs\detect\final_run\weights\best.pt"
DATA_DIR = r"C:\Users\vedas\road_scene_labelling\data"
IMAGE_DIR = os.path.join(DATA_DIR, "images", "train")
LABEL_DIR = os.path.join(DATA_DIR, "labels", "train")
OUTPUT_DIR = "visuals"
CSV_PATH = "verification_report.csv"
IOU_THRESHOLD = 0.2
# ---------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)
model = YOLO(MODEL_PATH)

def load_labels(label_path):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, x, y, w, h = map(float, parts)
            boxes.append([cls, x, y, w, h])
    return boxes

def convert_yolo_to_xyxy(yolo_box, img_w, img_h):
    cls, x, y, w, h = yolo_box
    x1 = int((x - w/2) * img_w)
    y1 = int((y - h/2) * img_h)
    x2 = int((x + w/2) * img_w)
    y2 = int((y + h/2) * img_h)
    return [int(cls), x1, y1, x2, y2]

def iou(box1, box2):
    xA = max(box1[1], box2[1])
    yA = max(box1[2], box2[2])
    xB = min(box1[3], box2[3])
    yB = min(box1[4], box2[4])
    inter = max(0, xB - xA) * max(0, yB - yA)
    box1_area = (box1[3]-box1[1]) * (box1[4]-box1[2])
    box2_area = (box2[3]-box2[1]) * (box2[4]-box2[2])
    union = box1_area + box2_area - inter
    return inter / union if union > 0 else 0

records = []

for img_file in os.listdir(IMAGE_DIR):
    if not img_file.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(IMAGE_DIR, img_file)
    label_path = os.path.join(LABEL_DIR, img_file.rsplit(".", 1)[0] + ".txt")
    img = cv2.imread(img_path)
    if img is None:
        continue

    h, w, _ = img.shape
    gt_boxes = [convert_yolo_to_xyxy(b, w, h) for b in load_labels(label_path)]

    # Run prediction
    results = model.predict(img_path, conf=0.1, verbose=False)
    preds = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            preds.append([cls, x1, y1, x2, y2])

    # Compare predictions and labels
    for gt in gt_boxes:
        match_found = False
        for pred in preds:
            if gt[0] == pred[0] and iou(gt, pred) >= IOU_THRESHOLD:
                match_found = True
                break
        records.append({
            "image": img_file,
            "class": int(gt[0]),
            "matched": match_found
        })

    # Visualization
    for gt in gt_boxes:
        cv2.rectangle(img, (gt[1], gt[2]), (gt[3], gt[4]), (0, 255, 0), 2)
    for pred in preds:
        cv2.rectangle(img, (pred[1], pred[2]), (pred[3], pred[4]), (0, 0, 255), 2)

    out_path = os.path.join(OUTPUT_DIR, img_file)
    cv2.imwrite(out_path, img)

# Save CSV report
df = pd.DataFrame(records)
df.to_csv(CSV_PATH, index=False)
print(f"✅ Verification complete!\nCSV saved: {CSV_PATH}\nVisuals saved in: {OUTPUT_DIR}")
