import os
import cv2
import yaml
import pandas as pd
import matplotlib.pyplot as plt

# === CONFIG ===
# change this to your YOLO project path
DATASET_PATH = r"C:\Users\vedas\road_scene_labelling\data"
DATA_YAML = r"C:\Users\vedas\road_scene_labelling\data.yaml"
print("Looking in:", DATASET_PATH)


# === LOAD CLASSES FROM YAML ===
with open(DATA_YAML, "r") as f:
    data_cfg = yaml.safe_load(f)
class_names = list(data_cfg["names"].values())
print("Detected classes:", class_names)

# === SET FOLDERS ===
img_train = os.path.join(DATASET_PATH, "images", "train")
lbl_train = os.path.join(DATASET_PATH, "labels", "train")

# === BASIC COUNTS ===
img_files = [f for f in os.listdir(img_train) if f.endswith((".jpg", ".png"))]
lbl_files = [f for f in os.listdir(lbl_train) if f.endswith(".txt")]

missing_labels = [img for img in img_files if img.replace(".jpg", ".txt").replace(".png", ".txt") not in lbl_files]
empty_labels = [f for f in lbl_files if os.path.getsize(os.path.join(lbl_train, f)) == 0]

print(f"Total images: {len(img_files)}")
print(f"Total labels: {len(lbl_files)}")
print(f"Missing label files: {len(missing_labels)}")
print(f"Empty label files: {len(empty_labels)}")

# === PARSE LABELS ===
class_counts = {i: 0 for i in range(len(class_names))}
for f in lbl_files:
    with open(os.path.join(lbl_train, f), "r") as file:
        for line in file:
            if not line.strip():
                continue
            first = line.split()[0]
            if first.isdigit():
                cls_id = int(first)
            else:
                # if it's a word like "car", map it to an ID
                if first in class_names:
                    cls_id = class_names.index(first)
                else:
                    continue

            if cls_id in class_counts:
                class_counts[cls_id] += 1

# === CLASS DISTRIBUTION REPORT ===
class_report = pd.DataFrame({
    "Class": class_names,
    "Count": [class_counts[i] for i in range(len(class_names))]
})
report_path = os.path.join(os.getcwd(), "dataset_report.csv")
class_report.to_csv(report_path, index=False)
print(f"Saved dataset report → {report_path}")

# === VISUALIZE CLASS DISTRIBUTION ===
plt.bar(class_report["Class"], class_report["Count"], color="teal")
plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("class_distribution.png")
plt.close()
print("Saved → class_distribution.png")

# === VISUALIZE A SAMPLE LABELED IMAGE ===
if img_files and lbl_files:
    sample_img = os.path.join(img_train, img_files[0])
    img = cv2.imread(sample_img)
    h, w = img.shape[:2]
    lbl_file = os.path.join(lbl_train, img_files[0].replace(".jpg", ".txt").replace(".png", ".txt"))
    if os.path.exists(lbl_file):
        with open(lbl_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id, x, y, bw, bh = map(float, parts)
                x1 = int((x - bw / 2) * w)
                y1 = int((y - bh / 2) * h)
                x2 = int((x + bw / 2) * w)
                y2 = int((y + bh / 2) * h)
                color = (0, 255, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                label = class_names[int(cls_id)]
                cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imwrite("sample_labels.png", img)
        print("Saved sample labeled image → sample_labels.png")
    else:
        print("No label file found for sample image.")
