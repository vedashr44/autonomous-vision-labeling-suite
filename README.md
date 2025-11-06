# Autonomous Vision Labeling & Quality Suite

This repository showcases a complete data labeling and verification workflow inspired by **Tesla’s AI & Robotics data pipeline**.  
It includes end-to-end projects for road-scene annotation, dataset quality audits, and label verification through automation and visualization tools.

---

## 📘 Modules

### 🚗 [Road Scene Labelling (YOLOv8)](./road_scene_labelling)
Built a YOLOv8 pipeline for detecting **cars**, **pedestrians**, and **traffic lights** from custom road-scene images.  
Covers manual labeling, dataset structuring, and training with YOLOv8.

### 🧩 [Dataset Quality Checker](./data_quality_checker)
Python-based automation script to audit **label completeness, file consistency, and class distribution** across datasets.  
Helps ensure reliable data before model training.

### 🧠 [Smart Label Verification System](./smart_label_verification)
Compares YOLO model predictions with manual annotations to detect mismatches.  
Includes a **Streamlit dashboard** to visualize low-confidence or incorrect detections.

---

## 🛠 Tech Stack
Python · YOLOv8 · OpenCV · Pandas · NumPy · Streamlit · LabelImg

---

## ⚙️ Folder Structure
autonomous-vision-labeling-suite/
│
├── road-scene-labeling-yolo/               ← YOLO dataset + training scripts
├── dataset-quality-checker/                ← audit + validation scripts
├── smart-label-verification-system/        ← label check + Streamlit dashboard
└── README.md                               ← main overview file


---

## 📈 Key Takeaways
- Built a **complete AI data labeling workflow**, from dataset creation to model verification.  
- Demonstrates understanding of **annotation accuracy, edge-case detection, and automation in labeling QA.**  
- Replicates data verification processes used in **Tesla Autopilot and Optimus software pipelines.**

---