# Road Scene Labelling (YOLOv8)

This module focuses on building and training a YOLOv8 model to detect **cars**, **pedestrians**, and **traffic lights** in road scenes.  
It covers the entire process — from manual data labeling to model training and validation.

## 🚦 Workflow
1. Annotated road-scene images using **LabelImg**.  
2. Created YOLO-format folder structure (`images/train`, `labels/train`, etc.).  
3. Configured `data.yaml` with custom class names.  
4. Trained the YOLOv8 model and evaluated detections on unseen data.  

## 🧠 Highlights
- Labeled 100+ real-world traffic images with 3 object classes.  
- Achieved visible detections on validation data.  
- Implemented model training using CPU/GPU for 100 epochs.  
- Results and metrics (mAP, IoU) visualized through YOLO’s `runs/detect` output.

## ⚙️ Commands
```bash
yolo train data=data.yaml model=yolov8n.pt epochs=100 imgsz=640
yolo detect predict model=runs/detect/final_run/weights/best.pt source=data/images/val save=True

### 🧩 Tools
Python, YOLOv8, OpenCV, LabelImg