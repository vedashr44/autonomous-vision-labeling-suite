# Smart Label Verification System

This module automates comparison between YOLO model predictions and manual annotations to verify labeling accuracy.  
It also visualizes edge cases and mismatched bounding boxes using a Streamlit dashboard.

## 🧠 What It Does
- Loads YOLO predictions and manual labels for each image.  
- Calculates **IoU (Intersection over Union)** to measure label accuracy.  
- Flags **low-confidence detections** and **label mismatches**.  
- Displays flagged results through an **interactive dashboard**.

## 🧩 Example Command
```bash
streamlit run app.py

### ⚙️ Tools
Python, Streamlit, Pandas, OpenCV, YOLOv8
