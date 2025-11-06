# Dataset Quality Checker

This module validates dataset integrity and labeling consistency before YOLO training.  
It helps ensure there are no missing labels, empty files, or class mismatches.

## 🔍 Features
- Detects **missing or empty label files**.  
- Reports **image-label mismatches** and **class frequency**.  
- Displays dataset summary including total images, labeled instances, and missing data.  
- Flags issues that can affect model performance.

## 🧩 Example Command
```bash
python check_data.py

### ⚙️ Tools

Python, Pandas, OpenCV, os
