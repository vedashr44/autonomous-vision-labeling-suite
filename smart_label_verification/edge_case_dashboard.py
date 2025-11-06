import os
import streamlit as st
import pandas as pd
from PIL import Image

# ---------- CONFIG ----------
REPORT_PATH = "verification_report.csv"
VISUALS_DIR = "visuals"
# ----------------------------

st.set_page_config(page_title="Edge-Case Detector", layout="wide")
st.title("🧠 Edge-Case Detector Dashboard")
st.caption("Visualize low-confidence or mismatched detections from the Smart Label Verification System")

# ---------- LOAD DATA ----------
if not os.path.exists(REPORT_PATH):
    st.error("verification_report.csv not found — run verify_labels.py first.")
    st.stop()

df = pd.read_csv(REPORT_PATH)
st.sidebar.header("🔍 Filters")

# Class and match filters
classes = sorted(df["class"].unique().tolist())
selected_classes = st.sidebar.multiselect("Filter by class", classes, default=classes)
show_matched = st.sidebar.checkbox("Show matched labels", value=False)

filtered = df[df["class"].isin(selected_classes)]
if not show_matched:
    filtered = filtered[filtered["matched"] == False]

st.sidebar.write(f"Total samples displayed: {len(filtered)}")

# ---------- IMAGE GRID ----------
st.markdown("### 🧩 Flagged / Edge-Case Images")

if filtered.empty:
    st.success("✅ No edge cases detected! Great dataset quality.")
else:
    cols = st.columns(3)
    idx = 0
    for _, row in filtered.iterrows():
        img_path = os.path.join(VISUALS_DIR, row["image"])
        if os.path.exists(img_path):
            img = Image.open(img_path)
            with cols[idx % 3]:
                st.image(img, caption=f"{row['image']} | Class: {int(row['class'])} | Matched: {row['matched']}")
            idx += 1
