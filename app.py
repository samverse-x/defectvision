"""DefectVision Streamlit demo. Run:  streamlit run app.py

Upload a board image (or pick a sample) and see detections annotated.
Note: the detector compares against the synthetic golden template, so it
works on images from this project's generator / same board layout.
"""
import os

import cv2
import numpy as np
import streamlit as st

from detector import annotate, detect

st.set_page_config(page_title="DefectVision", layout="wide")
st.title("🔍 DefectVision — Industrial Visual Inspection")
st.caption("Golden-template differencing + contour analysis with OpenCV. Sample boards are synthetic.")

samples = sorted(os.listdir("data/sample_images")) if os.path.isdir("data/sample_images") else []
choice = st.selectbox("Pick a sample board", samples) if samples else None
uploaded = st.file_uploader("...or upload a board image", type=["png", "jpg", "jpeg"])

img = None
if uploaded:
    img = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
elif choice:
    img = cv2.imread(os.path.join("data/sample_images", choice))

if img is not None:
    dets = detect(img)
    left, right = st.columns(2)
    left.subheader("Board")
    left.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
    right.subheader("Inspection result")
    right.image(cv2.cvtColor(annotate(img, dets), cv2.COLOR_BGR2RGB), use_container_width=True)
    if dets:
        st.error(f"FAIL — {len(dets)} defect region(s) found")
        st.table([{"type": d["type"], "bbox (x,y,w,h)": str(d["bbox"]), "area px²": int(d["area"])}
                  for d in dets])
    else:
        st.success("PASS — no defect detected")
