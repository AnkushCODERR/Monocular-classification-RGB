"""
SMART DEPTH VISION — Streamlit Web Application
Real-Time 2D/3D Object Classification
Run: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
import torch
from PIL import Image
import io
import time
from pipeline import load_models, estimate_depth, classify_2d_or_3d

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Smart Depth Vision",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #0f0f1a;
        color: #ffffff;
    }
    
    /* Header */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 1.5rem;
        border: 1px solid #0f3460;
    }
    
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0;
        letter-spacing: 2px;
    }
    
    .main-subtitle {
        font-size: 1rem;
        color: #90caf9;
        margin-top: 0.5rem;
    }

    /* Metric cards */
    .metric-card {
        background: #1a1a2e;
        border: 1px solid #0f3460;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #4fc3f7;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #90caf9;
    }

    /* Detection cards */
    .det-3d {
        background: linear-gradient(135deg, #1b5e20, #2e7d32);
        border: 1px solid #4caf50;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        color: white;
    }
    
    .det-2d {
        background: linear-gradient(135deg, #b71c1c, #c62828);
        border: 1px solid #ef5350;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        color: white;
    }

    /* Upload area */
    .upload-area {
        background: #1a1a2e;
        border: 2px dashed #0f3460;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
    }

    /* Sidebar */
    .css-1d391kg {
        background-color: #1a1a2e;
    }

    /* Section headers */
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #4fc3f7;
        border-bottom: 2px solid #0f3460;
        padding-bottom: 0.3rem;
        margin-bottom: 1rem;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  LOAD MODELS (cached)
# ─────────────────────────────────────────
@st.cache_resource
def get_models():
    """Load models once and cache them."""
    yolo, midas, transform, device = load_models()
    return yolo, midas, transform, device


# ─────────────────────────────────────────
#  PROCESS IMAGE
# ─────────────────────────────────────────
def process_uploaded_image(img_bgr, yolo, midas, transform, device,
                            conf_threshold=0.35, depth_threshold=8.0):
    """
    Full pipeline on uploaded image.
    Returns annotated image, depth colormap, detection list.
    """
    h, w = img_bgr.shape[:2]

    # Depth estimation
    depth_raw, depth_vis = estimate_depth(img_bgr, midas, transform, device)
    depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)

    # YOLO detection
    results = yolo(img_bgr, conf=conf_threshold, verbose=False)[0]
    boxes = results.boxes

    annotated = img_bgr.copy()
    detections = []

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            coords = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0].cpu().numpy())
            conf   = float(box.conf[0].cpu().numpy())
            name   = yolo.names[cls_id]

            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), \
                              int(coords[2]), int(coords[3])

            label, std_val, confidence = classify_2d_or_3d(
                depth_raw, coords, threshold=depth_threshold)

            color = (0, 255, 0) if label == "3D" else (0, 0, 255)

            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label background
            txt1 = f"{name} [{label}]"
            txt2 = f"conf:{conf:.2f} std:{std_val:.0f}"
            (tw, _), _ = cv2.getTextSize(txt1, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            box_w = max(tw, 120) + 10
            label_y = y1 - 42 if y1 > 48 else y2 + 42
            cv2.rectangle(annotated, (x1, label_y), (x1+box_w, label_y+42), color, -1)
            cv2.putText(annotated, txt1, (x1+4, label_y+16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
            cv2.putText(annotated, txt2, (x1+4, label_y+34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

            # On depth map
            cv2.rectangle(depth_colormap, (x1,y1),(x2,y2), color, 2)
            cv2.putText(depth_colormap, label, (x1+3, y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            detections.append({
                "object":     name,
                "dimension":  label,
                "yolo_conf":  round(conf * 100, 1),
                "depth_std":  round(std_val, 1),
                "bbox":       [x1, y1, x2, y2]
            })

    return annotated, depth_colormap, depth_raw, detections


def bgr_to_pil(img_bgr):
    """Convert BGR numpy array to PIL Image."""
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def pil_to_bgr(pil_img):
    """Convert PIL Image to BGR numpy array."""
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    conf_thresh = st.slider(
        "Detection Confidence",
        min_value=0.1, max_value=0.9,
        value=0.35, step=0.05,
        help="Minimum confidence for YOLOv8 to detect an object"
    )

    depth_thresh = st.slider(
        "2D/3D Depth Threshold",
        min_value=2.0, max_value=20.0,
        value=8.0, step=0.5,
        help="Depth std deviation threshold. Lower = more objects classified as 2D"
    )

    show_depth_raw = st.checkbox("Show Raw Depth Values", value=False)

    st.markdown("---")
    st.markdown("## 📊 Model Info")
    st.markdown("""
    - **Detection:** YOLOv8m
    - **Depth:** MiDaS Small
    - **Classifier:** Depth Std Dev
    - **CNN Model:** MobileNetV2
    - **Accuracy:** 88.89%
    - **Dataset:** NYU Depth V2
    """)

    st.markdown("---")
    st.markdown("## 🎯 Legend")
    st.markdown("""
    🟢 **GREEN** = 3D Object (real world)
    
    🔴 **RED** = 2D Object (flat/screen/poster)
    """)

    st.markdown("---")
    st.markdown("## 👥 Team")
    st.markdown("""
    **JNGEC Sundernagar**
    - Abhinav Thakur
    - Ankit Atri
    - Ankush
    - Mritunjay Verma
    - Sujal Sharma
    
    *Supervisor: Er. Rahul Pal Singh*
    """)


# ─────────────────────────────────────────
#  MAIN CONTENT
# ─────────────────────────────────────────

# Header
st.markdown("""
<div class="main-header">
    <p class="main-title">🔍 SMART DEPTH VISION</p>
    <p class="main-subtitle">Real-Time Monocular Spatial Awareness Using YOLOv8 and Deep Depth Estimation</p>
    <p class="main-subtitle">Upload any image → Detect objects → Classify as 2D or 3D</p>
</div>
""", unsafe_allow_html=True)

# Load models
with st.spinner("🔄 Loading AI models (first time takes ~30 seconds)..."):
    yolo, midas, transform, device = get_models()

st.success(f"✅ Models loaded! Running on: **{device}**")

# ── Upload Section ─────────────────────────────────────
st.markdown("### 📁 Upload Image")
uploaded_file = st.file_uploader(
    "Drag and drop or click to upload",
    type=["jpg", "jpeg", "png", "bmp"],
    help="Upload any RGB image to classify objects as 2D or 3D"
)

# ── Sample images option ───────────────────────────────
st.markdown("*Or try with images from your dataset — place them in the project folder*")

# ── Process ────────────────────────────────────────────
if uploaded_file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img_bgr is None:
        st.error("❌ Could not read image. Please upload a valid image file.")
    else:
        st.markdown("---")

        # Process button
        col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
        with col_btn2:
            run_btn = st.button("🚀 Analyse Image", use_container_width=True)

        if run_btn:
            with st.spinner("🔄 Running YOLOv8 + MiDaS + 2D/3D Classifier..."):
                t0 = time.time()
                annotated, depth_colormap, depth_raw, detections = process_uploaded_image(
                    img_bgr, yolo, midas, transform, device,
                    conf_threshold=conf_thresh,
                    depth_threshold=depth_thresh
                )
                elapsed = time.time() - t0

            st.success(f"✅ Analysis complete in **{elapsed:.2f} seconds**")
            st.markdown("---")

            # ── Top metrics ────────────────────────────
            total_det = len(detections)
            total_3d  = sum(1 for d in detections if d["dimension"] == "3D")
            total_2d  = sum(1 for d in detections if d["dimension"] == "2D")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Total Objects", total_det)
            with m2:
                st.metric("3D Objects 🟢", total_3d)
            with m3:
                st.metric("2D Objects 🔴", total_2d)
            with m4:
                st.metric("Process Time", f"{elapsed:.2f}s")

            st.markdown("---")

            # ── Image panels ───────────────────────────
            st.markdown("### 🖼️ Results")
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**📷 Original Image**")
                st.image(bgr_to_pil(img_bgr), use_container_width=True)

            with col2:
                st.markdown("**🎯 Detection + 2D/3D Labels**")
                st.image(bgr_to_pil(annotated), use_container_width=True)

            with col3:
                st.markdown("**🌈 MiDaS Depth Map**")
                st.image(bgr_to_pil(depth_colormap), use_container_width=True)

            st.markdown("---")

            # ── Detection table ─────────────────────────
            st.markdown("### 📋 Detected Objects")

            if len(detections) == 0:
                st.warning("⚠️ No objects detected. Try lowering the confidence threshold in settings.")
            else:
                # Group by 3D and 2D
                det_3d = [d for d in detections if d["dimension"] == "3D"]
                det_2d = [d for d in detections if d["dimension"] == "2D"]

                col_3d, col_2d = st.columns(2)

                with col_3d:
                    st.markdown(f"#### 🟢 3D Objects ({len(det_3d)})")
                    for d in det_3d:
                        st.markdown(f"""
                        <div class="det-3d">
                            <b>{d['object'].upper()}</b> &nbsp;|&nbsp;
                            Confidence: {d['yolo_conf']}% &nbsp;|&nbsp;
                            Depth Std: {d['depth_std']}
                        </div>
                        """, unsafe_allow_html=True)

                with col_2d:
                    st.markdown(f"#### 🔴 2D Objects ({len(det_2d)})")
                    if len(det_2d) == 0:
                        st.info("No 2D objects detected in this image.")
                    for d in det_2d:
                        st.markdown(f"""
                        <div class="det-2d">
                            <b>{d['object'].upper()}</b> &nbsp;|&nbsp;
                            Confidence: {d['yolo_conf']}% &nbsp;|&nbsp;
                            Depth Std: {d['depth_std']}
                        </div>
                        """, unsafe_allow_html=True)

            st.markdown("---")

            # ── Raw depth values ───────────────────────
            if show_depth_raw:
                st.markdown("### 📊 Raw Depth Statistics")
                col_d1, col_d2, col_d3, col_d4 = st.columns(4)
                with col_d1:
                    st.metric("Min Depth", f"{depth_raw.min():.1f}")
                with col_d2:
                    st.metric("Max Depth", f"{depth_raw.max():.1f}")
                with col_d3:
                    st.metric("Mean Depth", f"{depth_raw.mean():.1f}")
                with col_d4:
                    st.metric("Std Depth", f"{depth_raw.std():.1f}")

            # ── Download result ────────────────────────
            st.markdown("### 💾 Save Result")
            col_dl1, col_dl2 = st.columns(2)

            with col_dl1:
                # Convert annotated to bytes
                annotated_pil = bgr_to_pil(annotated)
                buf = io.BytesIO()
                annotated_pil.save(buf, format="JPEG", quality=92)
                st.download_button(
                    label="⬇️ Download Detection Result",
                    data=buf.getvalue(),
                    file_name=f"detection_{uploaded_file.name}",
                    mime="image/jpeg",
                    use_container_width=True
                )

            with col_dl2:
                depth_pil = bgr_to_pil(depth_colormap)
                buf2 = io.BytesIO()
                depth_pil.save(buf2, format="JPEG", quality=92)
                st.download_button(
                    label="⬇️ Download Depth Map",
                    data=buf2.getvalue(),
                    file_name=f"depth_{uploaded_file.name}",
                    mime="image/jpeg",
                    use_container_width=True
                )

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center; padding: 3rem; background:#1a1a2e;
                border-radius:12px; border: 2px dashed #0f3460;">
        <h2 style="color:#4fc3f7">📂 Upload an image to get started</h2>
        <p style="color:#90caf9">Supported formats: JPG, JPEG, PNG, BMP</p>
        <p style="color:#546e7a; font-size:0.9rem">
            The system will detect all objects and classify each as<br>
            <b style="color:#4caf50">3D (real world object)</b> or
            <b style="color:#ef5350">2D (flat representation)</b>
        </p>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#546e7a; font-size:0.85rem;">
    Smart Depth Vision &nbsp;|&nbsp;
    YOLOv8 + MiDaS + MobileNetV2 &nbsp;|&nbsp;
    Accuracy: 88.89% on NYU Depth V2 &nbsp;|&nbsp;
    JNGEC Sundernagar 2026
</div>
""", unsafe_allow_html=True)
