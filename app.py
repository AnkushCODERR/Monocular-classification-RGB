"""
SMART DEPTH VISION — Streamlit Web Application
Upload image OR run live webcam — both in one app.
Run: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
import torch
from PIL import Image
import io
import time
from pipeline_std import load_models, estimate_depth, classify_2d_or_3d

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
    .stApp { background-color: #0f0f1a; color: #ffffff; }

    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem; border-radius: 12px; text-align: center;
        margin-bottom: 1.5rem; border: 1px solid #0f3460;
    }
    .main-title {
        font-size: 2.5rem; font-weight: 800;
        color: #ffffff; margin: 0; letter-spacing: 2px;
    }
    .main-subtitle { font-size: 1rem; color: #90caf9; margin-top: 0.5rem; }

    .det-3d {
        background: linear-gradient(135deg, #1b5e20, #2e7d32);
        border: 1px solid #4caf50; border-radius: 8px;
        padding: 0.6rem 1rem; margin: 0.3rem 0; color: white;
    }
    .det-2d {
        background: linear-gradient(135deg, #b71c1c, #c62828);
        border: 1px solid #ef5350; border-radius: 8px;
        padding: 0.6rem 1rem; margin: 0.3rem 0; color: white;
    }
    .tab-content {
        background: #1a1a2e; border-radius: 10px;
        padding: 1.5rem; border: 1px solid #0f3460;
    }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  LOAD MODELS
# ─────────────────────────────────────────
@st.cache_resource
def get_models():
    result = load_models()
    if len(result) == 5:
        return result  # hybrid pipeline
    else:
        yolo, midas, transform, device = result
        return yolo, midas, transform, device, None


# ─────────────────────────────────────────
#  PROCESS IMAGE
# ─────────────────────────────────────────
def process_uploaded_image(img_bgr, yolo, midas, transform, device,
                            cnn_model=None, conf_threshold=0.35,
                            depth_threshold=8.0):
    h, w = img_bgr.shape[:2]

    depth_raw, depth_vis = estimate_depth(img_bgr, midas, transform, device)
    depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)

    results = yolo(img_bgr, conf=conf_threshold, verbose=False)[0]
    boxes   = results.boxes

    annotated  = img_bgr.copy()
    detections = []

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            coords     = box.xyxy[0].cpu().numpy()
            cls_id     = int(box.cls[0].cpu().numpy())
            conf       = float(box.conf[0].cpu().numpy())
            name       = yolo.names[cls_id]

            x1, y1 = int(coords[0]), int(coords[1])
            x2, y2 = int(coords[2]), int(coords[3])

            result = classify_2d_or_3d(depth_raw, coords)
            if len(result) == 4:
                label, std_val, confidence, method = result
            else:
                label, std_val, confidence = result
                method = "rule"

            color = (0, 220, 0) if label == "3D" else (0, 60, 255)

            # Clean label drawing
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Corner accents
            cl = min(15, (x2-x1)//4, (y2-y1)//4)
            for pts in [((x1,y1),(x1+cl,y1)), ((x1,y1),(x1,y1+cl)),
                        ((x2,y1),(x2-cl,y1)), ((x2,y1),(x2,y1+cl)),
                        ((x1,y2),(x1+cl,y2)), ((x1,y2),(x1,y2-cl)),
                        ((x2,y2),(x2-cl,y2)), ((x2,y2),(x2,y2-cl))]:
                cv2.line(annotated, pts[0], pts[1], color, 2)

            # Label
            txt1 = f"{name} [{label}]"
            txt2 = f"conf:{conf:.2f}  std:{std_val:.3f}"
            (tw, _), _ = cv2.getTextSize(txt1, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
            bw = max(tw, 160) + 20
            ly = y1 - 46 if y1 > 50 else y2 + 4

            overlay = annotated.copy()
            cv2.rectangle(overlay, (x1, ly), (x1+bw, ly+44), (15,15,15), -1)
            cv2.addWeighted(overlay, 0.82, annotated, 0.18, 0, annotated)
            cv2.rectangle(annotated, (x1, ly), (x1+4, ly+44), color, -1)
            cv2.rectangle(annotated, (x1, ly), (x1+bw, ly+44), color, 1)
            cv2.putText(annotated, txt1, (x1+10, ly+18),
                        cv2.FONT_HERSHEY_DUPLEX, 0.55, color, 1)
            cv2.putText(annotated, txt2, (x1+10, ly+36),
                        cv2.FONT_HERSHEY_DUPLEX, 0.42, (200,200,200), 1)

            cv2.rectangle(depth_colormap, (x1,y1),(x2,y2), color, 2)
            cv2.putText(depth_colormap, label, (x1+4, y1-6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.55, color, 1)

            detections.append({
                "object": name, "dimension": label,
                "yolo_conf": round(conf*100, 1),
                "depth_std": round(float(std_val), 4),
                "method": method
            })

    return annotated, depth_colormap, depth_raw, detections


def bgr_to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    conf_thresh = st.slider("Detection Confidence", 0.1, 0.9, 0.35, 0.05)
    depth_thresh = st.slider("2D/3D Depth Threshold", 2.0, 20.0, 8.0, 0.5)
    show_raw = st.checkbox("Show Raw Depth Values", False)

    st.markdown("---")
    st.markdown("## 📊 Model Info")
    st.markdown("""
- **Detection:** YOLOv8m
- **Depth:** MiDaS / DPT_Hybrid
- **Classifier:** Hybrid (Rule + CNN)
- **Accuracy:** 88.89% on NYU
- **Dataset:** NYU Depth V2 (1449 imgs)
    """)

    st.markdown("---")
    st.markdown("## 🎯 Legend")
    st.markdown("""
🟢 **GREEN** = 3D Object (real world)\n
🔴 **RED** = 2D Object (flat/screen/poster)
    """)

    st.markdown("---")
    st.markdown("## 👥 Team — JNGEC Sundernagar")
    st.markdown("""
- Abhinav Thakur
- Ankit Atri
- Ankush
- Mritunjay Verma
- Sujal Sharma

*Supervisor: Er. Rahul Pal Singh*
    """)


# ─────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <p class="main-title">🔍 SMART DEPTH VISION</p>
    <p class="main-subtitle">Real-Time Monocular Spatial Awareness — YOLOv8 + MiDaS + Deep Learning</p>
    <p class="main-subtitle">Upload Image  |  Live Webcam  |  2D vs 3D Classification</p>
</div>
""", unsafe_allow_html=True)

# Load models
with st.spinner("🔄 Loading AI models..."):
    yolo, midas, transform, device, cnn_model = get_models()
st.success(f"✅ Models loaded on **{device}**")

# ─────────────────────────────────────────
#  TABS — Upload | Live Webcam
# ─────────────────────────────────────────
tab1, tab2 = st.tabs(["📁 Upload Image", "📹 Live Webcam"])


# ════════════════════════════════════════
#  TAB 1 — IMAGE UPLOAD
# ════════════════════════════════════════
with tab1:
    st.markdown("### Upload any image to classify objects as 2D or 3D")

    uploaded_file = st.file_uploader(
        "Drag and drop or click to upload",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img_bgr is None:
            st.error("❌ Could not read image.")
        else:
            col_btn1, col_btn2, col_btn3 = st.columns([1,2,1])
            with col_btn2:
                run_btn = st.button("🚀 Analyse Image", use_container_width=True)

            if run_btn:
                with st.spinner("🔄 Running pipeline..."):
                    t0 = time.time()
                    annotated, depth_colormap, depth_raw, detections = \
                        process_uploaded_image(
                            img_bgr, yolo, midas, transform, device,
                            cnn_model, conf_thresh, depth_thresh)
                    elapsed = time.time() - t0

                st.success(f"✅ Done in **{elapsed:.2f}s**")

                # Metrics
                total_3d = sum(1 for d in detections if d["dimension"]=="3D")
                total_2d = sum(1 for d in detections if d["dimension"]=="2D")
                m1,m2,m3,m4 = st.columns(4)
                m1.metric("Objects", len(detections))
                m2.metric("3D 🟢", total_3d)
                m3.metric("2D 🔴", total_2d)
                m4.metric("Time", f"{elapsed:.2f}s")

                st.markdown("---")

                # Image panels
                st.markdown("### 🖼️ Results")
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**📷 Original**")
                    st.image(bgr_to_pil(img_bgr), use_container_width=True)
                with c2:
                    st.markdown("**🎯 Detection + Labels**")
                    st.image(bgr_to_pil(annotated), use_container_width=True)
                with c3:
                    st.markdown("**🌈 Depth Map**")
                    st.image(bgr_to_pil(depth_colormap), use_container_width=True)

                st.markdown("---")

                # Detections
                st.markdown("### 📋 Detected Objects")
                if not detections:
                    st.warning("No objects detected. Try lowering confidence threshold.")
                else:
                    c_3d, c_2d = st.columns(2)
                    with c_3d:
                        det_3d = [d for d in detections if d["dimension"]=="3D"]
                        st.markdown(f"#### 🟢 3D Objects ({len(det_3d)})")
                        for d in det_3d:
                            st.markdown(f"""
                            <div class="det-3d">
                                <b>{d['object'].upper()}</b> &nbsp;|&nbsp;
                                YOLO: {d['yolo_conf']}% &nbsp;|&nbsp;
                                Std: {d['depth_std']} &nbsp;|&nbsp;
                                [{d['method']}]
                            </div>""", unsafe_allow_html=True)

                    with c_2d:
                        det_2d = [d for d in detections if d["dimension"]=="2D"]
                        st.markdown(f"#### 🔴 2D Objects ({len(det_2d)})")
                        if not det_2d:
                            st.info("No 2D objects detected.")
                        for d in det_2d:
                            st.markdown(f"""
                            <div class="det-2d">
                                <b>{d['object'].upper()}</b> &nbsp;|&nbsp;
                                YOLO: {d['yolo_conf']}% &nbsp;|&nbsp;
                                Std: {d['depth_std']} &nbsp;|&nbsp;
                                [{d['method']}]
                            </div>""", unsafe_allow_html=True)

                # Download
                st.markdown("---")
                st.markdown("### 💾 Download Results")
                dc1, dc2 = st.columns(2)
                with dc1:
                    buf = io.BytesIO()
                    bgr_to_pil(annotated).save(buf, format="JPEG", quality=92)
                    st.download_button("⬇️ Detection Result",
                        buf.getvalue(), f"detection_{uploaded_file.name}",
                        "image/jpeg", use_container_width=True)
                with dc2:
                    buf2 = io.BytesIO()
                    bgr_to_pil(depth_colormap).save(buf2, format="JPEG", quality=92)
                    st.download_button("⬇️ Depth Map",
                        buf2.getvalue(), f"depth_{uploaded_file.name}",
                        "image/jpeg", use_container_width=True)


# ════════════════════════════════════════
#  TAB 2 — LIVE WEBCAM
# ════════════════════════════════════════
with tab2:
    st.markdown("### 📹 Live Webcam Detection")
    st.info("""
    **How to use live webcam:**
    
    Streamlit cannot directly access your webcam in the browser.
    Use one of these options:
    
    **Option 1 — Recommended: Run live_demo.py**
    ```
    python live_demo.py
    ```
    Opens a dedicated window with better performance (7-8 FPS on GPU)
    
    **Option 2 — Snapshot mode below:**
    Take a photo using your webcam and upload it above for instant analysis.
    """)

    st.markdown("---")
    st.markdown("### 📸 Quick Webcam Snapshot")
    st.markdown("Click the button below to capture from your webcam:")

    snap_btn = st.button("📸 Capture & Analyse Webcam Frame")

    if snap_btn:
        with st.spinner("📸 Capturing from webcam..."):
            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            cap.release()

        if not ret or frame is None:
            st.error("❌ Could not access webcam. Make sure it's connected.")
        else:
            st.success("✅ Frame captured!")

            with st.spinner("🔄 Running analysis..."):
                t0 = time.time()
                annotated, depth_colormap, depth_raw, detections = \
                    process_uploaded_image(
                        frame, yolo, midas, transform, device,
                        cnn_model, conf_thresh, depth_thresh)
                elapsed = time.time() - t0

            # Show results
            total_3d = sum(1 for d in detections if d["dimension"]=="3D")
            total_2d = sum(1 for d in detections if d["dimension"]=="2D")

            m1,m2,m3,m4 = st.columns(4)
            m1.metric("Objects", len(detections))
            m2.metric("3D 🟢", total_3d)
            m3.metric("2D 🔴", total_2d)
            m4.metric("Time", f"{elapsed:.2f}s")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**📷 Webcam Frame**")
                st.image(bgr_to_pil(frame), use_container_width=True)
            with c2:
                st.markdown("**🎯 Detection + Labels**")
                st.image(bgr_to_pil(annotated), use_container_width=True)
            with c3:
                st.markdown("**🌈 Depth Map**")
                st.image(bgr_to_pil(depth_colormap), use_container_width=True)

            # Detections
            st.markdown("---")
            st.markdown("### 📋 Detected Objects")
            c_3d, c_2d = st.columns(2)
            with c_3d:
                det_3d = [d for d in detections if d["dimension"]=="3D"]
                st.markdown(f"#### 🟢 3D Objects ({len(det_3d)})")
                for d in det_3d:
                    st.markdown(f"""
                    <div class="det-3d">
                        <b>{d['object'].upper()}</b> &nbsp;|&nbsp;
                        YOLO: {d['yolo_conf']}% &nbsp;|&nbsp;
                        Std: {d['depth_std']}
                    </div>""", unsafe_allow_html=True)
            with c_2d:
                det_2d = [d for d in detections if d["dimension"]=="2D"]
                st.markdown(f"#### 🔴 2D Objects ({len(det_2d)})")
                if not det_2d:
                    st.info("No 2D objects detected.")
                for d in det_2d:
                    st.markdown(f"""
                    <div class="det-2d">
                        <b>{d['object'].upper()}</b> &nbsp;|&nbsp;
                        YOLO: {d['yolo_conf']}% &nbsp;|&nbsp;
                        Std: {d['depth_std']}
                    </div>""", unsafe_allow_html=True)

            # Save button
            st.markdown("---")
            buf = io.BytesIO()
            bgr_to_pil(annotated).save(buf, format="JPEG", quality=92)
            st.download_button("⬇️ Download Result",
                buf.getvalue(), "webcam_result.jpg",
                "image/jpeg", use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#546e7a; font-size:0.85rem;">
    Smart Depth Vision &nbsp;|&nbsp; YOLOv8m + MiDaS + Hybrid Classifier &nbsp;|&nbsp;
    Accuracy: 88.89% on NYU Depth V2 &nbsp;|&nbsp; JNGEC Sundernagar 2026
</div>
""", unsafe_allow_html=True)
