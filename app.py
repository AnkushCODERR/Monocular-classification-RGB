from __future__ import annotations

import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from smart_depth_vision import LiveDemoConfig
from smart_depth_vision.pipeline import SmartDepthPipeline


PROJECT_ROOT = Path(__file__).resolve().parent


st.set_page_config(
    page_title="Smart Depth Vision",
    page_icon="SV",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
<style>
    :root {
        --paper: #fffdfa;
        --paper-soft: rgba(255, 253, 248, 0.96);
        --ink: #201a16;
        --muted: #52565b;
        --line: #d8cdbd;
        --accent: #c4541b;
        --accent-deep: #8f3813;
        --accent-soft: #f6ddd0;
        --green-soft: #dff4e6;
        --green-deep: #1f6b40;
        --red-soft: #fde1d4;
        --red-deep: #b44b19;
        --blue-soft: #dceeff;
        --blue-deep: #1c5f88;
        --shadow: rgba(62, 42, 24, 0.10);
    }

    .stApp {
        background:
            radial-gradient(circle at top right, #f8dfcf 0%, transparent 24%),
            radial-gradient(circle at bottom left, #d8eee8 0%, transparent 18%),
            linear-gradient(180deg, #f8f3ec 0%, #efe6da 100%);
        color: var(--ink);
    }

    .block-container {
        max-width: 1380px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f5eddf 0%, #eee2cf 100%);
        border-right: 1px solid #d5c7b2;
    }

    section[data-testid="stSidebar"] * {
        color: #2b241d !important;
    }

    div[data-testid="stMetric"] {
        background: rgba(255, 253, 248, 0.78);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 0.9rem 1rem 0.8rem 1rem;
        box-shadow: 0 10px 24px var(--shadow);
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] div,
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricDelta"] {
        color: #231c17 !important;
    }

    div[data-testid="stMetricLabel"] p {
        color: #6b6259 !important;
        font-weight: 800 !important;
        letter-spacing: 0.04em;
    }

    .stButton > button,
    .stDownloadButton > button {
        width: 100%;
        background: linear-gradient(135deg, #1b2028, #11151c) !important;
        color: #fff8f2 !important;
        border: 1px solid #2b313b !important;
        border-radius: 14px !important;
        font-weight: 800 !important;
        padding: 0.75rem 1rem !important;
        box-shadow: 0 10px 24px rgba(17, 21, 28, 0.22);
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: #c4541b !important;
        color: #ffffff !important;
    }

    .stFileUploader,
    div[data-testid="stCameraInput"] {
        background: rgba(255, 253, 248, 0.8);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 0.4rem 0.55rem 0.7rem 0.55rem;
        box-shadow: 0 10px 24px var(--shadow);
    }

    .stFileUploader label,
    div[data-testid="stCameraInput"] label,
    .stFileUploader small,
    div[data-testid="stCameraInput"] small {
        color: #2f2822 !important;
    }

    .stInfo, .stSuccess, .stWarning {
        border-radius: 16px;
    }

    .stCaption, .stMarkdown p, .stMarkdown li {
        color: #454b50;
    }

    .hero {
        background: linear-gradient(135deg, rgba(255,253,249,0.98), rgba(248,239,228,0.95));
        border: 1px solid var(--line);
        box-shadow: 0 18px 40px var(--shadow);
        border-radius: 28px;
        padding: 2.8rem 2.9rem 2.4rem 2.9rem;
        margin-bottom: 1.3rem;
    }

    .eyebrow {
        display: inline-block;
        color: var(--accent-deep);
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.84rem;
        font-weight: 800;
        margin-bottom: 0.85rem;
    }

    .hero h1 {
        font-size: 3.3rem;
        line-height: 1.04;
        margin: 0 0 0.8rem 0;
        color: #241c16;
    }

    .hero p {
        color: #4e5358;
        font-size: 1.12rem;
        line-height: 1.9;
        margin-bottom: 1rem;
    }

    .page-intro {
        max-width: 980px;
        margin: 0 auto 1.2rem auto;
        text-align: center;
    }

    .page-intro h2 {
        font-size: 2.25rem;
        margin-bottom: 0.5rem;
        color: #241b15;
    }

    .page-intro p {
        color: #53585c;
        font-size: 1.05rem;
        line-height: 1.8;
        margin-bottom: 0;
    }

    .metric-card, .section-card, .mini-card, .result-card, .flow-box, .model-table {
        background: var(--paper-soft);
        border: 1px solid var(--line);
        box-shadow: 0 12px 28px var(--shadow);
        border-radius: 20px;
    }

    .metric-card {
        padding: 1.05rem 1.05rem 0.9rem 1.05rem;
        min-height: 124px;
    }

    .metric-label {
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.79rem;
        font-weight: 800;
        margin-bottom: 0.45rem;
    }

    .metric-value {
        color: var(--ink);
        font-size: 2rem;
        font-weight: 900;
        margin-bottom: 0.35rem;
    }

    .metric-note {
        color: var(--muted);
        font-size: 0.95rem;
        line-height: 1.5;
    }

    .section-card {
        padding: 1.35rem 1.4rem 1.15rem 1.4rem;
        margin-top: 0.85rem;
    }

    .section-title {
        font-size: 1.32rem;
        font-weight: 900;
        color: #231a15;
        margin-bottom: 0.45rem;
    }

    .section-text {
        color: #4f5459;
        font-size: 1rem;
        line-height: 1.82;
    }

    .mini-card {
        padding: 1.05rem 1.08rem;
        height: 100%;
    }

    .mini-title {
        color: #241b16;
        font-size: 1rem;
        font-weight: 900;
        margin-bottom: 0.4rem;
    }

    .mini-body {
        color: #4f5459;
        font-size: 0.96rem;
        line-height: 1.68;
    }

    .flow-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1rem;
        margin-top: 1rem;
    }

    .flow-box {
        padding: 1.05rem 1rem;
        min-height: 205px;
    }

    .flow-kicker {
        display: inline-block;
        color: var(--accent-deep);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.78rem;
        font-weight: 900;
        margin-bottom: 0.45rem;
    }

    .flow-head {
        color: #251d18;
        font-size: 1.08rem;
        font-weight: 900;
        margin-bottom: 0.35rem;
    }

    .flow-copy {
        color: #4f5459;
        font-size: 0.95rem;
        line-height: 1.68;
    }

    .flow-chain {
        background: var(--paper-soft);
        border: 1px solid var(--line);
        box-shadow: 0 12px 28px var(--shadow);
        border-radius: 24px;
        padding: 1.2rem 1.3rem;
        margin-top: 1rem;
    }

    .flow-line {
        text-align: center;
        color: #34383d;
        font-size: 1rem;
        line-height: 1.9;
        font-weight: 700;
    }

    .model-table {
        padding: 0.85rem 1rem 1rem 1rem;
        margin-top: 1rem;
    }

    .model-row {
        display: grid;
        grid-template-columns: 1.1fr 1.4fr 2.4fr;
        gap: 1rem;
        padding: 0.82rem 0.2rem;
        border-bottom: 1px solid #e8dfd1;
        align-items: start;
    }

    .model-row:last-child {
        border-bottom: none;
    }

    .model-head {
        color: var(--accent-deep);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.8rem;
        font-weight: 900;
    }

    .model-cell {
        color: #30353a;
        font-size: 0.96rem;
        line-height: 1.7;
    }

    .result-card {
        padding: 0.95rem 1rem;
        margin-bottom: 0.8rem;
    }

    .result-title {
        color: #241c16;
        font-size: 1rem;
        font-weight: 900;
        margin-bottom: 0.28rem;
    }

    .pill {
        display: inline-block;
        padding: 0.2rem 0.58rem;
        border-radius: 999px;
        font-size: 0.8rem;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
        font-weight: 800;
    }

    .pill-3d { background: var(--green-soft); color: var(--green-deep); }
    .pill-2d { background: var(--red-soft); color: var(--red-deep); }
    .pill-living { background: var(--blue-soft); color: var(--blue-deep); }
    .pill-nonliving { background: #ece5db; color: #5a5147; }

    .footer-note {
        color: #575b60;
        text-align: center;
        font-size: 0.92rem;
        padding-top: 0.9rem;
    }

    .center-wrap {
        max-width: 1220px;
        margin: 0 auto;
    }

    @media (max-width: 1100px) {
        .flow-grid {
            grid-template-columns: 1fr;
        }

        .model-row {
            grid-template-columns: 1fr;
            gap: 0.3rem;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def image_to_download_bytes(image_bgr: np.ndarray) -> bytes:
    image = Image.fromarray(bgr_to_rgb(image_bgr))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def load_latest_evaluation() -> dict | None:
    summary_path = PROJECT_ROOT / "results" / "evaluation" / "latest" / "summary.json"
    if not summary_path.exists():
        return None
    with summary_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource
def get_pipeline() -> SmartDepthPipeline:
    config = LiveDemoConfig()
    return SmartDepthPipeline(config, PROJECT_ROOT)


def analyze_image(image_bgr: np.ndarray):
    pipeline = get_pipeline()
    start = time.time()
    result = pipeline.process_frame(image_bgr, show_depth=True)
    elapsed = time.time() - start
    return result, elapsed


def render_metric_cards() -> None:
    cols = st.columns(4)
    cards = [
        ("Input", "1 RGB Camera", "No dedicated depth sensor is required."),
        ("Core Task", "2D vs 3D", "Real-world object versus displayed content."),
        ("Semantic Layer", "CLIP + Logic", "Meaning and context improve reliability."),
        ("Deployment", "Live Demo", "Runs on normal webcam hardware."),
    ]
    for column, (label, value, note) in zip(cols, cards):
        with column:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-label">{label}</div>
    <div class="metric-value">{value}</div>
    <div class="metric-note">{note}</div>
</div>
""",
                unsafe_allow_html=True,
            )


def render_overview() -> None:
    st.markdown('<div class="center-wrap">', unsafe_allow_html=True)
    st.markdown(
        """
<div class="hero">
    <div class="eyebrow">Capstone Project Presentation App</div>
    <h1>Smart Depth Vision</h1>
    <p>
        A monocular computer-vision system that reasons like a human observer:
        a real person in front of the camera should be treated as a physical 3D object,
        while a person shown on a phone, laptop, TV, mirror-like surface, or poster should
        be treated as a 2D representation inside the scene.
    </p>
    <p>
        The project combines object detection, monocular depth estimation, semantic reasoning,
        and context-aware decision rules so that the system is both technically meaningful and
        easy to explain to teachers, evaluators, and non-technical viewers.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )
    render_metric_cards()

    left, right = st.columns([1.45, 1])
    with left:
        st.markdown(
            """
<div class="section-card">
    <div class="section-title">Project Objective</div>
    <div class="section-text">
        The goal is to determine whether an observed object is physically present in 3D space or
        only represented on a flat surface. Humans naturally distinguish between a real person
        sitting in front of them and a person displayed inside a mobile phone screen. This project
        tries to reproduce that distinction using only a normal RGB camera.
    </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown(
            """
<div class="section-card">
    <div class="section-title">Why This Problem Matters</div>
    <div class="section-text">
        Human-like scene understanding is important for robotics, assistive systems, smart
        surveillance, and future mixed-reality interfaces. A system that cannot distinguish
        between a real object and a displayed object may take poor decisions in the real world.
    </div>
</div>
""",
            unsafe_allow_html=True,
        )
    with right:
        for title, body in [
            ("Key Innovation", "Use monocular depth and semantic context together instead of relying on a depth camera."),
            ("Practical Value", "Makes the project affordable, portable, and compatible with common phone and laptop cameras."),
            ("Current Outcome", "The live system now separates a real person from people shown inside a phone screen in many practical tests."),
        ]:
            st.markdown(
                f"""
<div class="mini-card">
    <div class="mini-title">{title}</div>
    <div class="mini-body">{body}</div>
</div>
""",
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)


def render_theory() -> None:
    st.markdown(
        """
<div class="page-intro">
    <h2>Theoretical Foundation</h2>
    <p>
        This section explains the concepts behind the project so the system can be defended properly
        during viva, evaluation, and technical discussion.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

    cols = st.columns(3)
    items = [
        ("Monocular Depth Estimation", "A single RGB image is converted into a dense relative depth map. The map is not true sensor depth, but it still provides enough structure for scene reasoning."),
        ("2D vs 3D Geometry", "Real 3D objects usually show richer internal depth variation and weaker planar consistency than flat displays, posters, or printed images."),
        ("Semantic Understanding", "CLIP-style embeddings help the system understand whether a region looks like a person, a phone, a monitor, a pillow, or another meaningful class."),
        ("Living vs Non-Living Hierarchy", "A person shown on a phone screen depicts a living being, but the physical region in the scene is still a non-living displayed surface."),
        ("Context Awareness", "If a detection lies inside a phone, TV, laptop, or monitor region, the system treats that content as displayed information and adjusts the decision."),
        ("Fusion Reasoning", "The final label is not a single-model output. It is a fusion of detector confidence, depth cues, semantic hints, and explicit scene rules."),
    ]
    for column, (title, body) in zip(cols * 2, items):
        with column:
            st.markdown(
                f"""
<div class="mini-card">
    <div class="mini-title">{title}</div>
    <div class="mini-body">{body}</div>
</div>
""",
                unsafe_allow_html=True,
            )


def render_pipeline() -> None:
    st.markdown(
        """
<div class="page-intro">
    <h2>Detailed Pipeline And Data Flow</h2>
    <p>
        This page is designed for presentation. It clearly shows what enters the system, which model
        works at each stage, what output each stage produces, and how the final decision is formed.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="flow-grid">
    <div class="flow-box">
        <div class="flow-kicker">Input</div>
        <div class="flow-head">RGB Camera Frame</div>
        <div class="flow-copy">
            The pipeline begins with a single RGB frame from a phone or laptop webcam. This is the
            only sensor input used by the system.
        </div>
    </div>
    <div class="flow-box">
        <div class="flow-kicker">Stage 1</div>
        <div class="flow-head">YOLOv8 Detection</div>
        <div class="flow-copy">
            YOLOv8n is used as the current live detector because it balances speed and quality.
            It finds objects and returns bounding boxes, labels, and confidence scores.
        </div>
    </div>
    <div class="flow-box">
        <div class="flow-kicker">Stage 2</div>
        <div class="flow-head">Depth Model</div>
        <div class="flow-copy">
            Depth Anything V2 is preferred when supported. MiDaS DPT Hybrid is used as fallback.
            This stage converts the same RGB frame into a dense relative depth map.
        </div>
    </div>
    <div class="flow-box">
        <div class="flow-kicker">Stage 3</div>
        <div class="flow-head">Region Geometry Features</div>
        <div class="flow-copy">
            For each detected box, the pipeline computes depth standard deviation, plane-fit residual,
            and center-versus-border depth contrast to estimate whether the region behaves like a flat
            surface or a volumetric object.
        </div>
    </div>
    <div class="flow-box">
        <div class="flow-kicker">Stage 4</div>
        <div class="flow-head">CLIP Semantic Support</div>
        <div class="flow-copy">
            CLIP ViT-B/32 refines suspicious object names and supports semantic reasoning such as
            person, phone, pillow, laptop, or monitor. It also contributes a soft bias to the final decision.
        </div>
    </div>
    <div class="flow-box">
        <div class="flow-kicker">Stage 5</div>
        <div class="flow-head">Context-Aware Fusion Reasoner</div>
        <div class="flow-copy">
            A custom reasoning module combines YOLO output, depth geometry, CLIP hints, and screen
            context rules. If content lies inside a phone or monitor region, it can be forced toward 2D and non-living.
        </div>
    </div>
</div>
<div class="flow-chain">
    <div class="flow-line">
        RGB Input → YOLOv8 Detection → Depth Estimation → Region Geometry Features → CLIP Semantic Refinement
        → Screen Context Rules → Final Label
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="model-table">
    <div class="model-row">
        <div class="model-head">Pipeline Part</div>
        <div class="model-head">Model Or Method</div>
        <div class="model-head">What It Does</div>
    </div>
    <div class="model-row">
        <div class="model-cell"><strong>Object Detection</strong></div>
        <div class="model-cell">YOLOv8n, with YOLOv8m available for heavier experiments</div>
        <div class="model-cell">Finds candidate objects and provides bounding boxes used by all downstream reasoning stages.</div>
    </div>
    <div class="model-row">
        <div class="model-cell"><strong>Depth Estimation</strong></div>
        <div class="model-cell">Depth Anything V2 preferred, MiDaS DPT Hybrid fallback</div>
        <div class="model-cell">Predicts dense relative depth from a single RGB image so the system can infer scene structure.</div>
    </div>
    <div class="model-row">
        <div class="model-cell"><strong>Semantic Refinement</strong></div>
        <div class="model-cell">CLIP ViT-B/32</div>
        <div class="model-cell">Improves suspicious labels and supports semantic reasoning for object identity and scene interpretation.</div>
    </div>
    <div class="model-row">
        <div class="model-cell"><strong>2D vs 3D Reasoning</strong></div>
        <div class="model-cell">Custom fusion logic</div>
        <div class="model-cell">Uses depth variation, planar fit error, border-center contrast, and semantic bias to classify physical dimensionality.</div>
    </div>
    <div class="model-row">
        <div class="model-cell"><strong>Living vs Non-Living</strong></div>
        <div class="model-cell">Hierarchical decision logic + CLIP support</div>
        <div class="model-cell">Ensures that displayed people on a phone screen are still treated as non-living content in the physical scene.</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="section-card">
    <div class="section-title">Example Data Flow</div>
    <div class="section-text">
        <strong>Case 1: Real person in front of camera</strong><br>
        RGB frame → YOLO detects person → depth map shows strong body structure → fusion reasoner predicts <strong>3D</strong> →
        living head predicts <strong>living</strong>.
        <br><br>
        <strong>Case 2: Person shown inside phone screen</strong><br>
        RGB frame → YOLO detects phone and inner person boxes → depth pattern is flatter inside screen →
        context rule identifies inner box as screen content → fusion reasoner predicts <strong>2D</strong> →
        living decision is forced to <strong>non-living</strong> because the physical entity is a display region.
    </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_model_stack() -> None:
    st.markdown(
        """
<div class="page-intro">
    <h2>Model Stack And Selection Rationale</h2>
    <p>
        This page explains not only what model is used, but why that choice was made for this project.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

    cols = st.columns(3)
    items = [
        ("YOLOv8n", "Used as the default live detector because it gives better real-time performance while still detecting relevant scene objects reliably."),
        ("Depth Anything V2 / MiDaS", "Depth Anything V2 is the preferred quality option. MiDaS DPT Hybrid keeps the project compatible on environments where model support is limited."),
        ("CLIP ViT-B/32", "Used as a semantic helper rather than the main decision-maker. This makes the system more explainable and less dependent on semantic guesses alone."),
    ]
    for column, (title, body) in zip(cols, items):
        with column:
            st.markdown(
                f"""
<div class="mini-card">
    <div class="mini-title">{title}</div>
    <div class="mini-body">{body}</div>
</div>
""",
                unsafe_allow_html=True,
            )

    st.markdown(
        """
<div class="section-card">
    <div class="section-title">Why We Did Not Use Only One Model</div>
    <div class="section-text">
        A single detector cannot solve this capstone problem because detection only says what an object appears to be,
        not whether it is physically present in 3D space or displayed on a flat surface. Likewise, depth alone is not enough
        because realistic images on screens may still show strong internal visual structure. That is why the system uses
        multiple stages and a fusion reasoner.
    </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_demo() -> None:
    st.markdown(
        """
<div class="page-intro">
    <h2>Interactive Demo</h2>
    <p>
        This section runs the actual project pipeline on uploaded or captured images. It is useful for presentation
        because the results and explanation appear together on the same page.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.15, 1])
    with col1:
        uploaded_file = st.file_uploader(
            "Upload an image for analysis",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Useful for curated examples and presentation screenshots.",
        )
    with col2:
        camera_file = st.camera_input("Capture directly from webcam")

    image_bgr = None
    source_name = None
    if camera_file is not None:
        arr = np.frombuffer(camera_file.getvalue(), np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        source_name = "camera_capture"
    elif uploaded_file is not None:
        arr = np.frombuffer(uploaded_file.read(), np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        source_name = Path(uploaded_file.name).stem

    if image_bgr is None:
        st.info("Upload an image or capture one to run the full pipeline.")
        return

    if st.button("Run Smart Depth Vision", use_container_width=True):
        with st.spinner("Running detection, depth estimation, and fusion reasoning..."):
            result, elapsed = analyze_image(image_bgr)

        detections = result.detections
        total_2d = sum(1 for item in detections if item["dimension"] == "2D")
        total_3d = sum(1 for item in detections if item["dimension"] == "3D")
        total_living = sum(1 for item in detections if item["living"] == "living")
        total_nonliving = sum(1 for item in detections if item["living"] == "non-living")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Objects", len(detections))
        m2.metric("3D", total_3d)
        m3.metric("2D", total_2d)
        m4.metric("Living", total_living)
        m5.metric("Non-Living", total_nonliving)

        left, right = st.columns(2)
        with left:
            st.markdown("#### Detection View")
            st.image(bgr_to_rgb(result.annotated_rgb), use_container_width=True)
            st.download_button(
                "Download Detection Result",
                data=image_to_download_bytes(result.annotated_rgb),
                file_name=f"{source_name}_detection.png",
                mime="image/png",
                use_container_width=True,
            )
        with right:
            st.markdown("#### Depth View")
            st.image(bgr_to_rgb(result.depth_colormap), use_container_width=True)
            st.download_button(
                "Download Depth Result",
                data=image_to_download_bytes(result.depth_colormap),
                file_name=f"{source_name}_depth.png",
                mime="image/png",
                use_container_width=True,
            )

        st.caption(f"Processing time: {elapsed:.2f}s")

        st.markdown("#### Detection Summary")
        if not detections:
            st.warning("No valid detections were produced for this image.")
        else:
            for item in detections:
                dim_class = "pill-3d" if item["dimension"] == "3D" else "pill-2d"
                life_class = "pill-living" if item["living"] == "living" else "pill-nonliving"
                st.markdown(
                    f"""
<div class="result-card">
    <div class="result-title">{item['object'].title()}</div>
    <span class="pill {dim_class}">{item['dimension']}</span>
    <span class="pill {life_class}">{item['living']}</span>
    <div style="color:#50555a; font-size:0.93rem; line-height:1.65; margin-top:0.35rem;">
        YOLO label: {item['yolo_object']} |
        YOLO confidence: {item['yolo_confidence']}% |
        Dimension confidence: {item['dimension_confidence']}% |
        Living confidence: {item['living_confidence']}% |
        Method: {item['method']}
    </div>
</div>
""",
                    unsafe_allow_html=True,
                )


def render_results_section() -> None:
    st.markdown(
        """
<div class="page-intro">
    <h2>Results, Strengths, And Future Work</h2>
    <p>
        This section summarizes what the project already demonstrates successfully and what can be improved next.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown(
            """
<div class="section-card">
    <div class="section-title">Current Achievements</div>
    <div class="section-text">
        The system now combines detection, monocular depth, semantic refinement, and context-aware logic into a more
        explainable scene-understanding pipeline. It can distinguish between a real person in front of the camera and
        people shown inside a phone screen, which is the central objective of the project.
    </div>
</div>
""",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
<div class="section-card">
    <div class="section-title">Current Limitations</div>
    <div class="section-text">
        Duplicate detections inside screens can still occur, object naming can still be noisy in some scenes,
        and the final decision still relies on a carefully designed fusion reasoner rather than a dedicated
        end-to-end trained reasoning model.
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

    cols = st.columns(3)
    for column, (title, body) in zip(
        cols,
        [
            ("Strength", "Works with only a normal RGB camera and no dedicated depth hardware."),
            ("Academic Value", "Shows how geometry and semantics can be fused for more human-like visual understanding."),
            ("Future Work", "Train a dedicated fusion model on a custom dataset with phones, posters, mirrors, and real objects."),
        ],
    ):
        with column:
            st.markdown(
                f"""
<div class="mini-card">
    <div class="mini-title">{title}</div>
    <div class="mini-body">{body}</div>
</div>
""",
                unsafe_allow_html=True,
            )


def render_research_metrics() -> None:
    st.markdown(
        """
<div class="page-intro">
    <h2>Research Metrics And Evaluation</h2>
    <p>
        This section is designed for report writing and viva discussion. It reads the latest generated
        evaluation summary and presents the metrics in an understandable format.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

    summary = load_latest_evaluation()
    if summary is None:
        st.info(
            "No evaluation results found yet. Run `python -m evaluation.run_nyu_evaluation --max-images 300` "
            "from the project folder to generate report-ready metrics."
        )
        return

    metrics = summary["metrics"]
    confusion = summary["confusion_matrix"]
    per_class = summary["per_class_accuracy"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy']}%")
    m2.metric("Precision", f"{metrics['precision']}%")
    m3.metric("Recall", f"{metrics['recall']}%")
    m4.metric("F1 Score", f"{metrics['f1_score']}%")

    left, right = st.columns([1, 1.25])
    with left:
        st.markdown(
            f"""
<div class="section-card">
    <div class="section-title">Confusion Matrix</div>
    <div class="section-text">
        True Positive (3D → 3D): <strong>{confusion['TP']}</strong><br>
        True Negative (2D → 2D): <strong>{confusion['TN']}</strong><br>
        False Positive (2D → 3D): <strong>{confusion['FP']}</strong><br>
        False Negative (3D → 2D): <strong>{confusion['FN']}</strong><br><br>
        Detector weights: <strong>{summary['yolo_weights']}</strong><br>
        Depth backend: <strong>{summary['depth_backend']}</strong>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("#### Per-Class Accuracy")
        if per_class:
            table_rows = [
                {
                    "Class": row["class_name"],
                    "Accuracy (%)": row["accuracy"],
                    "Correct": row["correct"],
                    "Total": row["total"],
                }
                for row in per_class[:12]
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.markdown(
        """
<div class="section-card">
    <div class="section-title">How To Use These Results</div>
    <div class="section-text">
        Use these numbers directly in the report under Results and Analysis. Discuss overall accuracy,
        confusion-matrix behavior, hard classes, and the effect of screen-context reasoning on final performance.
        The full outputs are also saved as JSON, CSV, and Markdown inside the evaluation results folder.
    </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    st.sidebar.markdown("## Navigation")
    section = st.sidebar.radio(
        "Choose Section",
        [
            "Overview",
            "Theory",
            "Pipeline",
            "Model Stack",
            "Research Metrics",
            "Interactive Demo",
            "Results and Future Work",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("## Quick Facts")
    st.sidebar.markdown(
        """
- Input: single RGB camera
- Main objective: classify 2D vs 3D scene entities
- Extra objective: living vs non-living reasoning
- Core models: YOLO, monocular depth, CLIP
- Demo mode: upload image or direct capture
"""
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("## Presentation Order")
    st.sidebar.markdown(
        """
1. Start with Overview  
2. Explain Theory  
3. Walk through Pipeline  
4. Show Model Stack  
5. Run Interactive Demo  
6. End with Results and Future Work
"""
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("## Team Use")
    st.sidebar.markdown(
        """
This app is structured so your team can explain:

- what problem is solved
- why it is difficult
- how each model contributes
- how the final decision is produced
"""
    )
    return section


section = render_sidebar()

if section == "Overview":
    render_overview()
elif section == "Theory":
    render_theory()
elif section == "Pipeline":
    render_pipeline()
elif section == "Model Stack":
    render_model_stack()
elif section == "Research Metrics":
    render_research_metrics()
elif section == "Interactive Demo":
    render_demo()
elif section == "Results and Future Work":
    render_results_section()

st.markdown(
    """
<div class="footer-note">
    Smart Depth Vision | B.Tech Capstone Project | Built for explanation, demonstration, and professional presentation
</div>
""",
    unsafe_allow_html=True,
)
