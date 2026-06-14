import streamlit as st
import torch
import numpy as np
from PIL import Image
import time
from pathlib import Path

from model.model import DeepfakeDetector
from model.predict import predict_image
from utils.preprocess import extract_face
from utils.visualize import generate_gradcam

st.set_page_config(
    page_title="IsItAI | Deepfake Detector",
    page_icon="assets/logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #f0f4ff;
    color: #0f1623;
}

.stApp {
    background: #f0f4ff;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1.5px solid #e2e8f8;
}
section[data-testid="stSidebar"] * {
    color: #0f1623 !important;
}

/* ── Header banner ── */
.hero {
    background: linear-gradient(120deg, #1a1aff 0%, #4f46e5 40%, #7c3aed 100%);
    border-radius: 20px;
    padding: 2.8rem 3rem;
    margin-bottom: 2rem;
    display: flex;
    align-items: center;
    gap: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: rgba(255,255,255,0.06);
    border-radius: 50%;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -80px; left: 30%;
    width: 300px; height: 300px;
    background: rgba(255,255,255,0.04);
    border-radius: 50%;
}
.hero-icon {
    font-size: 4rem;
    filter: drop-shadow(0 4px 16px rgba(0,0,0,0.3));
    flex-shrink: 0;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    color: #ffffff;
    margin: 0;
    letter-spacing: -1px;
    line-height: 1.1;
}
.hero-sub {
    font-size: 1rem;
    color: rgba(255,255,255,0.75);
    margin: 0.4rem 0 0 0;
    font-weight: 400;
    letter-spacing: 0.01em;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3);
    color: #fff;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 20px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.7rem;
}

/* ── Upload zone ── */
.upload-zone {
    background: #ffffff;
    border: 2.5px dashed #c7d2fe;
    border-radius: 16px;
    padding: 2.5rem 2rem;
    text-align: center;
    transition: border-color 0.2s;
}
.upload-zone:hover { border-color: #6366f1; }
.upload-icon { font-size: 2.8rem; margin-bottom: 0.5rem; }
.upload-label {
    font-size: 1rem;
    font-weight: 600;
    color: #1e293b;
    margin-bottom: 0.3rem;
}
.upload-hint {
    font-size: 0.8rem;
    color: #94a3b8;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Analyze button ── */
.stButton > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    padding: 0.75rem 2rem !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(79,70,229,0.35) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(79,70,229,0.5) !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
}

/* ── Result cards ── */
.result-wrap {
    border-radius: 18px;
    padding: 2rem;
    margin: 0.5rem 0 1rem 0;
    border: 2px solid transparent;
}
.result-wrap.real {
    background: linear-gradient(135deg, #f0fdf4, #dcfce7);
    border-color: #86efac;
}
.result-wrap.fake {
    background: linear-gradient(135deg, #fff1f2, #ffe4e6);
    border-color: #fca5a5;
}
.result-wrap.uncertain {
    background: linear-gradient(135deg, #fffbeb, #fef3c7);
    border-color: #fcd34d;
}
.verdict-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.3rem;
    font-family: 'JetBrains Mono', monospace;
}
.verdict-text {
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin: 0;
    line-height: 1;
}
.verdict-text.real  { color: #16a34a; }
.verdict-text.fake  { color: #dc2626; }
.verdict-text.uncertain { color: #d97706; }
.verdict-prob {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.9rem;
    color: #475569;
    margin-top: 0.5rem;
}

/* ── Progress bar ── */
.prob-bar-wrap {
    background: #e2e8f0;
    border-radius: 99px;
    height: 10px;
    margin: 0.8rem 0 0.3rem 0;
    overflow: hidden;
}
.prob-bar-fill-fake {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #f87171, #dc2626);
    transition: width 0.6s ease;
}
.prob-bar-fill-real {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #4ade80, #16a34a);
    transition: width 0.6s ease;
}
.prob-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: #94a3b8;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Stat pills ── */
.stat-row {
    display: flex;
    gap: 0.8rem;
    margin-top: 1rem;
    flex-wrap: wrap;
}
.stat-pill {
    background: #ffffff;
    border: 1.5px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.6rem 1rem;
    flex: 1;
    min-width: 110px;
    text-align: center;
}
.stat-pill .sp-label {
    font-size: 0.68rem;
    color: #94a3b8;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-family: 'JetBrains Mono', monospace;
}
.stat-pill .sp-val {
    font-size: 1.4rem;
    font-weight: 800;
    color: #1e293b;
    line-height: 1.2;
}

/* ── Section heading ── */
.section-title {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748b;
    margin: 1.4rem 0 0.6rem 0;
    font-family: 'JetBrains Mono', monospace;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #e2e8f0;
}

/* ── Info card (placeholder) ── */
.placeholder-card {
    background: #ffffff;
    border: 1.5px solid #e2e8f0;
    border-radius: 16px;
    padding: 3rem 2rem;
    text-align: center;
    color: #cbd5e1;
}
.placeholder-card .ph-icon { font-size: 3.5rem; margin-bottom: 0.8rem; }
.placeholder-card .ph-text {
    font-size: 0.85rem;
    font-weight: 500;
    color: #94a3b8;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #ffffff;
    border-radius: 12px;
    padding: 4px;
    border: 1.5px solid #e2e8f0;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.88rem;
    color: #64748b;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important;
}

/* ── Metrics ── */
[data-testid="metric-container"] {
    background: #ffffff;
    border: 1.5px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem !important;
}
[data-testid="metric-container"] label {
    color: #64748b !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}
[data-testid="metric-container"] [data-testid="metric-value"] {
    color: #1e293b !important;
    font-weight: 800 !important;
}

/* ── Slider / toggles ── */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: #4f46e5 !important;
    border-color: #4f46e5 !important;
}

/* ── Model status pills ── */
.status-ok {
    display: inline-flex; align-items: center; gap: 6px;
    background: #f0fdf4; border: 1.5px solid #86efac;
    color: #16a34a; font-weight: 600; font-size: 0.82rem;
    padding: 5px 12px; border-radius: 20px;
}
.status-warn {
    display: inline-flex; align-items: center; gap: 6px;
    background: #fffbeb; border: 1.5px solid #fcd34d;
    color: #d97706; font-weight: 600; font-size: 0.82rem;
    padding: 5px 12px; border-radius: 20px;
}

/* ── About tab cards ── */
.info-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.info-card {
    background: #ffffff;
    border: 1.5px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
}
.info-card .ic-title {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #94a3b8;
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 0.8rem;
}
.info-card .ic-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.3rem 0;
    border-bottom: 1px solid #f1f5f9;
    font-size: 0.88rem;
}
.info-card .ic-row:last-child { border-bottom: none; }
.info-card .ic-key { color: #64748b; font-weight: 500; }
.info-card .ic-val { color: #1e293b; font-weight: 700; }

hr { border-color: #e2e8f0; }
</style>
""", unsafe_allow_html=True)

# ── Hero banner ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-icon">🛡️</div>
    <div>
        <p class="hero-title">DeepShield</p>
        <p class="hero-sub">Detect AI-generated and manipulated face images instantly</p>
        <span class="hero-badge">⚡ MobileNetV3 · PyTorch · CPU-optimized</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='display:flex;align-items:center;gap:10px;margin-bottom:1.2rem;'>
        <span style='font-size:1.5rem;'>🛡️</span>
        <span style='font-size:1.1rem;font-weight:800;color:#0f1623;'>DeepShield</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**⚙️ Detection Settings**")

    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.5, max_value=0.99, value=0.75, step=0.01,
        help="Minimum confidence to give a REAL or FAKE verdict. Below this → UNCERTAIN."
    )

    show_gradcam = st.toggle("Show Grad-CAM Heatmap", value=True,
        help="Highlights which face regions influenced the decision")

    show_face_crop = st.toggle("Show Detected Face", value=True)

    st.divider()

    # Model status
    st.markdown("**🧠 Model**")
    model_path = Path("model/weights/deepfake_detector.pth")
    if model_path.exists():
        st.markdown('<span class="status-ok">● Weights loaded</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-warn">⚠ Demo mode</span>', unsafe_allow_html=True)
        st.caption("Run `python model/train.py` to train the model.")

    st.divider()

    # About — correct info
    st.markdown("**📖 About DeepShield**")
    st.markdown("""
    <div style='font-size:0.82rem; color:#475569; line-height:1.7;'>
        DeepShield uses a <b>MobileNetV3-Small</b> backbone pretrained on ImageNet,
        fine-tuned on the <b>140k Real &amp; Fake Faces</b> dataset (Kaggle).<br><br>
        Faces are detected via <b>MTCNN</b> (Haar cascade fallback), cropped to
        128×128, and classified as real or fake using a custom fully-connected head.<br><br>
        Trained on CPU — optimized for Intel integrated graphics.
    </div>
    """, unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = DeepfakeDetector()
    weights_path = Path("model/weights/deepfake_detector.pth")
    if weights_path.exists():
        state = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        return model, True
    return model, False

model, model_loaded = load_model()

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_img, tab_about = st.tabs(["🖼️  Analyze Image", "📊  Model Info"])

# ══════════════════════════════════════════════════════════════════
# TAB 1 — IMAGE ANALYSIS
# ══════════════════════════════════════════════════════════════════
with tab_img:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-title">Upload Image</div>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, width='stretch',
                     caption=f"📁 {uploaded_file.name}  ·  {image.width}×{image.height}px")
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            analyze_btn = st.button("🔍  Run Detection", type="primary", width='stretch')
        else:
            st.markdown("""
            <div class="upload-zone">
                <div class="upload-icon">📂</div>
                <div class="upload-label">Drop your image here</div>
                <div class="upload-hint">JPG · PNG · WEBP supported</div>
            </div>
            """, unsafe_allow_html=True)
            analyze_btn = False

    with col_right:
        st.markdown('<div class="section-title">Detection Result</div>', unsafe_allow_html=True)

        if uploaded_file and analyze_btn:
            with st.spinner("Analyzing image..."):
                time.sleep(0.4)
                img_np = np.array(image)
                face_crop, face_coords = extract_face(img_np)
                result = predict_image(model, image, model_loaded)
                prob_fake = result["prob_fake"]
                prob_real = 1 - prob_fake

                if prob_fake > confidence_threshold:
                    verdict, css_class, icon = "FAKE", "fake", "🚨"
                elif prob_real > confidence_threshold:
                    verdict, css_class, icon = "AUTHENTIC", "real", "✅"
                else:
                    verdict, css_class, icon = "UNCERTAIN", "uncertain", "⚠️"

            # Main verdict card
            bar_class = "prob-bar-fill-fake" if css_class == "fake" else ("prob-bar-fill-real" if css_class == "real" else "prob-bar-fill-fake")
            bar_pct = prob_fake * 100 if css_class != "real" else prob_real * 100

            st.markdown(f"""
            <div class="result-wrap {css_class}">
                <div class="verdict-label">Verdict</div>
                <div class="verdict-text {css_class}">{icon} {verdict}</div>
                <div class="verdict-prob">
                    Fake probability: <b>{prob_fake*100:.1f}%</b> &nbsp;·&nbsp;
                    Real probability: <b>{prob_real*100:.1f}%</b>
                </div>
                <div class="prob-bar-wrap">
                    <div class="{bar_class}" style="width:{prob_fake*100:.1f}%"></div>
                </div>
                <div class="prob-labels">
                    <span>REAL</span><span>FAKE</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Stat pills
            confidence = max(prob_fake, prob_real) * 100
            st.markdown(f"""
            <div class="stat-row">
                <div class="stat-pill">
                    <div class="sp-label">Fake Score</div>
                    <div class="sp-val" style="color:#dc2626">{prob_fake*100:.1f}%</div>
                </div>
                <div class="stat-pill">
                    <div class="sp-label">Real Score</div>
                    <div class="sp-val" style="color:#16a34a">{prob_real*100:.1f}%</div>
                </div>
                <div class="stat-pill">
                    <div class="sp-label">Confidence</div>
                    <div class="sp-val" style="color:#4f46e5">{confidence:.1f}%</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Face crop
            if show_face_crop:
                st.markdown('<div class="section-title" style="margin-top:1.2rem">Detected Face</div>', unsafe_allow_html=True)
                if face_crop is not None:
                    fc1, fc2 = st.columns([1, 2])
                    with fc1:
                        st.image(face_crop, width='stretch')
                    with fc2:
                        st.markdown(f"""
                        <div style='padding:0.5rem 0; font-size:0.85rem; color:#475569; line-height:1.8;'>
                            <b>Face detected</b> ✓<br>
                            Region fed into MobileNetV3<br>
                            Input: 128 × 128 px
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No face detected — full image was used for analysis.")

            # Grad-CAM
            if show_gradcam and face_crop is not None:
                st.markdown('<div class="section-title" style="margin-top:1rem">Grad-CAM Heatmap</div>', unsafe_allow_html=True)
                heatmap = generate_gradcam(model, image, model_loaded)
                st.image(heatmap, width='stretch',
                         caption="Red regions = areas most influential in the model's decision")

        elif not uploaded_file:
            st.markdown("""
            <div class="placeholder-card">
                <div class="ph-icon">🔬</div>
                <div class="ph-text">Upload an image on the left<br>to see the analysis here</div>
            </div>
            """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# TAB 2 — MODEL INFO
# ══════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown('<div class="section-title">Architecture</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-grid">
        <div class="info-card">
            <div class="ic-title">Model Details</div>
            <div class="ic-row"><span class="ic-key">Backbone</span><span class="ic-val">MobileNetV3-Small</span></div>
            <div class="ic-row"><span class="ic-key">Parameters</span><span class="ic-val">~2.5M</span></div>
            <div class="ic-row"><span class="ic-key">Input Size</span><span class="ic-val">128 × 128 px</span></div>
            <div class="ic-row"><span class="ic-key">Output</span><span class="ic-val">P(fake) ∈ [0,1]</span></div>
            <div class="ic-row"><span class="ic-key">Framework</span><span class="ic-val">PyTorch</span></div>
            <div class="ic-row"><span class="ic-key">Device</span><span class="ic-val">CPU (Intel UHD)</span></div>
        </div>
        <div class="info-card">
            <div class="ic-title">Training Setup</div>
            <div class="ic-row"><span class="ic-key">Dataset</span><span class="ic-val">140k Real &amp; Fake Faces</span></div>
            <div class="ic-row"><span class="ic-key">Subset Used</span><span class="ic-val">5,000 images</span></div>
            <div class="ic-row"><span class="ic-key">Face Detector</span><span class="ic-val">MTCNN + Haar</span></div>
            <div class="ic-row"><span class="ic-key">Loss</span><span class="ic-val">Focal Loss</span></div>
            <div class="ic-row"><span class="ic-key">Optimizer</span><span class="ic-val">AdamW + OneCycleLR</span></div>
            <div class="ic-row"><span class="ic-key">Augmentations</span><span class="ic-val">Flip, Jitter, Crop</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Expected Performance</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Val Accuracy", "81.0%", "5k subset")
    c2.metric("Val F1 Score", "0.818", "5k subset")
    c3.metric("Train Time", "~30 min", "Intel UHD")
    c4.metric("Inference", "<1 sec", "per image")