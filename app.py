import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from model.predict import load_detector, predict_image
from utils.preprocess import DEFAULT_MARGIN, detector_info, extract_face
from utils.video import analyze_video, video_stats
from utils.visualize import generate_gradcam

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

st.set_page_config(page_title="DeepShield | Deepfake Detector", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: #0f1623; }
.stApp { background: #f0f4ff; }
section[data-testid="stSidebar"] { background: #ffffff; border-right: 1.5px solid #e2e8f8; }
section[data-testid="stSidebar"] * { color: #0f1623 !important; }

.hero { background: linear-gradient(120deg, #1a1aff 0%, #4f46e5 40%, #7c3aed 100%); border-radius: 20px;
        padding: 2.4rem 3rem; margin-bottom: 1.6rem; display: flex; align-items: center; gap: 2rem;
        position: relative; overflow: hidden; }
.hero::before { content: ''; position: absolute; top: -60px; right: -60px; width: 220px; height: 220px;
        background: rgba(255,255,255,0.06); border-radius: 50%; }
.hero-icon { font-size: 3.6rem; flex-shrink: 0; }
.hero-title { font-size: 2.4rem; font-weight: 800; color: #fff; margin: 0; letter-spacing: -1px; line-height: 1.1; }
.hero-sub { font-size: 1rem; color: rgba(255,255,255,0.8); margin: 0.4rem 0 0 0; }
.hero-badge { display: inline-block; background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.3);
        color: #fff; font-size: 0.72rem; font-weight: 600; padding: 3px 10px; border-radius: 20px;
        letter-spacing: 0.08em; text-transform: uppercase; margin-top: 0.7rem; }

.section-title { font-size: 0.75rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;
        color: #64748b; margin: 1.2rem 0 0.6rem 0; font-family: 'JetBrains Mono', monospace;
        display: flex; align-items: center; gap: 0.5rem; }
.section-title::after { content: ''; flex: 1; height: 1px; background: #d9e0f5; }

.upload-zone { background: #fff; border: 2.5px dashed #c7d2fe; border-radius: 16px; padding: 2.5rem 2rem; text-align: center; }
.upload-icon { font-size: 2.8rem; margin-bottom: 0.5rem; }
.upload-label { font-size: 1rem; font-weight: 600; color: #1e293b; }
.upload-hint { font-size: 0.8rem; color: #64748b; font-family: 'JetBrains Mono', monospace; }

.stButton > button { background: linear-gradient(135deg, #4f46e5, #7c3aed) !important; color: white !important;
        border: none !important; border-radius: 12px !important; font-weight: 700 !important;
        padding: 0.75rem 2rem !important; transition: all 0.2s ease !important;
        box-shadow: 0 4px 15px rgba(79,70,229,0.35) !important; }
.stButton > button:hover { transform: translateY(-2px) !important; box-shadow: 0 8px 25px rgba(79,70,229,0.5) !important; }

.result-wrap { border-radius: 18px; padding: 1.8rem; margin: 0.5rem 0 1rem 0; border: 2px solid transparent; }
.result-wrap.real { background: linear-gradient(135deg, #f0fdf4, #dcfce7); border-color: #86efac; }
.result-wrap.fake { background: linear-gradient(135deg, #fff1f2, #ffe4e6); border-color: #fca5a5; }
.result-wrap.uncertain { background: linear-gradient(135deg, #fffbeb, #fef3c7); border-color: #fcd34d; }
.verdict-label { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase;
        color: #64748b; margin-bottom: 0.3rem; font-family: 'JetBrains Mono', monospace; }
.verdict-text { font-size: 2.3rem; font-weight: 800; letter-spacing: -0.5px; line-height: 1; }
.verdict-text.real { color: #15803d; } .verdict-text.fake { color: #dc2626; } .verdict-text.uncertain { color: #b45309; }
.verdict-prob { font-family: 'JetBrains Mono', monospace; font-size: 0.88rem; color: #475569; margin-top: 0.5rem; }

.prob-bar-wrap { position: relative; background: #e2e8f0; border-radius: 99px; height: 10px; margin: 1rem 0 0.3rem 0; }
.prob-bar-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #4ade80, #f59e0b, #dc2626); }
.prob-marker { position: absolute; top: -4px; bottom: -4px; width: 3px; background: #0f1623; border-radius: 2px; }
.prob-labels { display: flex; justify-content: space-between; font-size: 0.72rem; color: #64748b;
        font-family: 'JetBrains Mono', monospace; }

.stat-row { display: flex; gap: 0.8rem; margin-top: 1rem; flex-wrap: wrap; }
.stat-pill { background: #fff; border: 1.5px solid #e2e8f0; border-radius: 10px; padding: 0.6rem 1rem;
        flex: 1; min-width: 110px; text-align: center; }
.sp-label { font-size: 0.68rem; color: #64748b; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.08em; font-family: 'JetBrains Mono', monospace; }
.sp-val { font-size: 1.4rem; font-weight: 800; color: #1e293b; line-height: 1.2; }

.placeholder-card { background: #fff; border: 1.5px solid #e2e8f0; border-radius: 16px; padding: 3rem 2rem; text-align: center; }
.ph-icon { font-size: 3.2rem; margin-bottom: 0.8rem; }
.ph-text { font-size: 0.85rem; font-weight: 500; color: #64748b; font-family: 'JetBrains Mono', monospace; }

.note { background: #fff; border-left: 4px solid #c7d2fe; border-radius: 8px; padding: 0.7rem 1rem;
        font-size: 0.82rem; color: #475569; margin-top: 0.8rem; line-height: 1.6; }

.stTabs [data-baseweb="tab-list"] { background: #ffffff; border-radius: 12px; padding: 4px; border: 1.5px solid #e2e8f0; gap: 4px; }
.stTabs [data-baseweb="tab"] { border-radius: 8px; font-weight: 600; font-size: 0.88rem; color: #64748b; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, #4f46e5, #7c3aed) !important; color: white !important; }

[data-testid="metric-container"] { background: #ffffff; border: 1.5px solid #e2e8f0; border-radius: 12px; padding: 1rem !important; }

.status-ok { display: inline-flex; align-items: center; gap: 6px; background: #f0fdf4; border: 1.5px solid #86efac;
        color: #15803d; font-weight: 600; font-size: 0.82rem; padding: 5px 12px; border-radius: 20px; }
.status-bad { display: inline-flex; align-items: center; gap: 6px; background: #fff1f2; border: 1.5px solid #fca5a5;
        color: #b91c1c; font-weight: 600; font-size: 0.82rem; padding: 5px 12px; border-radius: 20px; }

.info-card { background: #ffffff; border: 1.5px solid #e2e8f0; border-radius: 14px; padding: 1.2rem 1.4rem; }
.ic-title { font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em; color: #64748b;
        font-family: 'JetBrains Mono', monospace; margin-bottom: 0.8rem; }
.ic-row { display: flex; justify-content: space-between; padding: 0.3rem 0; border-bottom: 1px solid #f1f5f9; font-size: 0.88rem; }
.ic-row:last-child { border-bottom: none; }
.ic-key { color: #64748b; font-weight: 500; } .ic-val { color: #1e293b; font-weight: 700; text-align: right; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ── helpers ────────────────────────────────────────────────────────────────────
def read_json(name):
    try:
        return json.loads((REPORTS / name).read_text())
    except Exception:
        return None


def decide(p_fake, threshold, band):
    if p_fake >= threshold + band:
        return "FAKE", "fake", "🚨"
    if p_fake <= threshold - band:
        return "AUTHENTIC", "real", "✅"
    return "UNCERTAIN", "uncertain", "⚠️"


def load_upload(file):
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")   # respect phone rotation
    img.thumbnail((1600, 1600))
    return img


def with_box(img, box):
    out = img.copy()
    ImageDraw.Draw(out).rectangle(box, outline=(79, 70, 229), width=max(3, img.width // 150))
    return out


@st.cache_resource(show_spinner="Loading model...")
def get_detector():
    return load_detector()


model, meta = get_detector()


@st.cache_resource(show_spinner="Preparing face detector...")
def get_face_detector():
    return detector_info()      # first run downloads OpenCV's ~230 kB YuNet model (checksum-verified)


face_det = get_face_detector()
saved_thr = (read_json("threshold.json") or {}).get("recommended", 0.5)

# ── hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero"><div class="hero-icon">🛡️</div><div>
  <p class="hero-title">DeepShield</p>
  <p class="hero-sub">Check whether a face photo looks AI-generated</p>
  <span class="hero-badge">MobileNetV3-Small · PyTorch · Grad-CAM</span>
</div></div>
""", unsafe_allow_html=True)

# ── sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ DeepShield")
    st.markdown("**Model**")
    if model is not None:
        st.markdown('<span class="status-ok">● Weights loaded</span>', unsafe_allow_html=True)
        st.caption(f"Input size {meta['img_size']}px"
                   + (f" · trained {meta['epoch']} epochs" if meta.get("epoch") else " · legacy checkpoint"))
    else:
        st.markdown('<span class="status-bad">● No model</span>', unsafe_allow_html=True)
        st.caption(meta.get("error", ""))

    st.markdown("**Face detector**")
    if face_det["fallback"]:
        st.markdown('<span class="status-bad">● Haar fallback</span>', unsafe_allow_html=True)
        st.caption(face_det["note"])
    else:
        st.markdown('<span class="status-ok">● OpenCV YuNet</span>', unsafe_allow_html=True)
        st.caption("DNN face detector from OpenCV")

    st.divider()
    st.markdown("**Decision**")
    threshold = st.slider("Decision threshold", 0.05, 0.95, float(round(saved_thr, 2)), 0.01,
                          help="P(fake) at or above this counts as fake. The default was chosen on the validation "
                               "split by evaluate.py (0.50 if you haven't run it).")
    band = st.slider("Uncertainty band (±)", 0.0, 0.25, 0.10, 0.01,
                     help="Scores this close to the threshold are reported as UNCERTAIN.")

    st.divider()
    st.markdown("**Face crop**")
    margin = st.slider("Crop margin", 0.1, 0.8, float(DEFAULT_MARGIN), 0.05,
                       help="Extra context around the detected face. The training images are loosely framed faces, "
                            "so a margin that is too tight can hurt accuracy.")
    allow_whole = st.toggle("If no face is found, analyze the whole image", value=False,
                            help="Less reliable: the model was trained on face crops only.")
    tta = st.toggle("Average with mirrored image", value=True,
                    help="Scores the image and its mirror image and averages them.")
    show_gradcam = st.toggle("Show Grad-CAM heatmap", value=True)

    st.divider()
    st.markdown("**About**")
    st.markdown(
        "<div style='font-size:0.82rem;color:#475569;line-height:1.7'>"
        "A <b>MobileNetV3-Small</b> (ImageNet-pretrained) fine-tuned on the <b>140k Real and Fake Faces</b> "
        "dataset: real photos vs. StyleGAN-generated faces. Faces are found with "
        f"<b>{face_det['name']}</b> and cropped before scoring. Videos are analyzed frame by frame."
        "</div>", unsafe_allow_html=True)

tab_img, tab_vid, tab_info = st.tabs(["🖼️  Analyze image", "🎬  Analyze video", "📊  Model & results"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 - analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab_img:
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown('<div class="section-title">Upload image</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
        preview_slot = st.empty()
        analyze_btn = False
        image = None
        if uploaded:
            image = load_upload(uploaded)
            analyze_btn = st.button("🔍  Run detection", type="primary", width="stretch",
                                    disabled=model is None)
        else:
            preview_slot.markdown("""
            <div class="upload-zone"><div class="upload-icon">📂</div>
            <div class="upload-label">Drop a photo with a face here</div>
            <div class="upload-hint">JPG · PNG · WEBP</div></div>""", unsafe_allow_html=True)

    state_key = (uploaded.name, uploaded.size, round(margin, 2), tta, allow_whole) if uploaded else None

    if analyze_btn:
        with st.spinner("Analyzing..."):
            face = extract_face(image, margin)
            crop, used_whole = face.crop, False
            if crop is None and allow_whole:
                crop, used_whole = image, True
            result = predict_image(model, meta, crop, tta) if crop is not None else None
            st.session_state["analysis"] = {"key": state_key, "face": face, "crop": crop, "used_whole": used_whole,
                                            "result": result, "cam": None, "cam_err": None, "cam_done": False}

    analysis = st.session_state.get("analysis")
    if analysis is not None and analysis["key"] != state_key:
        analysis = None

    if uploaded:
        shown = with_box(image, analysis["face"].box) if analysis and analysis["face"].box else image
        preview_slot.image(shown, width="stretch", caption=f"{uploaded.name} · {image.width}×{image.height}px")

    with col_right:
        st.markdown('<div class="section-title">Detection result</div>', unsafe_allow_html=True)

        if model is None:
            st.error(meta.get("error", "Model not loaded."))
        elif not uploaded:
            st.markdown('<div class="placeholder-card"><div class="ph-icon">🔬</div>'
                        '<div class="ph-text">Upload an image on the left<br>to see the analysis here</div></div>',
                        unsafe_allow_html=True)
        elif analysis is None:
            st.markdown('<div class="placeholder-card"><div class="ph-icon">👈</div>'
                        '<div class="ph-text">Press “Run detection”</div></div>', unsafe_allow_html=True)
        elif analysis["crop"] is None:
            st.error("No face was detected, so no verdict was given. The model only works on faces — "
                     "try a clearer, front-facing photo, or enable “analyze the whole image” in the sidebar "
                     "(less reliable).")
        elif not analysis["result"]["ok"]:
            st.error(analysis["result"]["error"])
        else:
            res, face = analysis["result"], analysis["face"]
            p_fake, p_real = res["prob_fake"], res["prob_real"]
            verdict, css, icon = decide(p_fake, threshold, band)

            st.markdown(f"""
            <div class="result-wrap {css}">
              <div class="verdict-label">Verdict</div>
              <div class="verdict-text {css}">{icon} {verdict}</div>
              <div class="verdict-prob">Estimated chance of being fake: <b>{p_fake*100:.1f}%</b></div>
              <div class="prob-bar-wrap">
                <div class="prob-bar-fill" style="width:{p_fake*100:.1f}%"></div>
                <div class="prob-marker" style="left:calc({threshold*100:.1f}% - 1px)"></div>
              </div>
              <div class="prob-labels"><span>0% (real)</span><span>▎decision threshold {threshold:.2f}</span><span>100% (fake)</span></div>
            </div>
            <div class="stat-row">
              <div class="stat-pill"><div class="sp-label">P(fake)</div><div class="sp-val" style="color:#dc2626">{p_fake*100:.1f}%</div></div>
              <div class="stat-pill"><div class="sp-label">P(real)</div><div class="sp-val" style="color:#15803d">{p_real*100:.1f}%</div></div>
              <div class="stat-pill"><div class="sp-label">Threshold</div><div class="sp-val" style="color:#4f46e5">{threshold:.2f} ± {band:.2f}</div></div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="section-title">What the model looked at</div>', unsafe_allow_html=True)
            c1, c2 = st.columns([1, 1.4])
            with c1:
                st.image(analysis["crop"], width="stretch")
            with c2:
                if analysis["used_whole"]:
                    st.warning("No face found — the whole image was analyzed. Treat this result with extra caution.")
                else:
                    extra = f" ({face.n_faces} faces found; the largest was analyzed)" if face.n_faces > 1 else ""
                    st.markdown(f"**Face crop** found with {face.method}{extra}. This crop — not the full photo — "
                                f"was resized to {meta['img_size']}×{meta['img_size']}px and scored.")

            if show_gradcam:
                if not analysis["cam_done"]:
                    cam, err = generate_gradcam(model, meta, analysis["crop"])
                    analysis.update(cam=cam, cam_err=err, cam_done=True)
                st.markdown('<div class="section-title">Grad-CAM</div>', unsafe_allow_html=True)
                if analysis["cam"] is not None:
                    st.image(analysis["cam"], width="stretch",
                             caption="Warm colours: regions that pushed the score toward FAKE")
                else:
                    st.info(analysis["cam_err"] or "Heatmap unavailable.")

            st.markdown('<div class="note">This is a probability estimate, not proof. The model was trained on '
                        'real photos versus StyleGAN-generated faces, so it can miss face-swaps and newer generators, '
                        'and may be wrong on heavily edited or low-quality photos. A heatmap shows what the model '
                        'reacted to, not why an image is fake.</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 - video analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab_vid:
    vcol_l, vcol_r = st.columns(2, gap="large")

    with vcol_l:
        st.markdown('<div class="section-title">Upload video</div>', unsafe_allow_html=True)
        vfile = st.file_uploader("Upload video", type=["mp4", "mov", "avi", "mkv", "webm"],
                                 label_visibility="collapsed", key="video_upload")
        n_sample = st.slider("Frames to analyze", 8, 64, 24, 4, key="video_frames",
                             help="Spread evenly across the video. More frames = more reliable, but slower.")
        vbtn = False
        if vfile:
            st.video(vfile)
            vbtn = st.button("🎬  Run video detection", type="primary", width="stretch",
                             disabled=model is None, key="video_btn")
        else:
            st.markdown("""
            <div class="upload-zone"><div class="upload-icon">🎞️</div>
            <div class="upload-label">Drop a short clip with a face here</div>
            <div class="upload-hint">MP4 · MOV · AVI · MKV · WEBM</div></div>""", unsafe_allow_html=True)

    vkey = (vfile.name, vfile.size, n_sample, round(margin, 2), tta) if vfile else None

    if vbtn:
        bar = st.progress(0.0, text="Starting...")
        with tempfile.TemporaryDirectory() as td:
            vpath = Path(td) / ("clip" + (Path(vfile.name).suffix.lower() or ".mp4"))
            vpath.write_bytes(vfile.getvalue())
            vres = analyze_video(vpath, model, meta, n_sample, margin, tta,
                                 progress=lambda f, t: bar.progress(min(max(f, 0.0), 1.0), text=t))
        bar.empty()
        st.session_state["video_analysis"] = {"key": vkey, "res": vres, "cam": None, "cam_err": None, "cam_done": False}

    va = st.session_state.get("video_analysis")
    if va is not None and va["key"] != vkey:
        va = None

    with vcol_r:
        st.markdown('<div class="section-title">Video verdict</div>', unsafe_allow_html=True)
        if model is None:
            st.error(meta.get("error", "Model not loaded."))
        elif not vfile:
            st.markdown('<div class="placeholder-card"><div class="ph-icon">🎬</div>'
                        '<div class="ph-text">Upload a video on the left<br>to see the analysis here</div></div>',
                        unsafe_allow_html=True)
        elif va is None:
            st.markdown('<div class="placeholder-card"><div class="ph-icon">👈</div>'
                        '<div class="ph-text">Press “Run video detection”</div></div>', unsafe_allow_html=True)
        elif not va["res"]["ok"]:
            st.error(va["res"]["error"])
        else:
            res = va["res"]
            scored = [f for f in res["frames"] if f.p_fake is not None]
            stats = video_stats([f.p_fake for f in scored], threshold)
            verdict, css, icon = decide(stats["mean"], threshold, band)

            st.markdown(f"""
            <div class="result-wrap {css}">
              <div class="verdict-label">Video verdict</div>
              <div class="verdict-text {css}">{icon} {verdict}</div>
              <div class="verdict-prob">Average chance of being fake: <b>{stats['mean']*100:.1f}%</b>
                over {stats['n']} frames with a face</div>
              <div class="prob-bar-wrap">
                <div class="prob-bar-fill" style="width:{stats['mean']*100:.1f}%"></div>
                <div class="prob-marker" style="left:calc({threshold*100:.1f}% - 1px)"></div>
              </div>
              <div class="prob-labels"><span>0% (real)</span><span>▎decision threshold {threshold:.2f}</span><span>100% (fake)</span></div>
            </div>
            <div class="stat-row">
              <div class="stat-pill"><div class="sp-label">Faces found</div><div class="sp-val">{res['n_with_face']}/{res['n_sampled']}</div></div>
              <div class="stat-pill"><div class="sp-label">Frames flagged</div><div class="sp-val" style="color:#dc2626">{stats['flagged']}/{stats['n']}</div></div>
              <div class="stat-pill"><div class="sp-label">Score spread</div><div class="sp-val" style="color:#4f46e5">±{stats['std']:.2f}</div></div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="section-title">Score over time</div>', unsafe_allow_html=True)
            by_time = res["fps"] > 0
            df = pd.DataFrame({"P(fake)": [f.p_fake for f in scored], "Decision threshold": threshold},
                              index=pd.Index([f.time_s if by_time else f.index for f in scored],
                                             name="seconds" if by_time else "frame"))
            st.line_chart(df, height=220)

            st.markdown('<div class="section-title">Most suspicious frames</div>', unsafe_allow_html=True)
            top = sorted(scored, key=lambda f: f.p_fake, reverse=True)[:4]
            for col, f in zip(st.columns(len(top)), top):
                when = f"{f.time_s:.1f}s" if f.time_s is not None else f"frame {f.index}"
                col.image(f.crop, width="stretch", caption=f"{when} · {f.p_fake*100:.0f}% fake")

            if show_gradcam:
                if not va["cam_done"]:
                    cam, err = generate_gradcam(model, meta, top[0].crop)
                    va.update(cam=cam, cam_err=err, cam_done=True)
                st.markdown('<div class="section-title">Grad-CAM (most suspicious frame)</div>', unsafe_allow_html=True)
                if va["cam"] is not None:
                    st.image(va["cam"], width="stretch", caption="Warm colours: regions that pushed the score toward FAKE")
                else:
                    st.info(va["cam_err"] or "Heatmap unavailable.")

            t = res["timing"]
            st.caption(f"{res['n_sampled']} frames analyzed in {t['total']:.1f}s · reading {t['read']:.1f}s · "
                       f"face detection ({res['detector']}) {t['detect']:.1f}s · scoring {t['score']:.1f}s")
            st.markdown('<div class="note">The video score is the average of single-frame predictions. The model '
                        'does not look at motion, lip-sync or audio, and the decision threshold was tuned on still '
                        'images, so treat this as a screening signal, not proof.</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 - model & measured results
# ══════════════════════════════════════════════════════════════════════════════
with tab_info:
    st.markdown('<div class="section-title">Model</div>', unsafe_allow_html=True)
    rows = [("Backbone", "MobileNetV3-Small (~2.5M parameters)"),
            ("Input", f"{meta['img_size']}×{meta['img_size']} RGB face crop" if model else "—"),
            ("Output", "P(real); P(fake) = 1 − P(real)"),
            ("Face detector", face_det["name"]),
            ("Training data", "140k Real and Fake Faces (Kaggle)"),
            ("Checkpoint", (f"trained {meta['epoch']} epochs" if meta.get("epoch") else "legacy / unknown") if model else "—")]
    st.markdown('<div class="info-card">' + "".join(
        f'<div class="ic-row"><span class="ic-key">{k}</span><span class="ic-val">{v}</span></div>' for k, v in rows)
        + "</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Measured results (held-out test split)</div>', unsafe_allow_html=True)
    test = read_json("metrics_test.json")
    if test:
        m = test["at_chosen"]
        cols = st.columns(5)
        for col, (label, key) in zip(cols, [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                                            ("F1", "f1"), ("ROC-AUC", "auc")]):
            col.metric(label, f"{m[key]:.1%}" if key != "auc" else f"{m[key]:.3f}")
        st.caption(f"{m['n']:,} test images · threshold {m['threshold']:.2f} · "
                   f"real photos wrongly flagged fake: {m['fpr']:.1%} · fakes missed: {m['fnr']:.1%}")
        imgs = [REPORTS / f for f in ("confusion_test.png", "roc_test.png", "scores_test.png") if (REPORTS / f).exists()]
        if imgs:
            for col, path in zip(st.columns(len(imgs)), imgs):
                col.image(str(path), width="stretch")
    else:
        st.info("No evaluation results yet. Run `python model/evaluate.py --split valid` and then "
                "`python model/evaluate.py --split test`; the numbers will appear here.")

    ood = read_json("metrics_ood.json")
    if ood:
        st.markdown('<div class="section-title">Your own photos (generalisation check)</div>', unsafe_allow_html=True)
        m = ood["metrics"]
        c = st.columns(4)
        c[0].metric("Images", ood["images"])
        c[1].metric("Face found", f"{(ood['images'] - ood['no_face']) / max(ood['images'], 1):.0%}")
        c[2].metric("Accuracy", f"{m['accuracy']:.1%}")
        c[3].metric("ROC-AUC", f"{m['auc']:.3f}")

    vid = read_json("metrics_video.json")
    if vid:
        st.markdown('<div class="section-title">Videos (video-level results)</div>', unsafe_allow_html=True)
        m = vid["metrics"]
        c = st.columns(4)
        c[0].metric("Videos scored", vid["videos"])
        c[1].metric("Accuracy", f"{m['accuracy']:.1%}")
        c[2].metric("ROC-AUC", f"{m['auc']:.3f}")
        c[3].metric("Frames per video", vid["frames_per_video"])
        st.caption("Video score = mean P(fake) over sampled frames with a face. "
                   "Small video sets give noisy numbers.")

    st.markdown('<div class="section-title">Limitations</div>', unsafe_allow_html=True)
    st.markdown(
        "- Trained on one kind of fake (StyleGAN faces); face-swaps and diffusion images may not be caught.\n"
        "- Works on faces only; a photo with no detectable face gets no verdict.\n"
        "- Video scores average single-frame predictions; motion, lip-sync and audio are not examined.\n"
        "- Compression, filters and heavy editing can change the score.\n"
        "- Results are probabilities, not proof.")
