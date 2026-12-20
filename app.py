"""
ID Card Wearing Detection System
=================================
Streamlit Web App — Full-Featured Dashboard

Modes:
  • Photo Upload  — Upload any JPG/PNG and detect ID cards instantly.
  • Live Camera   — Snap a frame from your webcam and analyse it.

Pipeline:
  Stage 1  → YOLO Person Detection (COCO 'person' class)
  Stage 2  → Fine-Tuned YOLO ID-Card / Lanyard Detector  (best.pt)
  Stage 3  → Geometric Upper-Body Association Engine
  Stage 4  → Blur / Distance Filter (flag far-away / out-of-focus people)
"""

import io
import time
import cv2
import numpy as np
import streamlit as st
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────────────────────
# Page config  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ID Card Detection System",
    page_icon="🪪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global typography ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Header ── */
.app-title {
    font-size: 2.6rem; font-weight: 800; letter-spacing: -0.5px;
    background: linear-gradient(135deg, #3b82f6 0%, #10b981 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}
.app-subtitle {
    color: #64748b; font-size: 1.05rem; margin-top: 0; margin-bottom: 1.6rem;
}

/* ── Status badges ── */
.badge {
    display: inline-block; padding: 5px 14px; border-radius: 999px;
    font-weight: 700; font-size: 0.88rem; letter-spacing: 0.5px;
}
.badge-detected  { background: #dcfce7; color: #166534; border: 1.5px solid #4ade80; }
.badge-no-card   { background: #fff7ed; color: #9a3412; border: 1.5px solid #fb923c; }
.badge-uncertain { background: #fefce8; color: #854d0e; border: 1.5px solid #facc15; }

/* ── Metric cards ── */
.metric-card {
    background: #f8fafc; border: 1px solid #e2e8f0;
    border-radius: 12px; padding: 18px 20px; text-align: center;
}
.metric-value { font-size: 2.4rem; font-weight: 800; margin: 0; }
.metric-label { font-size: 0.82rem; color: #64748b; font-weight: 600; margin: 0; text-transform: uppercase; letter-spacing: 0.5px; }

/* ── Section divider ── */
.section-divider { border: none; border-top: 1px solid #e2e8f0; margin: 1.8rem 0; }

/* ── Result container ── */
.result-box {
    background: #f8fafc; border: 1px solid #e2e8f0;
    border-radius: 14px; padding: 1.2rem 1.5rem; margin-bottom: 1rem;
}

/* ── Streamlit overrides ── */
div[data-testid="stSidebar"] { background: #0f172a !important; }
div[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
div[data-testid="stSidebar"] .stSlider > label { color: #94a3b8 !important; }
button[kind="primary"] { background: linear-gradient(135deg,#3b82f6,#1d4ed8) !important; border:none !important; font-weight:700 !important; }
button[kind="secondary"] { border: 1.5px solid #3b82f6 !important; color: #3b82f6 !important; font-weight:600 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model loader  (cached – loads once, reused every rerun)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models(person_model_path: str, card_model_path: str):
    person_model = YOLO(person_model_path)
    card_path = Path(card_model_path)
    card_model = YOLO(str(card_path)) if card_path.exists() else None
    return person_model, card_model


# ─────────────────────────────────────────────────────────────────────────────
# Core detection engine
# ─────────────────────────────────────────────────────────────────────────────
def _box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def run_detection(img_bgr, person_model, card_model,
                  person_conf, card_conf, blur_thresh, min_rel_h):
    """
    Run the shared false-positive-hardened pipeline on a BGR image.
    Returns (annotated_bgr, stats_dict).
    """
    from id_card_pipeline import (
        DEFAULT_NMS_IOU,
        STATUS_NO_CARD,
        STATUS_UNCERTAIN,
        STATUS_WEARING,
        run_id_detection,
    )

    annotated, stats = run_id_detection(
        img_bgr=img_bgr,
        person_model=person_model,
        card_model=card_model,
        person_conf=person_conf,
        card_conf=card_conf,
        blur_thresh=blur_thresh,
        min_rel_h=min_rel_h,
        nms_iou=DEFAULT_NMS_IOU,
        stabilizer=None,
    )

    person_results = []
    for p in stats["people"]:
        code = p["status"]
        legacy_code = "DETECTED" if code == STATUS_WEARING else code
        if code == STATUS_WEARING:
            display = "✅ Wearing ID Card"
        elif code == STATUS_NO_CARD:
            display = "❌ No ID Card"
        else:
            display = "⚠️ Uncertain"
        person_results.append({
            "Person":                f"Person {p['id']}",
            "Status":                display,
            "Status Code":           legacy_code,
            "ID Card":               "✅ Yes" if p["has_card"] else "❌ No",
            "Card Confidence":       f"{p['card_conf']:.0%}" if p["card_conf"] is not None else "—",
            "Sharpness (Laplacian)": f"{p['sharpness']:.1f}",
            "Frame Coverage":        f"{p['frame_cover']:.0%}",
            "Reason":                p.get("reason", ""),
        })

    return annotated, {
        "total_people":      stats["total_people"],
        "total_cards":       stats["total_cards"],
        "detected_count":    stats["detected"],
        "no_card_count":     stats["no_card"],
        "uncertain_count":   stats["uncertain"],
        "unassociated":      stats["unassociated"],
        "details":           person_results,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helper: show result metrics + detail table
# ─────────────────────────────────────────────────────────────────────────────
def show_stats(stats: dict):
    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        (c1, "👥 People",      stats["total_people"],    "#3b82f6"),
        (c2, "✅ Wearing ID",  stats["detected_count"],  "#10b981"),
        (c3, "❌ No ID Card",  stats["no_card_count"],   "#f97316"),
        (c4, "⚠️ Uncertain",   stats["uncertain_count"], "#eab308"),
    ]
    for col, label, val, color in metrics:
        col.markdown(f"""
        <div class="metric-card">
            <p class="metric-value" style="color:{color};">{val}</p>
            <p class="metric-label">{label}</p>
        </div>""", unsafe_allow_html=True)

    if stats["details"]:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 🔎 Per-Person Details")
        st.dataframe(stats["details"], use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: display annotated image + download button
# ─────────────────────────────────────────────────────────────────────────────
def show_result_image(annotated_bgr, caption="Detection Result"):
    rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    st.image(rgb, caption=caption, use_container_width=True)

    # Download button
    pil_img = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=92)
    st.download_button(
        label="⬇️  Download Annotated Image",
        data=buf.getvalue(),
        file_name="id_detection_result.jpg",
        mime="image/jpeg",
        use_container_width=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# ██████████████████  MAIN APP  ██████████████████
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown('<p class="app-title">🪪 ID Card Detection System</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-subtitle">YOLO-powered real-time detection · '
        'Photo Upload &amp; Live Camera &nbsp;|&nbsp; '
        'Two-Stage Deep Learning Pipeline</p>',
        unsafe_allow_html=True
    )

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚙️ Detection Settings")
        st.markdown("---")

        person_conf = st.slider(
            "🧍 Person Confidence", 0.10, 0.90, 0.35, 0.05,
            help="Minimum confidence to accept a person detection."
        )
        card_conf = st.slider(
            "🪪 ID Card Confidence", 0.10, 0.95, 0.70, 0.05,
            help="Minimum confidence to accept an ID card detection (hard floor: 0.70 for Wearing ID Card)."
        )

        st.markdown("---")
        st.markdown("### 🌫️ Blur & Distance Filter")
        min_rel_h = st.slider(
            "Min Frame Coverage", 0.10, 0.60, 0.35, 0.05,
            help="Subjects whose height is below this fraction of the frame are treated as background."
        )
        blur_thresh = st.slider(
            "Blur Threshold", 10.0, 300.0, 100.0, 10.0,
            help="Laplacian variance below this is considered blurry/distant."
        )

        st.markdown("---")
        st.markdown("### 🗂️ Model Paths")
        card_weights = st.text_input(
            "ID Card Model Weights",
            "runs/detect/id_card_training/weights/best.pt"
        )

        weights_ok = Path(card_weights).exists()
        if weights_ok:
            st.success("✅ Custom model loaded")
        else:
            st.error("❌ best.pt not found — using base person detector only")

        st.markdown("---")
        st.markdown("### ℹ️ Quick Guide")
        st.info(
            "**Photo Upload**: Upload any image for instant analysis.\n\n"
            "**Live Camera**: Capture a live webcam frame and detect.\n\n"
            "**Benchmark**: Test on built-in sample images.\n\n"
            "🟢 Green = Wearing ID\n"
            "🔴 Orange = No ID\n"
            "🟡 Gold = Uncertain"
        )

    # Load models
    person_model, card_model = load_models("yolo11n.pt", card_weights)

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab_upload, tab_camera, tab_benchmark, tab_about = st.tabs([
        "📤 Photo Upload",
        "📷 Live Camera",
        "📊 Benchmark Tests",
        "📖 About",
    ])

    # ═══════════════════════════════════════════════════════════════════
    # TAB 1 — PHOTO UPLOAD
    # ═══════════════════════════════════════════════════════════════════
    with tab_upload:
        st.markdown("### 📤 Upload a Photo for ID Card Detection")
        st.markdown(
            "Upload any image (JPG, JPEG, PNG). "
            "The system will detect all persons and determine who is wearing an ID card."
        )

        uploaded = st.file_uploader(
            "Drop or browse an image file",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

        if uploaded is not None:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if img_bgr is None:
                st.error("Could not decode image. Please try a different file.")
            else:
                col_orig, col_result = st.columns(2, gap="medium")

                with col_orig:
                    st.markdown("**Original Image**")
                    orig_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    st.image(orig_rgb, use_container_width=True,
                             caption=f"{img_bgr.shape[1]}×{img_bgr.shape[0]} px")

                with col_result:
                    st.markdown("**Detection Result**")
                    with st.spinner("Running YOLO detection…"):
                        t0 = time.perf_counter()
                        annotated_bgr, stats = run_detection(
                            img_bgr, person_model, card_model,
                            person_conf, card_conf, blur_thresh, min_rel_h
                        )
                        elapsed = time.perf_counter() - t0

                    show_result_image(annotated_bgr, f"Processed in {elapsed:.2f}s")

                st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
                show_stats(stats)
        else:
            st.markdown("""
            <div style="border:2px dashed #cbd5e1;border-radius:14px;
                        padding:3rem;text-align:center;background:#f8fafc;margin-top:1rem;">
                <p style="font-size:3rem;margin:0;">🖼️</p>
                <p style="color:#64748b;font-size:1.05rem;margin:0.5rem 0 0;">
                    Drag &amp; drop an image here, or click <b>Browse files</b>
                </p>
            </div>""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════
    # TAB 2 — LIVE CAMERA
    # ═══════════════════════════════════════════════════════════════════
    with tab_camera:
        st.markdown("### 📷 Live Camera — Capture & Detect")
        st.markdown(
            "Click **Take Photo** below to snap a frame from your webcam. "
            "The system will immediately analyse whether the person is wearing an ID card."
        )

        # camera_input → returns an image file-like object or None
        camera_image = st.camera_input(
            label="Point your camera at a person and click **Take photo**",
            label_visibility="collapsed",
        )

        if camera_image is not None:
            # Decode the captured JPEG bytes
            file_bytes = np.asarray(bytearray(camera_image.read()), dtype=np.uint8)
            img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if img_bgr is None:
                st.error("Failed to decode camera frame.")
            else:
                col_left, col_right = st.columns(2, gap="medium")

                with col_left:
                    st.markdown("**Captured Frame**")
                    st.image(
                        cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                        use_container_width=True,
                        caption=f"Resolution: {img_bgr.shape[1]}×{img_bgr.shape[0]} px"
                    )

                with col_right:
                    st.markdown("**Detection Result**")
                    with st.spinner("Analysing frame…"):
                        t0 = time.perf_counter()
                        annotated_bgr, stats = run_detection(
                            img_bgr, person_model, card_model,
                            person_conf, card_conf, blur_thresh, min_rel_h
                        )
                        elapsed = time.perf_counter() - t0

                    show_result_image(annotated_bgr, f"Processed in {elapsed:.2f}s")

                st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

                # ── Big verdict banner ───────────────────────────────────────
                dc = stats["detected_count"]
                nc = stats["no_card_count"]
                tp = stats["total_people"]

                if tp == 0:
                    verdict_html = """
                    <div style="background:#f1f5f9;border-radius:14px;padding:1.5rem 2rem;text-align:center;">
                        <p style="font-size:2rem;margin:0;">🤷</p>
                        <h3 style="margin:0.4rem 0 0;">No Person Detected</h3>
                        <p style="color:#64748b;">Make sure a person is visible in the camera frame.</p>
                    </div>"""
                elif dc > 0 and nc == 0:
                    verdict_html = f"""
                    <div style="background:#dcfce7;border:2px solid #4ade80;border-radius:14px;
                                padding:1.5rem 2rem;text-align:center;">
                        <p style="font-size:2.5rem;margin:0;">✅</p>
                        <h3 style="margin:0.4rem 0 0;color:#166534;">ID Card Detected!</h3>
                        <p style="color:#166534;margin:0;">
                            {dc} out of {tp} person(s) {'is' if dc==1 else 'are'} wearing an ID card.
                        </p>
                    </div>"""
                elif dc == 0 and nc > 0:
                    verdict_html = f"""
                    <div style="background:#fff7ed;border:2px solid #fb923c;border-radius:14px;
                                padding:1.5rem 2rem;text-align:center;">
                        <p style="font-size:2.5rem;margin:0;">❌</p>
                        <h3 style="margin:0.4rem 0 0;color:#9a3412;">No ID Card Detected</h3>
                        <p style="color:#9a3412;margin:0;">
                            None of the {nc} detected person(s) appear to be wearing an ID card.
                        </p>
                    </div>"""
                else:
                    verdict_html = f"""
                    <div style="background:#fefce8;border:2px solid #facc15;border-radius:14px;
                                padding:1.5rem 2rem;text-align:center;">
                        <p style="font-size:2.5rem;margin:0;">⚠️</p>
                        <h3 style="margin:0.4rem 0 0;color:#854d0e;">Mixed Results</h3>
                        <p style="color:#854d0e;margin:0;">
                            {dc} wearing ID · {nc} without ID · {stats['uncertain_count']} uncertain.
                        </p>
                    </div>"""

                st.markdown(verdict_html, unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                show_stats(stats)
        else:
            st.markdown("""
            <div style="border:2px dashed #cbd5e1;border-radius:14px;
                        padding:2.5rem;text-align:center;background:#f8fafc;margin-top:1rem;">
                <p style="font-size:3rem;margin:0;">📷</p>
                <p style="color:#64748b;font-size:1.05rem;margin:0.5rem 0 0;">
                    The live camera panel will appear above. <br>
                    Click <b>Take photo</b> to capture and analyse a frame.
                </p>
            </div>""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════
    # TAB 3 — BENCHMARK TESTS
    # ═══════════════════════════════════════════════════════════════════
    with tab_benchmark:
        st.markdown("### 📊 Benchmark Test Suite")
        st.markdown(
            "Run the built-in test images to verify the pipeline is working "
            "correctly across a variety of real-world scenarios."
        )

        SAMPLE_CASES = [
            ("Single Person — Wearing ID",          "sample_media/vyshu.jpg",             "DETECTED"),
            ("Two People — Mixed (One Worn, One No)","sample_media/both.jpg",             "1 DETECTED, 1 NO_CARD"),
            ("Pink Dress — No ID (Embroidery Test)", "sample_media/pink_dress.jpg",       "NO_CARD"),
            ("Office Scene — Wearing ID",            "sample_media/test_wearing_card.jpg", "DETECTED"),
            ("Office Scene — No ID",                 "sample_media/test_no_card.jpg",      "NO_CARD"),
        ]

        if st.button("🚀 Run All Benchmark Tests", type="primary", use_container_width=True):
            found = [(t, p, e) for t, p, e in SAMPLE_CASES if Path(p).exists()]
            missing = [t for t, p, e in SAMPLE_CASES if not Path(p).exists()]

            if missing:
                st.warning(f"⚠️  Some sample images not found: {', '.join(missing)}")

            if not found:
                st.error("No sample images found. Please add images to `sample_media/`.")
            else:
                cols = st.columns(min(len(found), 3), gap="small")
                for i, (title, fpath, expected) in enumerate(found):
                    col = cols[i % len(cols)]
                    with col:
                        with st.container(border=True):
                            st.markdown(f"**{title}**")
                            frame = cv2.imread(fpath)
                            ann, s = run_detection(
                                frame, person_model, card_model,
                                person_conf, card_conf, blur_thresh, min_rel_h
                            )
                            st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                                     use_container_width=True)
                            st.caption(f"Expected: `{expected}`")
                            dc = s["detected_count"]
                            nc = s["no_card_count"]
                            uc = s["uncertain_count"]
                            if dc > 0 and nc == 0:
                                st.success(f"✅ Wearing: {dc} | No Card: {nc}")
                            elif nc > 0 and dc == 0:
                                st.warning(f"❌ No Card: {nc} | Wearing: {dc}")
                            else:
                                st.info(f"Wearing: {dc} | No Card: {nc} | Uncertain: {uc}")

        else:
            st.info("Click the button above to run all benchmark tests.")

        st.markdown("---")
        st.markdown("#### 🖼️ Quick Single-Image Test")
        sel_map = {t: p for t, p, _ in SAMPLE_CASES if Path(p).exists()}
        if sel_map:
            choice = st.selectbox("Choose a sample image:", list(sel_map.keys()))
            path   = sel_map[choice]
            frame  = cv2.imread(path)
            col_a, col_b = st.columns(2)
            with col_a:
                st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                         caption="Input", use_container_width=True)
            with col_b:
                ann, s = run_detection(
                    frame, person_model, card_model,
                    person_conf, card_conf, blur_thresh, min_rel_h
                )
                st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB),
                         caption="Detected", use_container_width=True)
            show_stats(s)
        else:
            st.warning("No sample images found in `sample_media/`. Add some images to use this feature.")

    # ═══════════════════════════════════════════════════════════════════
    # TAB 4 — ABOUT / ARCHITECTURE
    # ═══════════════════════════════════════════════════════════════════
    with tab_about:
        st.markdown("### 📖 System Architecture & How It Works")

        st.markdown("""
        #### 🔬 Four-Stage Detection Pipeline

        | Stage | Module | Description |
        |-------|--------|-------------|
        | **1** | Person Detector | Pretrained YOLOv11n on COCO detects all humans in the scene |
        | **2** | Blur & Distance Filter | Laplacian variance + frame-coverage ratio flags far/blurry subjects |
        | **3** | ID Card Detector | Fine-tuned YOLO (`best.pt`) detects ID badges & lanyards |
        | **4** | Geometric Association | Verifies card is within the wearer's upper-body bounds |

        #### 🎯 Decision Logic

        For each detected person the engine checks whether any detected card's centre
        falls inside the **upper 98 %** of the person's bounding box
        (±10 % horizontal margin). The closest card within bounds is assigned.

        | Result | Condition |
        |--------|-----------|
        | ✅ **ID CARD DETECTED** | Card centre inside upper-body region |
        | ❌ **NO ID CARD** | No card in upper-body region |
        | ⚠️ **UNCERTAIN** | Person too small/blurry to assess reliably |

        #### 🛠️ Tech Stack
        - **Model**: Ultralytics YOLO (YOLOv11n backbone)
        - **Vision**: OpenCV 5
        - **UI**: Streamlit 1.66
        - **Inference**: PyTorch (CPU/GPU auto-detected)

        #### 📁 Dataset & Training
        The ID card model (`best.pt`) was trained on a custom dataset of
        badge / lanyard photographs in YOLO-format. To retrain:
        ```bash
        python train.py --epochs 60 --batch 8
        ```
        Weights are saved to `runs/detect/id_card_training/weights/best.pt`.
        """)

        st.markdown("---")
        st.markdown("#### 📦 Dataset Statistics")
        d1, d2, d3 = st.columns(3)
        for col, split in zip([d1, d2, d3], ["train", "valid", "test"]):
            imgs = list(Path(f"datasets/id_cards/{split}/images").glob("*")) \
                   if Path(f"datasets/id_cards/{split}/images").exists() else []
            lbls = list(Path(f"datasets/id_cards/{split}/labels").glob("*.txt")) \
                   if Path(f"datasets/id_cards/{split}/labels").exists() else []
            with col:
                st.metric(f"{split.capitalize()} Images", len(imgs))
                st.metric(f"{split.capitalize()} Labels", len(lbls))

        d_yaml = Path("data.yaml")
        if d_yaml.exists():
            st.markdown("#### data.yaml")
            st.code(d_yaml.read_text(encoding="utf-8"), language="yaml")


if __name__ == "__main__":
    main()
