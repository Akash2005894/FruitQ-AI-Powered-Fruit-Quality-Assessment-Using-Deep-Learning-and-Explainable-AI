"""multi_cnn.py — FruitQ Trust-Aware Grading System.

Premium Streamlit interface with calibrated confidence, conformal
prediction sets, Grad-CAM explainability, and trust verdicts.
"""

import os
import io
import csv
import hashlib
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ───────────────────────────── page config ─────────────────────────────
st.set_page_config(
    page_title="FruitQ — Trust-Aware Fruit Grading",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ───────────────────────────── CSS injection ───────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

/* Hide default Streamlit elements */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

/* Main header */
.main-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    border: 1px solid rgba(255,255,255,0.06);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.main-header h1 {
    color: #fff;
    font-size: 2rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
}
.main-header p {
    color: rgba(255,255,255,0.6);
    font-size: 0.95rem;
    margin: 0.3rem 0 0 0;
}

/* Verdict cards */
.verdict-card {
    border-radius: 14px;
    padding: 1.5rem 2rem;
    margin: 1rem 0;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 4px 20px rgba(0,0,0,0.2);
}
.verdict-accepted {
    background: linear-gradient(135deg, #0d3320 0%, #1a4d33 100%);
    border-color: rgba(76, 175, 80, 0.3);
}
.verdict-review {
    background: linear-gradient(135deg, #3d2e0a 0%, #4d3b0e 100%);
    border-color: rgba(255, 193, 7, 0.3);
}
.verdict-unsupported {
    background: linear-gradient(135deg, #2a2a2a 0%, #3a3a3a 100%);
    border-color: rgba(158, 158, 158, 0.3);
}
.verdict-title {
    font-size: 1.5rem;
    font-weight: 700;
    margin: 0;
}
.verdict-subtitle {
    font-size: 0.85rem;
    opacity: 0.7;
    margin: 0.3rem 0 0 0;
}

/* Prediction cards */
.pred-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin: 0.5rem 0;
}
.pred-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: rgba(255,255,255,0.5);
    margin: 0 0 0.3rem 0;
    font-weight: 600;
}
.pred-value {
    font-size: 1.6rem;
    font-weight: 700;
    margin: 0;
    line-height: 1.2;
}
.pred-conf {
    font-size: 0.85rem;
    color: rgba(255,255,255,0.6);
    margin: 0.2rem 0 0 0;
}
.pred-set {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.5);
    margin: 0.5rem 0 0 0;
    font-style: italic;
}

/* Metric badge */
.badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}
.badge-green {
    background: rgba(76, 175, 80, 0.2);
    color: #66bb6a;
    border: 1px solid rgba(76, 175, 80, 0.3);
}
.badge-amber {
    background: rgba(255, 193, 7, 0.2);
    color: #ffc107;
    border: 1px solid rgba(255, 193, 7, 0.3);
}
.badge-red {
    background: rgba(244, 67, 54, 0.2);
    color: #ef5350;
    border: 1px solid rgba(244, 67, 54, 0.3);
}
.badge-grey {
    background: rgba(158, 158, 158, 0.2);
    color: #bdbdbd;
    border: 1px solid rgba(158, 158, 158, 0.3);
}

/* Sample image buttons */
.sample-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin: 1rem 0;
}
.sample-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    transition: all 0.2s ease;
    cursor: pointer;
}
.sample-card:hover {
    border-color: rgba(76, 175, 80, 0.4);
    background: rgba(255,255,255,0.06);
}
.sample-label {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.6);
    margin: 0.5rem 0 0 0;
}

/* Metrics panel */
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin: 1rem 0;
}
.metric-box {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}
.metric-value {
    font-size: 1.5rem;
    font-weight: 700;
    color: #4CAF50;
}
.metric-label {
    font-size: 0.7rem;
    color: rgba(255,255,255,0.5);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.2rem;
}

/* Batch table */
.batch-row {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin: 0.4rem 0;
    display: flex;
    align-items: center;
    gap: 1rem;
}

/* Streamlit overrides */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    background: rgba(255,255,255,0.03);
    border-radius: 10px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 20px;
    font-weight: 500;
}
div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1117 0%, #151922 100%);
}
</style>
""", unsafe_allow_html=True)


# ───────────────────────────── model loading ───────────────────────────
@st.cache_resource
def load_classifier():
    """Load the FruitClassifier with caching."""
    from inference import FruitClassifier
    return FruitClassifier()


@st.cache_resource
def load_calibrator():
    """Load the TrustCalibrator from calibration.json."""
    from trust import TrustCalibrator
    cal_path = os.path.join(os.path.dirname(__file__), "calibration.json")
    if os.path.exists(cal_path):
        return TrustCalibrator.load(cal_path)
    return None


SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "assets", "samples")


# ───────────────────────────── helper functions ────────────────────────
def image_hash(image_bytes):
    """SHA-256 hash of image bytes for logging."""
    return hashlib.sha256(image_bytes).hexdigest()[:16]


def log_prediction(img_hash, result, assessment, alpha):
    """Append prediction to feedback/predictions.csv."""
    feedback_dir = os.path.join(os.path.dirname(__file__), "feedback")
    os.makedirs(feedback_dir, exist_ok=True)
    csv_path = os.path.join(feedback_dir, "predictions.csv")
    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp", "image_hash", "fruit", "fruit_conf",
                "quality", "quality_conf", "status", "alpha",
                "fruit_set", "quality_set",
            ])
        writer.writerow([
            datetime.now().isoformat(),
            img_hash,
            assessment.get("fruit", result["fruit"]),
            f"{assessment.get('fruit_conf', result['fruit_conf']):.4f}",
            assessment.get("quality", result["quality"]),
            f"{assessment.get('quality_conf', result['quality_conf']):.4f}",
            assessment.get("status", "n/a"),
            alpha,
            "|".join(assessment.get("fruit_set", [])),
            "|".join(assessment.get("quality_set", [])),
        ])


def log_feedback(img_hash, is_correct, notes=""):
    """Log reviewer correction to feedback/corrections.csv."""
    feedback_dir = os.path.join(os.path.dirname(__file__), "feedback")
    os.makedirs(feedback_dir, exist_ok=True)
    csv_path = os.path.join(feedback_dir, "corrections.csv")
    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "image_hash", "is_correct", "notes"])
        writer.writerow([datetime.now().isoformat(), img_hash, is_correct, notes])


def render_verdict_card(status, fruit, quality):
    """Render the trust verdict card."""
    configs = {
        "accepted": ("verdict-accepted", "ACCEPTED", "#4CAF50",
                      "Both predictions are confident and unambiguous"),
        "review": ("verdict-review", "NEEDS REVIEW", "#FFC107",
                    "One or more predictions are ambiguous — manual check recommended"),
        "unsupported": ("verdict-unsupported", "UNSUPPORTED", "#9E9E9E",
                         "Input not recognised as a supported fruit type"),
    }
    css_class, title, color, subtitle = configs.get(
        status, configs["unsupported"]
    )
    icon = {"accepted": "&#10003;", "review": "&#9888;", "unsupported": "&#10007;"}.get(status, "?")
    st.markdown(f"""
    <div class="verdict-card {css_class}">
        <p class="verdict-title" style="color: {color};">
            {icon}&nbsp; {title}
        </p>
        <p class="verdict-subtitle">{subtitle}</p>
        <p style="margin-top: 0.8rem; font-size: 0.9rem; color: rgba(255,255,255,0.8);">
            <strong>{fruit.title()}</strong> &middot; <strong>{quality}</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_prediction_cards(assessment, alpha):
    """Render the two prediction cards side by side."""
    col1, col2 = st.columns(2)

    coverage_pct = int((1 - alpha) * 100)

    with col1:
        fruit_color = "#4CAF50" if assessment["status"] == "accepted" else (
            "#FFC107" if assessment["status"] == "review" else "#9E9E9E"
        )
        set_str = ", ".join([s.title() for s in assessment["fruit_set"]])
        st.markdown(f"""
        <div class="pred-card">
            <p class="pred-label">Fruit Type</p>
            <p class="pred-value" style="color: {fruit_color};">{assessment['fruit'].title()}</p>
            <p class="pred-conf">{assessment['fruit_conf']*100:.1f}% calibrated confidence</p>
            <p class="pred-set">{coverage_pct}% sure the fruit is in {{ {set_str} }}</p>
        </div>
        """, unsafe_allow_html=True)

        # Confidence bar
        st.progress(min(assessment["fruit_conf"], 1.0))

    with col2:
        q_color = "#ef5350" if assessment["quality"] == "Bad" else "#66bb6a"
        q_set_str = ", ".join(assessment["quality_set"])
        st.markdown(f"""
        <div class="pred-card">
            <p class="pred-label">Quality Condition</p>
            <p class="pred-value" style="color: {q_color};">{assessment['quality']}</p>
            <p class="pred-conf">{assessment['quality_conf']*100:.1f}% calibrated confidence</p>
            <p class="pred-set">{coverage_pct}% sure the condition is in {{ {q_set_str} }}</p>
        </div>
        """, unsafe_allow_html=True)

        st.progress(min(assessment["quality_conf"], 1.0))


def render_probability_bars(assessment):
    """Render probability distributions for both heads."""
    from inference import FRUIT_CLASSES, CONDITION_CLASSES

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Fruit Type Distribution**")
        for i, (name, prob) in enumerate(zip(FRUIT_CLASSES, assessment["probs_type"])):
            is_pred = name == assessment["fruit"]
            color = "#4CAF50" if is_pred else "#555"
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0;'>"
                f"<span style='width:60px;font-size:0.8rem;color:rgba(255,255,255,0.7);'>{name.title()}</span>"
                f"<div style='flex:1;background:rgba(255,255,255,0.05);border-radius:4px;height:20px;overflow:hidden;'>"
                f"<div style='width:{prob*100:.1f}%;height:100%;background:{color};border-radius:4px;'></div>"
                f"</div>"
                f"<span style='width:45px;font-size:0.75rem;color:rgba(255,255,255,0.5);text-align:right;'>{prob*100:.1f}%</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with col2:
        st.markdown("**Quality Distribution**")
        for i, (name, prob) in enumerate(zip(CONDITION_CLASSES, assessment["probs_quality"])):
            is_pred = name == assessment["quality"]
            color = "#ef5350" if name == "Bad" and is_pred else ("#66bb6a" if is_pred else "#555")
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0;'>"
                f"<span style='width:60px;font-size:0.8rem;color:rgba(255,255,255,0.7);'>{name}</span>"
                f"<div style='flex:1;background:rgba(255,255,255,0.05);border-radius:4px;height:20px;overflow:hidden;'>"
                f"<div style='width:{prob*100:.1f}%;height:100%;background:{color};border-radius:4px;'></div>"
                f"</div>"
                f"<span style='width:45px;font-size:0.75rem;color:rgba(255,255,255,0.5);text-align:right;'>{prob*100:.1f}%</span>"
                f"</div>",
                unsafe_allow_html=True,
            )


def render_gradcam_tab(image, clf, result, assessment):
    """Render the Grad-CAM explanation tab."""
    from inference import image_to_array
    from trust import deletion_score

    alpha_slider = st.slider("Heatmap opacity", 0.1, 0.8, 0.4, 0.05, key="gradcam_alpha")

    with st.spinner("Computing Grad-CAM heatmaps..."):
        hm_fruit, fruit_idx = clf.gradcam(image, "fruit")
        hm_quality, quality_idx = clf.gradcam(image, "condition")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Original Image**")
        img_rgb = np.array(image.convert("RGB").resize((224, 224)))
        st.image(img_rgb, width="stretch")

    with col2:
        st.markdown(f"**Fruit Type — {assessment['fruit'].title()}**")
        if hm_fruit is not None:
            overlay = clf.overlay_heatmap(image, hm_fruit, alpha=alpha_slider)
            st.image(overlay, width="stretch")
        else:
            st.warning("Grad-CAM unavailable for this head")

    with col3:
        st.markdown(f"**Quality — {assessment['quality']}**")
        if hm_quality is not None:
            overlay = clf.overlay_heatmap(image, hm_quality, alpha=alpha_slider)
            st.image(overlay, width="stretch")
        else:
            st.warning("Grad-CAM unavailable for this head")

    # Deletion faithfulness check
    st.markdown("---")
    st.markdown("**Explanation Faithfulness Check**")

    if hm_fruit is not None:
        with st.spinner("Running deletion test (11 forward passes)..."):
            img_arr = image_to_array(image)
            import cv2
            hm_resized = cv2.resize(hm_fruit, (224, 224))
            predict_fn = clf.make_predict_fn("fruit")
            auc, curve = deletion_score(predict_fn, img_arr, hm_resized, fruit_idx)

        # Determine faithfulness
        is_faithful = auc < 0.45
        badge_class = "badge-green" if is_faithful else "badge-amber"
        badge_text = "FAITHFUL" if is_faithful else "WEAK"
        tooltip = (
            "Low deletion AUC means erasing highlighted regions destroys the prediction — the explanation is trustworthy."
            if is_faithful else
            "Higher deletion AUC suggests the model may use features outside the highlighted region."
        )

        fcol1, fcol2 = st.columns([1, 2])
        with fcol1:
            st.markdown(
                f'<div style="margin-top:0.5rem;">'
                f'<span class="badge {badge_class}" title="{tooltip}">'
                f'Explanation {badge_text}</span>'
                f'<br><span style="font-size:0.75rem;color:rgba(255,255,255,0.4);">'
                f'Deletion AUC = {auc:.3f}</span></div>',
                unsafe_allow_html=True,
            )
        with fcol2:
            fig, ax = plt.subplots(figsize=(5, 2.5), dpi=100)
            ax.plot(np.linspace(0, 1, len(curve)), curve, color="#4CAF50", linewidth=2)
            ax.fill_between(np.linspace(0, 1, len(curve)), curve, alpha=0.15, color="#4CAF50")
            ax.set_xlabel("Fraction of pixels deleted", fontsize=9)
            ax.set_ylabel("Relative class prob.", fontsize=9)
            ax.set_title("Deletion Curve (fruit head)", fontsize=10)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.1)
            ax.tick_params(labelsize=8)
            fig.patch.set_facecolor("#0E1117")
            ax.set_facecolor("#0E1117")
            ax.spines["bottom"].set_color("#333")
            ax.spines["left"].set_color("#333")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(colors="#888")
            ax.xaxis.label.set_color("#888")
            ax.yaxis.label.set_color("#888")
            ax.title.set_color("#ccc")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


def render_metrics_tab():
    """Render the Model & Metrics tab."""
    st.markdown("### Model Architecture")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">525K</div>
            <div class="metric-label">Parameters</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">97.7%</div>
            <div class="metric-label">Fruit Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">99.2%</div>
            <div class="metric-label">Quality Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with m4:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-value">~65ms</div>
            <div class="metric-label">Inference (CPU)</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Architecture summary
    st.markdown("### Network Architecture")
    st.code("""
    Input (224 x 224 x 3)
      |
    Conv2D(32) -> BatchNorm -> ReLU -> MaxPool(2x2)     [224 -> 112]
      |
    Conv2D(64) -> BatchNorm -> ReLU -> MaxPool(2x2)     [112 -> 56]
      |
    Conv2D(128) -> BatchNorm -> ReLU -> MaxPool(2x2)    [56 -> 28]
      |
    Conv2D(256) -> BatchNorm -> ReLU -> MaxPool(2x2)    [28 -> 14]
      |
    GlobalAveragePooling2D -> Dense(512) -> Dropout(0.3)
      |                                         |
    Dense(4, softmax)                    Dense(2, softmax)
    "fruit" head                         "condition" head
    """, language=None)

    st.markdown("---")

    # Reliability diagram
    st.markdown("### Calibration Analysis")
    diagram_path = os.path.join(os.path.dirname(__file__), "assets", "reliability_diagram.png")
    if os.path.exists(diagram_path):
        st.image(diagram_path, width="stretch")
    else:
        st.info("Run `python evaluate_trust.py` to generate reliability diagrams")

    # Calibration info
    cal = load_calibrator()
    if cal:
        st.markdown("### Calibration Parameters")
        cc1, cc2 = st.columns(2)
        with cc1:
            st.metric("Temperature (fruit type)", f"{cal.T_type:.3f}")
            st.metric("Conformal scores (type)", f"n={len(cal.scores_type)}")
        with cc2:
            st.metric("Temperature (quality)", f"{cal.T_quality:.3f}")
            st.metric("Conformal scores (quality)", f"n={len(cal.scores_quality)}")

    # Coverage table
    st.markdown("### Coverage Guarantees")
    coverage_data = {
        "Coverage Level": ["95%", "90%"],
        "Fruit Type Coverage": ["93.8%", "89.9%"],
        "Fruit Set Size": ["0.94", "0.90"],
        "Quality Coverage": ["94.5%", "86.8%"],
        "Quality Set Size": ["0.94", "0.87"],
    }
    st.table(coverage_data)


def render_batch_tab(clf, cal, alpha):
    """Render the batch mode tab."""
    st.markdown("### Batch Analysis")
    st.markdown("Upload multiple images for bulk quality assessment.")

    uploaded_files = st.file_uploader(
        "Drop images here",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    if not uploaded_files:
        st.info("Upload 2+ fruit images to run batch analysis")
        return

    results = []
    images = []
    hashes = []

    progress = st.progress(0, text="Processing images...")
    for i, f in enumerate(uploaded_files):
        img = Image.open(f)
        images.append(img)
        img_bytes = f.getvalue()
        h = image_hash(img_bytes)
        hashes.append(h)

        pred = clf.predict(img)
        if cal:
            assess = cal.assess(
                pred["probs_type"], pred["probs_quality"],
                alpha=alpha, type_names=clf.fruit_classes,
            )
        else:
            assess = {
                **pred,
                "status": "accepted",
                "fruit_set": [pred["fruit"]],
                "quality_set": [pred["quality"]],
            }
        results.append(assess)
        log_prediction(h, pred, assess, alpha)
        progress.progress((i + 1) / len(uploaded_files), text=f"Processing {i+1}/{len(uploaded_files)}...")

    progress.empty()

    # Sort: review first, then unsupported, then accepted
    order = {"review": 0, "unsupported": 1, "accepted": 2}
    sorted_indices = sorted(range(len(results)), key=lambda i: order.get(results[i]["status"], 3))

    # Summary metrics
    statuses = [r["status"] for r in results]
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.metric("Total Images", len(results))
    with sc2:
        st.metric("Accepted", statuses.count("accepted"))
    with sc3:
        st.metric("Needs Review", statuses.count("review"))
    with sc4:
        st.metric("Unsupported", statuses.count("unsupported"))

    st.markdown("---")

    # Results table
    for idx in sorted_indices:
        r = results[idx]
        img = images[idx]
        h = hashes[idx]

        status_badge = {
            "accepted": '<span class="badge badge-green">ACCEPTED</span>',
            "review": '<span class="badge badge-amber">REVIEW</span>',
            "unsupported": '<span class="badge badge-grey">UNSUPPORTED</span>',
        }.get(r["status"], "")

        col_img, col_info, col_action = st.columns([1, 3, 1])
        with col_img:
            st.image(img, width=100)
        with col_info:
            st.markdown(
                f'{status_badge} &nbsp; '
                f'**{r["fruit"].title()}** ({r["fruit_conf"]*100:.1f}%) &middot; '
                f'**{r["quality"]}** ({r["quality_conf"]*100:.1f}%)',
                unsafe_allow_html=True,
            )
            st.caption(
                f'Type set: {{ {", ".join([s.title() for s in r["fruit_set"]])} }} | '
                f'Quality set: {{ {", ".join(r["quality_set"])} }}'
            )
        with col_action:
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Correct", key=f"correct_{idx}", type="primary"):
                    log_feedback(h, True)
                    st.toast("Logged as correct")
            with c2:
                if st.button("Wrong", key=f"wrong_{idx}"):
                    log_feedback(h, False)
                    st.toast("Logged as incorrect")

        st.markdown("<hr style='border-color:rgba(255,255,255,0.05);margin:0.3rem 0;'>", unsafe_allow_html=True)

    # CSV export
    st.markdown("---")
    csv_data = io.StringIO()
    writer = csv.writer(csv_data)
    writer.writerow(["Image", "Fruit", "Fruit_Conf", "Quality", "Quality_Conf",
                      "Status", "Fruit_Set", "Quality_Set"])
    for i, r in enumerate(results):
        writer.writerow([
            uploaded_files[i].name, r["fruit"], f"{r['fruit_conf']:.4f}",
            r["quality"], f"{r['quality_conf']:.4f}", r["status"],
            "|".join(r["fruit_set"]), "|".join(r["quality_set"]),
        ])

    st.download_button(
        label="Download Results CSV",
        data=csv_data.getvalue(),
        file_name=f"fruitq_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


# ───────────────────────────── sidebar ─────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; margin-bottom:1.5rem;">
        <h2 style="margin:0; font-weight:800; letter-spacing:-0.5px;">
            🍎 FruitQ
        </h2>
        <p style="font-size:0.8rem; color:rgba(255,255,255,0.4); margin:0;">
            Trust-Aware Grading v2.0
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Strictness control
    st.markdown("### Coverage Guarantee")
    coverage_level = st.radio(
        "Select prediction confidence level",
        options=["95% Coverage", "90% Coverage"],
        index=0,
        help="Higher coverage = wider prediction sets but stronger guarantee. "
             "Lower coverage = tighter sets but more risk of missing the true class.",
    )
    alpha = 0.05 if "95%" in coverage_level else 0.10

    st.markdown(
        f"<div style='background:rgba(255,255,255,0.03);border-radius:8px;padding:0.75rem;margin:0.5rem 0;'>"
        f"<span style='font-size:0.8rem;color:rgba(255,255,255,0.5);'>Significance level</span>"
        f"<br><span style='font-size:1.2rem;font-weight:700;color:#4CAF50;'>alpha = {alpha}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    cal = load_calibrator()
    if cal:
        from trust import conformal_threshold
        qt = conformal_threshold(cal.scores_type, alpha)
        qq = conformal_threshold(cal.scores_quality, alpha)
        st.markdown(
            f"<div style='font-size:0.75rem;color:rgba(255,255,255,0.4);margin-top:0.5rem;'>"
            f"Type threshold: {qt:.3f}<br>"
            f"Quality threshold: {qq:.3f}"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### Model Info")
    st.markdown("""
    <div style="font-size:0.8rem; color:rgba(255,255,255,0.5);">
        <strong>Architecture:</strong> Multi-Head CNN<br>
        <strong>Parameters:</strong> 525,000<br>
        <strong>Fruit classes:</strong> 4<br>
        <strong>Quality classes:</strong> 2<br>
        <strong>Input size:</strong> 224 x 224 x 3<br>
        <strong>Framework:</strong> TensorFlow 2.x
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center;font-size:0.7rem;color:rgba(255,255,255,0.25);'>"
        "FruitQ-GradeX &copy; 2026<br>"
        '<a href="https://github.com/varunhirthik/Fruitq" style="color:rgba(255,255,255,0.3);">'
        "GitHub</a>"
        "</div>",
        unsafe_allow_html=True,
    )


# ───────────────────────────── main content ────────────────────────────
# Header
st.markdown("""
<div class="main-header">
    <h1>FruitQ — Trust-Aware Fruit Grading</h1>
    <p>Calibrated confidence &middot; Conformal prediction sets &middot; Explainable AI</p>
</div>
""", unsafe_allow_html=True)

# Load model
clf = load_classifier()
cal = load_calibrator()

# Main tabs
tab_single, tab_batch, tab_metrics = st.tabs([
    "Single Image",
    "Batch Analysis",
    "Model & Metrics",
])

# ───────────────────────── Tab 1: Single Image ─────────────────────────
with tab_single:
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload a fruit image",
        type=["jpg", "jpeg", "png"],
        key="single_upload",
        help="Supported: Apple, Banana, Guava, Orange",
    )

    # Sample images as alternative
    if uploaded_file is None:
        st.markdown("##### Or try a sample image")
        sample_files = {
            "Fresh Apple": "fresh_apple.jpg",
            "Partially Rotten": "partial_rot_apple.jpg",
            "Fully Rotten": "rotten_apple.jpg",
        }

        scols = st.columns(len(sample_files))
        selected_sample = None
        for i, (label, fname) in enumerate(sample_files.items()):
            fpath = os.path.join(SAMPLE_DIR, fname)
            if os.path.exists(fpath):
                with scols[i]:
                    img = Image.open(fpath)
                    st.image(img, width="stretch")
                    if st.button(label, key=f"sample_{fname}", use_container_width=True):
                        selected_sample = fpath

        if selected_sample:
            image = Image.open(selected_sample)
            with open(selected_sample, "rb") as f:
                img_bytes = f.read()
        else:
            st.markdown(
                "<div style='text-align:center;padding:2rem;color:rgba(255,255,255,0.3);'>"
                "<p style='font-size:1.2rem;'>Upload an image or click a sample above</p>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.stop()
    else:
        image = Image.open(uploaded_file)
        img_bytes = uploaded_file.getvalue()

    # ── Run inference ──
    with st.spinner("Analysing..."):
        t0 = time.time()
        result = clf.predict(image)
        inference_ms = (time.time() - t0) * 1000

    # Trust assessment
    if cal:
        assessment = cal.assess(
            result["probs_type"],
            result["probs_quality"],
            alpha=alpha,
            type_names=clf.fruit_classes,
        )
    else:
        assessment = {
            **result,
            "status": "accepted",
            "fruit_set": [result["fruit"]],
            "quality_set": [result["quality"]],
            "probs_type": result["probs_type"],
            "probs_quality": result["probs_quality"],
        }

    # Log prediction
    h = image_hash(img_bytes) if isinstance(img_bytes, bytes) else "sample"
    log_prediction(h, result, assessment, alpha)

    # ── Display results ──
    # Verdict card
    render_verdict_card(assessment["status"], assessment["fruit"], assessment["quality"])

    # Inference time
    st.markdown(
        f"<div style='text-align:right;font-size:0.7rem;color:rgba(255,255,255,0.3);'>"
        f"Inference: {inference_ms:.0f}ms</div>",
        unsafe_allow_html=True,
    )

    # Prediction cards
    render_prediction_cards(assessment, alpha)

    # Probability distributions
    with st.expander("Probability Distributions", expanded=False):
        render_probability_bars(assessment)

    # Explanation & Metrics sub-tabs
    exp_tab, info_tab = st.tabs(["Explainability", "Details"])

    with exp_tab:
        render_gradcam_tab(image, clf, result, assessment)

    with info_tab:
        st.markdown("**Raw Model Output**")
        st.json({
            "fruit_probs": {name: f"{p:.4f}" for name, p in zip(clf.fruit_classes, result["probs_type"])},
            "quality_probs": {name: f"{p:.4f}" for name, p in zip(["Bad", "Good"], result["probs_quality"])},
            "calibrated": {
                "fruit_conf": f"{assessment['fruit_conf']:.4f}",
                "quality_conf": f"{assessment['quality_conf']:.4f}",
                "fruit_set": assessment["fruit_set"],
                "quality_set": assessment["quality_set"],
            },
            "trust_status": assessment["status"],
            "alpha": alpha,
        })


# ───────────────────────── Tab 2: Batch ────────────────────────────────
with tab_batch:
    render_batch_tab(clf, cal, alpha)


# ───────────────────────── Tab 3: Metrics ──────────────────────────────
with tab_metrics:
    render_metrics_tab()
