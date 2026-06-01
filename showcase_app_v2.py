from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image


ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
SHOWCASE_DIR = ROOT / "showcase_assets"

LABELS = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Random",
    "Scratch",
    "Near-full",
]

MODEL_META = {
    "hybrid": {"label": "HybridRandomForestOOF", "color": "#FF6B35"},
    "random_forest": {"label": "RandomForest", "color": "#0F8B8D"},
    "extra_trees": {"label": "ExtraTrees", "color": "#2563EB"},
    "small_cnn": {"label": "SmallCNN64OOF", "color": "#C026D3"},
}

MODEL_SHORT_LABELS = {
    "hybrid": "Hybrid",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "small_cnn": "Small CNN",
}

KEY_FEATURES = {
    "defect_ratio": "Defect coverage",
    "largest_component_anisotropy": "Line-like strength",
    "skeleton_fill_ratio": "Skeleton density",
    "radial_mean": "Center distance",
    "edge_distance_mean": "Edge distance",
}

PAGES = [
    "Overview",
    "Wafer Gallery",
    "Wafer Spotlight",
    "Lot Explorer",
    "Model Lab",
    "Pipeline Studio",
    "Presentation Mode",
]

FEATURE_IMPORTANCE_FILES = {
    "hybrid": "hybrid_random_forest_feature_importances.csv",
    "random_forest": "random_forest_feature_importances.csv",
    "extra_trees": "extra_trees_feature_importances.csv",
}

MODEL_STORIES = {
    "hybrid": "Combines handcrafted wafer geometry with CNN probability outputs for the strongest balanced benchmark.",
    "random_forest": "A strong classical baseline that reads handcrafted defect geometry and radial statistics.",
    "extra_trees": "A more randomized tree ensemble that can sharpen boundaries for edge-driven classes.",
    "small_cnn": "Reads the 4-channel wafer tensor directly and learns spatial defect patterns from the image-like map.",
}


st.set_page_config(
    page_title="Wafer Defect Explorer",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #102a43;
        --muted: #486581;
        --soft: #829ab1;
        --card: rgba(255, 255, 255, 0.86);
        --stroke: rgba(15, 23, 42, 0.08);
    }
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(37, 99, 235, 0.14), transparent 28%),
            radial-gradient(circle at top right, rgba(255, 107, 53, 0.10), transparent 24%),
            linear-gradient(180deg, #f6f8fb 0%, #edf2f7 100%);
        color: var(--ink);
        font-family: "Segoe UI", "Pretendard", "Malgun Gothic", sans-serif;
    }
    .block-container {
        max-width: 1360px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero-card, .metric-card {
        background: var(--card);
        border: 1px solid var(--stroke);
        border-radius: 22px;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.04);
        backdrop-filter: blur(10px);
    }
    .hero-card { padding: 1.35rem 1.45rem; }
    .metric-card { padding: 1rem 1.1rem; min-height: 138px; }
    .hero-kicker {
        color: #2563EB;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        font-size: 2.4rem;
        line-height: 1.08;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: var(--ink);
        margin-bottom: 0.45rem;
        overflow-wrap: anywhere;
    }
    .hero-subtitle {
        color: var(--muted);
        font-size: 1rem;
        line-height: 1.65;
        margin-bottom: 0;
        overflow-wrap: anywhere;
    }
    .hero-proof-list {
        margin: 0.95rem 0 0 0;
        padding-left: 1.15rem;
        color: var(--muted);
        line-height: 1.7;
    }
    .hero-proof-list li + li {
        margin-top: 0.25rem;
    }
    .section-title {
        font-size: 1.35rem;
        font-weight: 800;
        color: var(--ink);
        margin-top: 0.2rem;
        margin-bottom: 0.3rem;
    }
    .section-copy {
        color: var(--muted);
        margin-bottom: 0.95rem;
        line-height: 1.6;
        max-width: 70ch;
        overflow-wrap: anywhere;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-top: 0.9rem;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 999px;
        padding: 0.38rem 0.72rem;
        background: rgba(16, 42, 67, 0.08);
        color: var(--ink);
        font-size: 0.84rem;
        font-weight: 700;
        overflow-wrap: anywhere;
    }
    .accent-badge {
        background: rgba(255, 107, 53, 0.14);
        color: #9a3412;
    }
    .soft-badge {
        background: rgba(15, 139, 141, 0.14);
        color: #0f4c5c;
    }
    .metric-label {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #829ab1;
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.0;
        color: var(--ink);
        margin-top: 0.45rem;
    }
    .metric-note {
        margin-top: 0.35rem;
        color: var(--muted);
        font-size: 0.95rem;
        line-height: 1.55;
        overflow-wrap: anywhere;
    }
    .spotlight-tag {
        display: inline-block;
        font-size: 0.82rem;
        font-weight: 700;
        color: #9a3412;
        background: rgba(255, 107, 53, 0.14);
        padding: 0.32rem 0.62rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .story-box {
        padding: 1rem 1.05rem;
        border-radius: 20px;
        border: 1px solid rgba(255, 107, 53, 0.15);
        background: linear-gradient(135deg, rgba(255,107,53,0.10), rgba(37,99,235,0.05));
        color: var(--ink);
    }
    .story-box ul {
        margin: 0;
        padding-left: 1.15rem;
        color: var(--muted);
        line-height: 1.65;
    }
    .story-box li + li {
        margin-top: 0.3rem;
    }
    .summary-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.9rem;
    }
    .summary-chip {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 0.34rem 0.64rem;
        border-radius: 999px;
        background: rgba(16, 42, 67, 0.07);
        color: var(--ink);
        font-size: 0.8rem;
        font-weight: 700;
    }
    .overview-flow-strip {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.55rem;
        margin: 0.9rem 0 1.15rem 0;
        padding: 0.9rem 1rem;
        border-radius: 18px;
        background: rgba(255, 255, 255, 0.54);
        border: 1px solid rgba(15, 23, 42, 0.05);
    }
    .overview-flow-label {
        color: var(--soft);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-right: 0.15rem;
    }
    .overview-flow-step {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-height: 2rem;
        padding: 0.4rem 0.78rem;
        border-radius: 999px;
        background: rgba(16, 42, 67, 0.07);
        color: var(--ink);
        font-size: 0.83rem;
        font-weight: 700;
        overflow-wrap: anywhere;
    }
    .overview-flow-step.active {
        background: rgba(37, 99, 235, 0.14);
        color: #1849a9;
    }
    .overview-flow-arrow {
        color: var(--soft);
        font-size: 0.9rem;
        font-weight: 800;
    }
    .sample-card-title {
        color: var(--ink);
        font-size: 1.08rem;
        font-weight: 800;
        margin: 0.85rem 0 0.65rem 0;
        overflow-wrap: anywhere;
    }
    .sample-card-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.65rem 0.85rem;
        margin-bottom: 0.7rem;
    }
    .sample-card-item {
        min-width: 0;
    }
    .sample-card-label {
        display: block;
        font-size: 0.72rem;
        line-height: 1.2;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--soft);
        margin-bottom: 0.16rem;
    }
    .sample-card-value {
        display: block;
        color: var(--ink);
        font-size: 0.96rem;
        font-weight: 700;
        line-height: 1.45;
        overflow-wrap: anywhere;
    }
    .sample-card-status {
        color: var(--muted);
        font-size: 0.9rem;
        line-height: 1.55;
        margin-bottom: 0.85rem;
        overflow-wrap: anywhere;
    }
    .mini-model-kicker {
        color: var(--soft);
        font-size: 0.72rem;
        font-weight: 800;
        line-height: 1.3;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.38rem;
        overflow-wrap: anywhere;
    }
    .mini-model-value {
        font-size: 1.7rem;
        line-height: 1.02;
        font-weight: 800;
        margin-bottom: 0.45rem;
        overflow-wrap: anywhere;
    }
    .mini-model-note {
        color: var(--muted);
        font-size: 0.9rem;
        line-height: 1.55;
        overflow-wrap: anywhere;
    }
    .stButton > button {
        border-radius: 14px;
        border: 1px solid rgba(15, 23, 42, 0.08);
        background: rgba(255, 255, 255, 0.92);
        color: var(--ink);
        font-weight: 700;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.03);
        width: 100%;
        min-height: 2.8rem;
    }
    .stButton > button p,
    .stButton > button span,
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li,
    div[data-testid="stMarkdownContainer"] div,
    div[data-testid="stMarkdownContainer"] span {
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .stButton > button:hover {
        border-color: rgba(37, 99, 235, 0.24);
        color: #2563EB;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255,255,255,0.95), rgba(247,250,252,0.96));
        border-right: 1px solid rgba(15, 23, 42, 0.08);
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.32);
        border: 1px solid rgba(15, 23, 42, 0.03);
        border-radius: 20px;
        box-shadow: none;
        padding: 0.45rem 0.5rem;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 18px;
        overflow: hidden;
    }
    div[data-testid="stImage"] img {
        border-radius: 18px;
        background: transparent;
    }
    .present-progress-shell {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.7rem;
        margin: 0.85rem 0 1.2rem 0;
    }
    .present-step-card {
        padding: 0.85rem 0.92rem;
        border-radius: 18px;
        border: 1px solid rgba(15, 23, 42, 0.06);
        background: rgba(255, 255, 255, 0.56);
        min-height: 82px;
        transition: transform 180ms ease, box-shadow 180ms ease, background 180ms ease;
    }
    .present-step-card.active {
        background: linear-gradient(135deg, rgba(255,255,255,0.92), rgba(232,244,255,0.9));
        border-color: rgba(37, 99, 235, 0.14);
        box-shadow: 0 16px 32px rgba(37, 99, 235, 0.08);
        transform: translateY(-2px);
    }
    .present-step-index {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px;
        height: 28px;
        border-radius: 999px;
        margin-bottom: 0.55rem;
        font-size: 0.8rem;
        font-weight: 800;
        color: var(--muted);
        background: rgba(16, 42, 67, 0.08);
    }
    .present-step-card.active .present-step-index {
        color: white;
        background: linear-gradient(135deg, #2563EB, #0F8B8D);
    }
    .present-step-title {
        font-size: 0.92rem;
        font-weight: 800;
        color: var(--ink);
        line-height: 1.35;
        overflow-wrap: anywhere;
    }
    .present-step-note {
        margin-top: 0.28rem;
        font-size: 0.78rem;
        line-height: 1.45;
        color: var(--muted);
        overflow-wrap: anywhere;
    }
    .present-stage-shell {
        position: relative;
        min-height: 690px;
        padding: 1.2rem;
        border-radius: 30px;
        overflow: hidden;
        background:
            radial-gradient(circle at top, rgba(96, 165, 250, 0.34), transparent 34%),
            radial-gradient(circle at bottom right, rgba(255, 107, 53, 0.14), transparent 26%),
            linear-gradient(180deg, #0f1f34 0%, #182b47 100%);
        box-shadow: 0 28px 60px rgba(15, 23, 42, 0.14);
        animation: riseIn 360ms ease;
    }
    .present-stage-shell::before {
        content: "";
        position: absolute;
        inset: 18px;
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        pointer-events: none;
    }
    .present-stage-topline {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.8rem;
        margin-bottom: 0.85rem;
    }
    .present-stage-kicker {
        color: rgba(226, 236, 247, 0.82);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.09em;
        text-transform: uppercase;
    }
    .present-stage-id {
        color: white;
        font-size: 1.25rem;
        font-weight: 800;
        line-height: 1.2;
        overflow-wrap: anywhere;
    }
    .present-stage-caption {
        color: rgba(226, 236, 247, 0.88);
        font-size: 0.96rem;
        line-height: 1.6;
        margin-bottom: 0.95rem;
        max-width: 46ch;
    }
    .present-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 1.05rem;
    }
    .present-meta-pill {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 999px;
        padding: 0.38rem 0.74rem;
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(255, 255, 255, 0.09);
        color: rgba(244, 248, 252, 0.95);
        font-size: 0.82rem;
        font-weight: 700;
        backdrop-filter: blur(8px);
    }
    .present-image-wrap {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: center;
        min-height: 470px;
        border-radius: 24px;
        padding: 1.3rem;
        background:
            radial-gradient(circle at center, rgba(125, 211, 252, 0.18), transparent 34%),
            linear-gradient(180deg, rgba(255,255,255,0.05), rgba(255,255,255,0.03));
    }
    .present-image-wrap::after {
        content: "";
        position: absolute;
        inset: 8%;
        border-radius: 999px;
        background: radial-gradient(circle, rgba(125, 211, 252, 0.18), transparent 66%);
        filter: blur(18px);
        z-index: 0;
    }
    .present-image {
        position: relative;
        z-index: 1;
        display: block;
        width: min(100%, 420px);
        height: auto;
        image-rendering: pixelated;
        filter: drop-shadow(0 12px 26px rgba(15, 23, 42, 0.32));
    }
    .present-story-card {
        padding: 1.3rem 1.35rem;
        border-radius: 28px;
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(15, 23, 42, 0.06);
        box-shadow: 0 20px 42px rgba(15, 23, 42, 0.07);
        animation: riseIn 420ms ease;
    }
    .present-story-kicker {
        color: #829ab1;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }
    .present-story-title {
        font-size: 2.3rem;
        line-height: 1.05;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: var(--ink);
        margin-bottom: 0.55rem;
        overflow-wrap: anywhere;
    }
    .present-story-note {
        color: var(--muted);
        font-size: 1.02rem;
        line-height: 1.65;
        margin-bottom: 0.95rem;
        overflow-wrap: anywhere;
    }
    .present-confidence-bar {
        position: relative;
        height: 12px;
        border-radius: 999px;
        overflow: hidden;
        background: rgba(16, 42, 67, 0.07);
        margin-bottom: 0.95rem;
    }
    .present-confidence-fill {
        height: 100%;
        border-radius: inherit;
        background: linear-gradient(90deg, #2563EB, #0F8B8D, #FF6B35);
        box-shadow: 0 0 18px rgba(37, 99, 235, 0.15);
    }
    .present-callout-list {
        display: grid;
        gap: 0.65rem;
        margin: 0.9rem 0 1rem 0;
    }
    .present-callout {
        padding: 0.8rem 0.88rem;
        border-radius: 18px;
        background: rgba(248, 250, 252, 0.86);
        border: 1px solid rgba(15, 23, 42, 0.05);
        color: var(--muted);
        line-height: 1.58;
        font-size: 0.94rem;
    }
    .present-model-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
        margin-top: 1rem;
    }
    .present-model-card {
        padding: 0.95rem 1rem;
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(15, 23, 42, 0.05);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.84);
    }
    .present-model-card.active {
        background: linear-gradient(180deg, rgba(255,255,255,0.96), rgba(232,244,255,0.92));
        border-color: rgba(37, 99, 235, 0.16);
        box-shadow: 0 12px 24px rgba(37, 99, 235, 0.07);
    }
    .present-model-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 0.26rem 0.58rem;
        border-radius: 999px;
        background: rgba(37, 99, 235, 0.12);
        color: #1849a9;
        font-size: 0.72rem;
        font-weight: 800;
        margin-bottom: 0.52rem;
    }
    .present-model-name {
        color: #829ab1;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .present-model-pred {
        font-size: 1.5rem;
        line-height: 1.04;
        font-weight: 800;
        margin-bottom: 0.35rem;
        overflow-wrap: anywhere;
    }
    .present-model-meta {
        color: var(--muted);
        font-size: 0.9rem;
        line-height: 1.55;
        overflow-wrap: anywhere;
    }
    @keyframes riseIn {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    .pipeline-theater {
        background: rgba(255,255,255,0.86);
        border: 1px solid var(--stroke);
        border-radius: 28px;
        box-shadow: 0 18px 52px rgba(15, 23, 42, 0.08);
        padding: 1.15rem 1.15rem 1rem 1.15rem;
        overflow: hidden;
    }
    .pipeline-topline {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        align-items: baseline;
        margin-bottom: 0.95rem;
    }
    .pipeline-topline strong {
        color: var(--ink);
        font-size: 1.06rem;
    }
    .pipeline-topline span {
        color: var(--muted);
        font-size: 0.92rem;
    }
    .motion-grid {
        display: grid;
        grid-template-columns: minmax(124px, 1.08fr) 0.6fr minmax(134px, 1.15fr) 0.58fr minmax(118px, 1fr) 0.58fr minmax(118px, 1fr) 0.58fr minmax(118px, 1fr) 0.58fr minmax(118px, 1fr) 0.58fr minmax(126px, 1.05fr);
        gap: 0.65rem;
        align-items: center;
    }
    .motion-stage {
        min-height: 112px;
        border-radius: 22px;
        padding: 0.88rem 0.92rem;
        background: linear-gradient(180deg, rgba(255,255,255,0.95), rgba(241,245,249,0.96));
        border: 1px solid rgba(15, 23, 42, 0.08);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.82);
    }
    .motion-stage.raw { border-color: rgba(37, 99, 235, 0.18); }
    .motion-stage.tensor { border-color: rgba(15, 139, 141, 0.18); }
    .motion-stage.cnn { border-color: rgba(192, 38, 211, 0.16); }
    .motion-stage.output { border-color: rgba(255, 107, 53, 0.22); }
    .stage-kicker {
        display: inline-block;
        border-radius: 999px;
        padding: 0.22rem 0.5rem;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        background: rgba(16, 42, 67, 0.07);
        color: var(--muted);
        margin-bottom: 0.55rem;
    }
    .stage-title {
        color: var(--ink);
        font-size: 1rem;
        font-weight: 800;
        line-height: 1.08;
        margin-bottom: 0.42rem;
    }
    .stage-shape {
        font-family: Consolas, "SFMono-Regular", monospace;
        font-size: 0.84rem;
        color: #2563EB;
        margin-bottom: 0.46rem;
    }
    .stage-note {
        font-size: 0.82rem;
        line-height: 1.45;
        color: var(--muted);
    }
    .motion-link {
        position: relative;
        height: 10px;
        border-radius: 999px;
        background: linear-gradient(90deg, rgba(37,99,235,0.16), rgba(192,38,211,0.12), rgba(255,107,53,0.16));
        overflow: hidden;
    }
    .motion-link::before {
        content: "";
        position: absolute;
        top: -4px;
        left: -18%;
        width: 24%;
        height: 18px;
        border-radius: 999px;
        background: linear-gradient(90deg, #2563EB, #0F8B8D, #C026D3, #FF6B35);
        box-shadow: 0 0 20px rgba(37,99,235,0.22);
        animation: streamPulse 4.4s linear infinite;
    }
    .motion-link.delay-1::before { animation-delay: 0.6s; }
    .motion-link.delay-2::before { animation-delay: 1.2s; }
    .motion-link.delay-3::before { animation-delay: 1.8s; }
    .motion-link.delay-4::before { animation-delay: 2.4s; }
    .motion-link.delay-5::before { animation-delay: 3.0s; }
    .motion-link.delay-6::before { animation-delay: 3.6s; }
    @keyframes streamPulse {
        from { left: -18%; }
        to { left: 106%; }
    }
    .branch-strip {
        display: grid;
        grid-template-columns: 1.1fr 1.1fr 1fr;
        gap: 0.8rem;
        margin-top: 0.95rem;
    }
    .branch-card {
        border-radius: 22px;
        padding: 0.95rem 1rem;
        border: 1px solid rgba(15, 23, 42, 0.08);
        background: linear-gradient(180deg, rgba(255,255,255,0.95), rgba(246,248,252,0.95));
    }
    .branch-card strong {
        display: block;
        margin-bottom: 0.42rem;
        color: var(--ink);
    }
    .branch-card p {
        margin: 0;
        color: var(--muted);
        line-height: 1.5;
        font-size: 0.9rem;
    }
    .branch-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.72rem;
    }
    .branch-chip {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 0.32rem 0.62rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(37, 99, 235, 0.10);
        color: var(--ink);
    }
    .branch-chip.hot {
        background: rgba(255, 107, 53, 0.14);
        color: #9a3412;
    }
    .pipeline-visual-flow {
        display: flex;
        align-items: stretch;
        gap: 0.7rem;
        overflow-x: auto;
        padding: 0.15rem 0 0.35rem 0;
        margin-bottom: 1rem;
    }
    .pipeline-visual-node {
        min-width: 168px;
        max-width: 188px;
        border-radius: 20px;
        padding: 0.9rem 0.95rem;
        background: linear-gradient(180deg, rgba(255,255,255,0.96), rgba(245,248,252,0.96));
        border: 1px solid rgba(15, 23, 42, 0.08);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.84);
    }
    .pipeline-visual-link {
        align-self: center;
        flex: 0 0 42px;
        height: 8px;
        border-radius: 999px;
        background: linear-gradient(90deg, rgba(37,99,235,0.18), rgba(15,139,141,0.18), rgba(255,107,53,0.20));
        position: relative;
        overflow: hidden;
        margin-top: 1.8rem;
    }
    .pipeline-visual-link::before {
        content: "";
        position: absolute;
        inset: -2px auto -2px -30%;
        width: 44%;
        border-radius: 999px;
        background: linear-gradient(90deg, #2563EB, #0F8B8D, #FF6B35);
        animation: streamPulse 4.2s linear infinite;
    }
    .pipeline-node-kicker {
        color: #829ab1;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .pipeline-node-title {
        color: var(--ink);
        font-size: 1rem;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 0.35rem;
        overflow-wrap: anywhere;
    }
    .pipeline-node-shape {
        color: #2563EB;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .pipeline-node-note {
        color: var(--muted);
        font-size: 0.84rem;
        line-height: 1.5;
        overflow-wrap: anywhere;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _dominant_value(series: pd.Series) -> str:
    counts = series.value_counts()
    if counts.empty:
        return "Unknown"
    return str(counts.index[0])


def _build_lot_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for lot_name, lot_frame in manifest.groupby("lotName", sort=False):
        dominant_true = _dominant_value(lot_frame["true_label"])
        dominant_pred = _dominant_value(lot_frame["hybrid_pred"])
        rows.append(
            {
                "lotName": str(lot_name),
                "split": str(lot_frame["split"].iloc[0]),
                "wafer_count": int(len(lot_frame)),
                "unique_true_labels": int(lot_frame["true_label"].nunique()),
                "dominant_true_label": dominant_true,
                "dominant_pred_label": dominant_pred,
                "dominant_true_share": float((lot_frame["true_label"] == dominant_true).mean()),
                "hybrid_accuracy": float(lot_frame["hybrid_correct"].mean()),
                "hybrid_mean_confidence": float(lot_frame["hybrid_confidence"].mean()),
                "hybrid_min_confidence": float(lot_frame["hybrid_confidence"].min()),
                "hard_case_rate": float(lot_frame["hard_case"].mean()),
                "disagreement_rate": float(lot_frame["model_disagreement"].mean()),
                "mean_defect_density": float(lot_frame["defect_density"].mean()),
                "mean_radial_mean": float(lot_frame["radial_mean"].mean()),
                "mean_edge_distance": float(lot_frame["edge_distance_mean"].mean()),
                "mean_skeleton_fill": float(lot_frame["skeleton_fill_ratio"].mean()),
            }
        )
    return pd.DataFrame.from_records(rows)


@st.cache_data(show_spinner="Loading benchmark artifacts and visual assets...")
def load_data() -> dict[str, object]:
    manifest = pd.read_csv(SHOWCASE_DIR / "app_manifest.csv")
    experiment_results = pd.read_csv(REPORTS_DIR / "experiment_results.csv")
    selection_summary = _load_json(REPORTS_DIR / "selection_summary.json")
    preprocess_summary = _load_json(ARTIFACTS_DIR / "processed" / "preprocess_summary.json")
    presentation_cases = _load_json(SHOWCASE_DIR / "presentation_cases.json")
    class_descriptions = _load_json(SHOWCASE_DIR / "class_descriptions.json")
    feature_names = _load_json(ARTIFACTS_DIR / "processed" / "feature_names.json")
    images = np.load(ARTIFACTS_DIR / "processed" / "images_64.npz")["images"]
    features = np.load(ARTIFACTS_DIR / "processed" / "tabular_features.npz")["features"].astype(np.float32)

    lot_summary_path = SHOWCASE_DIR / "lot_summary.csv"
    lot_summary = pd.read_csv(lot_summary_path) if lot_summary_path.exists() else _build_lot_summary(manifest)

    probabilities_blob = np.load(SHOWCASE_DIR / "model_probabilities.npz")
    probabilities = {
        "random_forest": probabilities_blob["random_forest"].astype(np.float32),
        "extra_trees": probabilities_blob["extra_trees"].astype(np.float32),
        "small_cnn": probabilities_blob["small_cnn"].astype(np.float32),
        "hybrid": probabilities_blob["hybrid"].astype(np.float32),
    }

    feature_mean = features.mean(axis=0, keepdims=True)
    feature_std = features.std(axis=0, keepdims=True) + 1e-6
    feature_z = (features - feature_mean) / feature_std
    feature_index = {name: idx for idx, name in enumerate(feature_names)}
    sample_ids = manifest["sample_id"].astype(str).tolist()
    sample_id_to_index = {sample_id: idx for idx, sample_id in enumerate(sample_ids)}

    class_summary = (
        manifest.groupby("true_label", sort=False)
        .agg(
            sample_count=("sample_id", "count"),
            lot_count=("lotName", "nunique"),
            hybrid_accuracy=("hybrid_correct", "mean"),
            hybrid_confidence=("hybrid_confidence", "mean"),
            defect_density=("defect_density", "mean"),
        )
        .reindex(LABELS)
        .reset_index()
    )

    scatter_frame = manifest[
        [
            "sample_id",
            "true_label",
            "split",
            "defect_ratio",
            "edge_distance_mean",
            "radial_mean",
            "largest_component_anisotropy",
            "skeleton_fill_ratio",
            "defect_density",
        ]
    ].sample(n=min(2400, len(manifest)), random_state=42)

    feature_importances: dict[str, pd.DataFrame] = {}
    for model_key, filename in FEATURE_IMPORTANCE_FILES.items():
        path = REPORTS_DIR / filename
        if path.exists():
            feature_importances[model_key] = pd.read_csv(path)

    return {
        "manifest": manifest,
        "images": images,
        "features": features,
        "feature_z": feature_z,
        "feature_names": feature_names,
        "feature_index": feature_index,
        "sample_id_to_index": sample_id_to_index,
        "experiment_results": experiment_results,
        "selection_summary": selection_summary,
        "preprocess_summary": preprocess_summary,
        "presentation_cases": presentation_cases,
        "class_descriptions": class_descriptions,
        "probabilities": probabilities,
        "lot_summary": lot_summary,
        "class_summary": class_summary,
        "scatter_frame": scatter_frame,
        "feature_importances": feature_importances,
    }


def get_selected_model_key() -> str:
    value = st.session_state.get("selected_model_key", "hybrid")
    return value if value in MODEL_META else "hybrid"


def get_selected_model_label() -> str:
    return MODEL_META[get_selected_model_key()]["label"]


def ensure_valid_choice(key: str, options: list[str], default: str) -> str:
    value = st.session_state.get(key, default)
    if value not in options:
        value = default
    st.session_state[key] = value
    return value


def queue_navigation(page: str, *, sample_id: str | None = None, lot_name: str | None = None) -> None:
    if sample_id is not None:
        st.session_state["selected_sample_id"] = sample_id
    if lot_name is not None:
        st.session_state["selected_lot"] = lot_name
    st.session_state["pending_nav_page"] = page
    st.rerun()


def show_image(target, image: Image.Image, *, caption: str | None = None, width: int | None = None, fill: bool = False) -> None:
    kwargs: dict[str, object] = {}
    if caption is not None:
        kwargs["caption"] = caption
    if fill:
        kwargs["use_column_width"] = True
    elif width is not None:
        kwargs["width"] = width
    target.image(image, **kwargs)


def image_to_data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def summary_stat(summary: dict[str, object], primary_key: str, *fallback_keys: str, default: int = 0) -> int:
    for key in (primary_key, *fallback_keys):
        if key in summary:
            return int(summary[key])
    return int(default)


def render_overlay_image(tensor: np.ndarray, size: int = 340) -> Image.Image:
    valid_mask = tensor[0] > 0
    defect_mask = tensor[1] > 0
    image = np.zeros((tensor.shape[1], tensor.shape[2], 3), dtype=np.uint8)
    image[:] = np.array([248, 250, 252], dtype=np.uint8)
    image[valid_mask] = np.array([195, 216, 242], dtype=np.uint8)
    image[defect_mask] = np.array([255, 107, 53], dtype=np.uint8)
    return Image.fromarray(image).resize((size, size), Image.Resampling.NEAREST)


def render_channel_image(channel: np.ndarray, palette: str, size: int = 340) -> Image.Image:
    channel = np.asarray(channel, dtype=np.float32)
    channel = channel - channel.min()
    if channel.max() > 0:
        channel = channel / channel.max()
    if palette == "grayscale":
        rgb = np.repeat((channel * 255).astype(np.uint8)[..., None], 3, axis=2)
    elif palette == "edge":
        rgb = np.zeros((*channel.shape, 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(channel * 72, 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip(channel * 170 + 35, 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip(channel * 255, 0, 255).astype(np.uint8)
    else:
        rgb = np.zeros((*channel.shape, 3), dtype=np.uint8)
        rgb[..., 0] = 255
        rgb[..., 1] = np.clip(channel * 185 + 30, 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip(255 - channel * 140, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((size, size), Image.Resampling.NEAREST)


def metric_card(label: str, value: str, note: str, accent: str = "#102A43") -> str:
    return f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value" style="color:{accent};">{value}</div>
      <div class="metric-note">{note}</div>
    </div>
    """


def probability_chart(probability_vector: np.ndarray, *, top_n: int = 4, color: str = "#FF6B35") -> go.Figure:
    top_indices = np.argsort(probability_vector)[::-1][:top_n]
    top_values = probability_vector[top_indices]
    figure = go.Figure()
    figure.add_bar(
        x=top_values[::-1],
        y=[LABELS[index] for index in top_indices][::-1],
        orientation="h",
        marker_color=color,
        text=[f"{value:.3f}" for value in top_values[::-1]],
        textposition="outside",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    )
    figure.update_layout(
        height=280,
        margin=dict(l=12, r=12, t=12, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, 1], title="Probability", gridcolor="rgba(15,23,42,0.08)"),
        yaxis=dict(title=""),
    )
    return figure


def feature_profile_chart(feature_z: np.ndarray, feature_index: dict[str, int], selected_index: int) -> go.Figure:
    selected_values = []
    labels = []
    for feature_name, label in KEY_FEATURES.items():
        labels.append(label)
        selected_values.append(float(feature_z[selected_index][feature_index[feature_name]]))
    figure = go.Figure()
    figure.add_bar(
        x=selected_values,
        y=labels,
        orientation="h",
        marker_color=["#2563EB" if value >= 0 else "#FF6B35" for value in selected_values],
        text=[f"{value:+.2f} sigma" for value in selected_values],
        textposition="outside",
        hovertemplate="%{y}: %{x:+.2f} sigma<extra></extra>",
    )
    figure.update_layout(
        height=290,
        margin=dict(l=12, r=12, t=18, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Relative to benchmark mean", zeroline=True, zerolinecolor="rgba(15,23,42,0.12)"),
        yaxis=dict(title=""),
    )
    return figure


def model_bar_chart(experiment_results: pd.DataFrame) -> go.Figure:
    test_rows = experiment_results[experiment_results["split"] == "test"].copy()
    figure = go.Figure()
    for metric_name, color in [("accuracy", "#2563EB"), ("macro_f1", "#FF6B35")]:
        figure.add_bar(
            x=test_rows["model"],
            y=test_rows[metric_name],
            name=metric_name.replace("_", " ").title(),
            marker_color=color,
            text=[f"{value:.3f}" for value in test_rows[metric_name]],
            textposition="outside",
        )
    figure.update_layout(
        barmode="group",
        height=360,
        margin=dict(l=12, r=12, t=10, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, 1], gridcolor="rgba(15,23,42,0.08)"),
        xaxis=dict(title=""),
        legend=dict(orientation="h", y=1.1, x=0),
    )
    return figure


def dataset_landscape_chart(scatter_frame: pd.DataFrame) -> go.Figure:
    figure = px.scatter(
        scatter_frame,
        x="edge_distance_mean",
        y="defect_ratio",
        color="true_label",
        size="largest_component_anisotropy",
        size_max=18,
        hover_name="sample_id",
        opacity=0.72,
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    figure.update_layout(
        height=400,
        margin=dict(l=12, r=12, t=10, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend_title_text="True label",
        xaxis_title="Mean distance from edge",
        yaxis_title="Defect coverage",
    )
    return figure


def feature_importance_chart(frame: pd.DataFrame, color: str) -> go.Figure:
    top_frame = frame.sort_values("importance", ascending=False).head(12).iloc[::-1]
    figure = go.Figure()
    figure.add_bar(
        x=top_frame["importance"],
        y=top_frame["feature"],
        orientation="h",
        marker_color=color,
        text=[f"{value:.3f}" for value in top_frame["importance"]],
        textposition="outside",
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    )
    figure.update_layout(
        height=420,
        margin=dict(l=12, r=12, t=12, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Importance", gridcolor="rgba(15,23,42,0.08)"),
        yaxis=dict(title=""),
    )
    return figure


def cnn_stage_rows() -> list[dict[str, str]]:
    return [
        {"Stage": "Raw wafer map", "Shape": "64 x 64 map", "Meaning": "Defect layout before any learned representation is created"},
        {"Stage": "4-channel tensor", "Shape": "4 x 64 x 64", "Meaning": "Valid mask, defect mask, edge distance, center distance"},
        {"Stage": "Conv block 1", "Shape": "16 x 64 x 64", "Meaning": "Local edge fragments, small defect islands, and stroke hints"},
        {"Stage": "Conv block 2", "Shape": "32 x 32 x 32", "Meaning": "Regional motifs after downsampling, such as ring and edge neighborhoods"},
        {"Stage": "Conv block 3", "Shape": "64 x 16 x 16", "Meaning": "More abstract wafer geometry and defect layout context"},
        {"Stage": "Global pooled embedding", "Shape": "128", "Meaning": "Compressed learned summary of the wafer pattern"},
        {"Stage": "Class logits", "Shape": "8", "Meaning": "One raw score for each defect class before softmax"},
    ]


def cnn_motion_markup(selected_model: str) -> str:
    selected_label = MODEL_META[selected_model]["label"]
    story = MODEL_STORIES[selected_model]
    stage_cards = [
        ("Input", "Raw wafer map", "64 x 64", "Original spatial defect pattern before preprocessing.", "raw"),
        ("Tensor", "4-channel tensor", "4 x 64 x 64", "Valid mask, defect mask, edge distance, center distance.", "tensor"),
        ("CNN", "Conv block 1", "16 x 64 x 64", "Captures local edge fragments and tiny scratch cues.", "cnn"),
        ("CNN", "Conv block 2", "32 x 32 x 32", "Reads wider neighborhoods after the first downsample.", "cnn"),
        ("CNN", "Conv block 3", "64 x 16 x 16", "Builds higher-level wafer geometry and defect context.", "cnn"),
        ("Embed", "Global pooled vector", "128", "Compresses the wafer into a compact learned signature.", "cnn"),
        ("Output", selected_label, "8-way decision", "Final class scores and confidence surface for this lens.", "output"),
    ]
    html_parts = [
        '<div class="pipeline-theater">',
        '<div class="pipeline-topline"><strong>Animated CNN inference path</strong><span>Follow the wafer as it turns into tensor channels, learned feature maps, and final scores.</span></div>',
        '<div class="motion-grid">',
    ]
    for idx, (kicker, title, shape, note, css_class) in enumerate(stage_cards):
        html_parts.append(
            f"""
            <div class="motion-stage {css_class}">
              <div class="stage-kicker">{kicker}</div>
              <div class="stage-title">{title}</div>
              <div class="stage-shape">{shape}</div>
              <div class="stage-note">{note}</div>
            </div>
            """
        )
        if idx < len(stage_cards) - 1:
            html_parts.append(f'<div class="motion-link delay-{min(idx, 6)}"></div>')
    html_parts.append("</div>")
    html_parts.append(
        f"""
        <div class="branch-strip">
          <div class="branch-card">
            <strong>What moves through the network</strong>
            <p>Each animated link represents information flowing forward: first the wafer mask geometry, then progressively more abstract feature maps, and finally the 8-class score vector.</p>
            <div class="branch-chip-row">
              <span class="branch-chip">Spatial masks</span>
              <span class="branch-chip">Feature maps</span>
              <span class="branch-chip hot">Class probabilities</span>
            </div>
          </div>
          <div class="branch-card">
            <strong>Why these stages matter</strong>
            <p>Early blocks see local strokes and islands. Middle blocks see edge rings and regional structure. The embedding stage becomes the compact learned identity of the wafer.</p>
            <div class="branch-chip-row">
              <span class="branch-chip">Edge cues</span>
              <span class="branch-chip">Ring context</span>
              <span class="branch-chip">Scratch shape</span>
            </div>
          </div>
          <div class="branch-card">
            <strong>Current model lens</strong>
            <p><strong>{selected_label}</strong><br/>{story}</p>
            <div class="branch-chip-row">
              <span class="branch-chip hot">Selected lens</span>
            </div>
          </div>
        </div>
        """
    )
    html_parts.append("</div>")
    return "".join(html_parts)


def pipeline_flow_chart() -> go.Figure:
    labels = [
        "Raw wafer map",
        "Valid mask",
        "Defect mask",
        "Edge distance",
        "Center distance",
        "Handcrafted features",
        "CNN tensor branch",
        "Tree ensemble output",
        "CNN probabilities",
        "Hybrid decision",
    ]
    source = [0, 0, 0, 0, 1, 2, 3, 4, 6, 5, 8, 7]
    target = [1, 2, 3, 4, 5, 5, 5, 5, 8, 7, 9, 9]
    value = [1, 1, 1, 1, 1.2, 1.2, 1.2, 1.2, 2.0, 1.4, 1.5, 1.3]
    figure = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(
                pad=18,
                thickness=18,
                line=dict(color="rgba(15,23,42,0.10)", width=1),
                label=labels,
                color=[
                    "#2563EB",
                    "#60A5FA",
                    "#FF6B35",
                    "#0F8B8D",
                    "#7C3AED",
                    "#0F8B8D",
                    "#2563EB",
                    "#0F8B8D",
                    "#C026D3",
                    "#FF6B35",
                ],
            ),
            link=dict(
                source=source,
                target=target,
                value=value,
                color="rgba(37,99,235,0.18)",
            ),
        )
    )
    figure.update_layout(
        height=420,
        margin=dict(l=12, r=12, t=12, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def cnn_architecture_chart() -> go.Figure:
    stages = [
        ("4 x 64 x 64", "Input tensor"),
        ("16 x 64 x 64", "Conv block 1"),
        ("32 x 32 x 32", "Downsample block 2"),
        ("64 x 16 x 16", "Downsample block 3"),
        ("128", "Global pooled embedding"),
        ("8", "Class logits"),
    ]
    x_values = list(range(len(stages)))
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=x_values,
            y=[1] * len(stages),
            mode="markers+text",
            marker=dict(size=[34, 42, 48, 54, 42, 32], color=["#2563EB", "#3B82F6", "#0F8B8D", "#14B8A6", "#C026D3", "#FF6B35"]),
            text=[stage for stage, _ in stages],
            textposition="top center",
            hovertext=[description for _, description in stages],
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    for left, right in zip(x_values[:-1], x_values[1:], strict=True):
        figure.add_annotation(
            x=right - 0.08,
            y=1,
            ax=left + 0.08,
            ay=1,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="rgba(16,42,67,0.35)",
        )
    figure.update_layout(
        height=250,
        margin=dict(l=12, r=12, t=24, b=12),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, range=[0.75, 1.25]),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def lot_timeline_chart(lot_frame: pd.DataFrame, model_key: str) -> go.Figure:
    timeline = lot_frame.sort_values("waferIndex").copy()
    timeline["correct_text"] = np.where(timeline[f"{model_key}_correct"], "Correct", "Miss")
    figure = px.scatter(
        timeline,
        x="waferIndex",
        y=f"{model_key}_confidence",
        color="true_label",
        symbol="correct_text",
        hover_name="sample_id",
        hover_data={
            "true_label": True,
            f"{model_key}_pred": True,
            f"{model_key}_confidence": ":.3f",
            "waferIndex": True,
            "correct_text": True,
        },
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    figure.update_traces(marker=dict(size=11, line=dict(width=0.8, color="white")))
    figure.update_layout(
        height=360,
        margin=dict(l=12, r=12, t=10, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Wafer index inside the lot",
        yaxis_title="Model confidence",
        yaxis=dict(range=[0, 1]),
    )
    return figure


def lot_model_chart(lot_frame: pd.DataFrame) -> go.Figure:
    rows = []
    for model_key, meta in MODEL_META.items():
        rows.append(
            {
                "model": meta["label"],
                "accuracy": float(lot_frame[f"{model_key}_correct"].mean()),
            }
        )
    frame = pd.DataFrame(rows)
    figure = go.Figure()
    figure.add_bar(
        x=frame["model"],
        y=frame["accuracy"],
        marker_color=[MODEL_META[key]["color"] for key in MODEL_META],
        text=[f"{value:.2f}" for value in frame["accuracy"]],
        textposition="outside",
    )
    figure.update_layout(
        height=320,
        margin=dict(l=12, r=12, t=12, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, 1], gridcolor="rgba(15,23,42,0.08)"),
        xaxis=dict(title=""),
    )
    return figure


def sample_model_confidence_chart(row: pd.Series) -> go.Figure:
    frame = pd.DataFrame(
        [
            {
                "model": meta["label"],
                "confidence": float(row[f"{model_key}_confidence"]),
                "correct": "Correct" if bool(row[f"{model_key}_correct"]) else "Miss",
                "prediction": str(row[f"{model_key}_pred"]),
                "color": meta["color"],
            }
            for model_key, meta in MODEL_META.items()
        ]
    )
    figure = go.Figure()
    figure.add_bar(
        x=frame["model"],
        y=frame["confidence"],
        marker_color=frame["color"],
        text=[f"{prediction}<br>{confidence:.3f}" for prediction, confidence in zip(frame["prediction"], frame["confidence"], strict=True)],
        textposition="outside",
        hovertemplate="%{x}<br>Pred: %{text}<extra></extra>",
    )
    figure.update_layout(
        height=310,
        margin=dict(l=12, r=12, t=12, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, 1], title="Confidence", gridcolor="rgba(15,23,42,0.08)"),
        xaxis=dict(title=""),
    )
    return figure


def sample_probability_heatmap(probabilities: dict[str, np.ndarray], selected_index: int) -> go.Figure:
    matrix = []
    rows = []
    for model_key, meta in MODEL_META.items():
        rows.append(meta["label"])
        matrix.append(probabilities[model_key][selected_index])
    figure = px.imshow(
        np.asarray(matrix),
        x=LABELS,
        y=rows,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Blues",
        zmin=0.0,
        zmax=1.0,
    )
    figure.update_layout(
        height=320,
        margin=dict(l=12, r=12, t=12, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Class",
        yaxis_title="Model",
    )
    return figure


def lot_density_chart(lot_frame: pd.DataFrame, model_key: str) -> go.Figure:
    chart_frame = lot_frame.sort_values("waferIndex").copy()
    chart_frame["status"] = np.where(chart_frame[f"{model_key}_correct"], "Correct", "Miss")
    figure = px.scatter(
        chart_frame,
        x="waferIndex",
        y="defect_density",
        size=f"{model_key}_confidence",
        color="status",
        hover_name="sample_id",
        hover_data={
            "true_label": True,
            f"{model_key}_pred": True,
            "defect_density": ":.3f",
            f"{model_key}_confidence": ":.3f",
        },
        color_discrete_map={"Correct": "#0F8B8D", "Miss": "#FF6B35"},
    )
    figure.update_layout(
        height=320,
        margin=dict(l=12, r=12, t=12, b=12),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Wafer index inside the lot",
        yaxis_title="Defect density",
    )
    return figure


def find_similar_indices(
    selected_index: int,
    manifest: pd.DataFrame,
    feature_z: np.ndarray,
    *,
    label_column: str,
    top_k: int = 4,
) -> list[int]:
    selected_label = manifest.iloc[selected_index][label_column]
    candidate_indices = manifest.index[manifest[label_column] == selected_label].to_numpy()
    candidate_indices = candidate_indices[candidate_indices != selected_index]
    if len(candidate_indices) == 0:
        return []
    distances = np.linalg.norm(feature_z[candidate_indices] - feature_z[selected_index], axis=1)
    order = np.argsort(distances)[:top_k]
    return candidate_indices[order].tolist()


def build_case_explanation(predicted_label: str, row: pd.Series, feature_index: dict[str, int], feature_vector: np.ndarray) -> list[str]:
    radial_mean = float(feature_vector[feature_index["radial_mean"]])
    edge_distance = float(feature_vector[feature_index["edge_distance_mean"]])
    skeleton_fill = float(feature_vector[feature_index["skeleton_fill_ratio"]])
    anisotropy = float(feature_vector[feature_index["largest_component_anisotropy"]])
    defect_ratio = float(feature_vector[feature_index["defect_ratio"]])

    reasons: list[str] = []
    if predicted_label == "Scratch":
        reasons.append("The dominant component is elongated, which aligns with a scratch-like line defect.")
    elif predicted_label == "Edge-Loc":
        reasons.append("The defect cluster stays close to the wafer boundary instead of drifting toward the center.")
    elif predicted_label == "Edge-Ring":
        reasons.append("The defect mass follows the outer boundary more like a ring than a spot.")
    elif predicted_label == "Center":
        reasons.append("The defect sits in a relatively central position with low radial spread.")
    elif predicted_label == "Loc":
        reasons.append("The defect is compact and localized rather than broadly distributed.")
    elif predicted_label == "Donut":
        reasons.append("The pattern leaves a clearer center and forms a ring-shaped structure.")
    elif predicted_label == "Random":
        reasons.append("The defects are scattered without a dominant geometric signature.")
    elif predicted_label == "Near-full":
        reasons.append("A large fraction of the valid wafer area is defective, which matches near-full coverage.")

    if skeleton_fill > 0.22:
        reasons.append("Skeleton density is elevated, which reinforces connected line-like structure.")
    if edge_distance < 0.24:
        reasons.append("Average defect pixels are positioned close to the edge.")
    if radial_mean < 0.36:
        reasons.append("The defect mass remains relatively central.")
    if anisotropy > 6.0:
        reasons.append("The main defect region has a strong preferred direction.")
    if defect_ratio > 0.55:
        reasons.append("Overall defect coverage is high across the valid wafer area.")
    if row["model_disagreement"]:
        reasons.append("Model disagreement suggests this sample sits near a class boundary.")
    return reasons[:4]


def build_lot_story(*, accuracy: float, disagreement_rate: float, unique_true_labels: int) -> str:
    if accuracy >= 0.95 and disagreement_rate <= 0.1:
        return "This lot is visually consistent. The hybrid model sees a stable pattern family with little disagreement."
    if accuracy < 0.75:
        return "This lot is challenging. Accuracy drops because several wafers look ambiguous or cross class boundaries."
    if disagreement_rate >= 0.25:
        return "This lot is mixed. The classical models and CNN often disagree, which is a strong signal for borderline cases."
    if unique_true_labels > 2:
        return "This lot contains multiple visual modes, so it is useful for demoing diversity inside a single manufacturing group."
    return "This lot is moderately stable with a few notable edge cases worth exploring in detail."


def build_presentation_points(
    step: dict[str, str],
    row: pd.Series,
    feature_index: dict[str, int],
    feature_vector: np.ndarray,
    selected_model: str,
) -> list[str]:
    points: list[str] = []
    model_label = MODEL_META[selected_model]["label"]
    model_prediction = str(row[f"{selected_model}_pred"])
    model_confidence = float(row[f"{selected_model}_confidence"])
    if bool(row[f"{selected_model}_correct"]):
        points.append(
            f"{model_label} lands on {model_prediction} with {model_confidence:.3f} confidence, so this slide works as a stable reference point."
        )
    else:
        points.append(
            f"This is the deliberate tension point in the story: {model_label} predicts {model_prediction} instead of {row['true_label']} at {model_confidence:.3f} confidence."
        )

    vote_counts = pd.Series([str(row[f"{model_key}_pred"]) for model_key in MODEL_META]).value_counts()
    if len(vote_counts) == 1:
        points.append("All four models agree on the visual story, which makes the message immediate for a first-time viewer.")
    else:
        leading_label = str(vote_counts.index[0])
        leading_votes = int(vote_counts.iloc[0])
        points.append(
            f"The model vote is split: {leading_votes} of 4 models lean toward {leading_label}, which is a strong sign that this wafer sits near a class boundary."
        )

    points.extend(build_case_explanation(model_prediction, row, feature_index, feature_vector)[:2])
    if str(row["split"]) == "test":
        points.append("This sample comes from the held-out test split, so the story is being told with genuinely unseen wafers.")
    else:
        points.append(f"This sample is part of the {row['split']} split and is useful for explaining the visual pattern before moving deeper.")
    return points[:4]


def top_confusion_pairs(confusion_frame: pd.DataFrame, *, top_k: int = 5) -> pd.DataFrame:
    values = confusion_frame.copy()
    for idx in values.index:
        if idx in values.columns:
            values.loc[idx, idx] = 0
    melted = (
        values.stack()
        .rename("count")
        .reset_index()
        .rename(columns={"level_0": "true_label", "level_1": "predicted_label"})
        .sort_values("count", ascending=False)
    )
    return melted[melted["count"] > 0].head(top_k)


def presentation_progress_markup(presentation_sequence: list[dict[str, str]], current_step: int) -> str:
    cards: list[str] = ['<div class="present-progress-shell">']
    for idx, item in enumerate(presentation_sequence):
        status = "Now showing" if idx == current_step else ("Reviewed" if idx < current_step else "Upcoming")
        active_class = " active" if idx == current_step else ""
        cards.append(
            dedent(
                f"""
                <div class="present-step-card{active_class}">
                  <div class="present-step-index">{idx + 1}</div>
                  <div class="present-step-title">{item['title']}</div>
                  <div class="present-step-note">{status}</div>
                </div>
                """
            ).strip()
        )
    cards.append("</div>")
    return "".join(cards)


def presentation_stage_markup(step: dict[str, str], row: pd.Series, image: Image.Image, current_step: int, total_steps: int) -> str:
    image_uri = image_to_data_uri(image)
    return dedent(
        f"""
        <div class="present-stage-shell">
          <div class="present-stage-topline">
            <div>
              <div class="present-stage-kicker">Live demo frame</div>
              <div class="present-stage-id">{row['sample_id']}</div>
            </div>
            <div class="present-meta-pill">Step {current_step + 1} / {total_steps}</div>
          </div>
          <div class="present-stage-caption">A centered showcase view keeps the wafer readable on large screens and makes the defect geometry feel intentional instead of accidental.</div>
          <div class="present-meta-row">
            <span class="present-meta-pill">True label: {row['true_label']}</span>
            <span class="present-meta-pill">Lot {row['lotName']}</span>
            <span class="present-meta-pill">Split {row['split']}</span>
            <span class="present-meta-pill">Density {row['defect_density']:.3f}</span>
          </div>
          <div class="present-image-wrap">
            <img class="present-image" src="{image_uri}" alt="{row['sample_id']}" />
          </div>
        </div>
        """
    ).strip()


def presentation_story_markup(step: dict[str, str], row: pd.Series, points: list[str], selected_model: str) -> str:
    model_label = MODEL_SHORT_LABELS[selected_model]
    model_prediction = str(row[f"{selected_model}_pred"])
    model_confidence = float(row[f"{selected_model}_confidence"])
    confidence_width = max(8.0, min(100.0, model_confidence * 100.0))
    callouts = "".join([f'<div class="present-callout">{point}</div>' for point in points])
    return dedent(
        f"""
        <div class="present-story-card">
          <div class="present-story-kicker">Presentation narrative</div>
          <div class="present-story-title">{step['title']}</div>
          <div class="present-story-note">{step['note']}</div>
          <div class="badge-row">
            <span class="badge accent-badge">True label: {row['true_label']}</span>
            <span class="badge soft-badge">{model_label} prediction: {model_prediction}</span>
            <span class="badge">Confidence {model_confidence:.3f}</span>
          </div>
          <div class="present-callout-list">{callouts}</div>
          <div class="present-story-kicker">{model_label} confidence</div>
          <div class="present-confidence-bar">
            <div class="present-confidence-fill" style="width: {confidence_width:.1f}%;"></div>
          </div>
        </div>
        """
    ).strip()


def presentation_model_grid_markup(row: pd.Series, selected_model: str) -> str:
    cards: list[str] = ['<div class="present-model-grid">']
    for model_key, meta in MODEL_META.items():
        status = "Correct" if bool(row[f"{model_key}_correct"]) else "Miss"
        active_class = " active" if model_key == selected_model else ""
        lens_badge = '<div class="present-model-badge">Current lens</div>' if model_key == selected_model else ""
        cards.append(
            dedent(
                f"""
                <div class="present-model-card{active_class}">
                  {lens_badge}
                  <div class="present-model-name">{MODEL_SHORT_LABELS[model_key]}</div>
                  <div class="present-model-pred" style="color:{meta['color']};">{row[f"{model_key}_pred"]}</div>
                  <div class="present-model-meta">Confidence {row[f"{model_key}_confidence"]:.3f} | {status}</div>
                </div>
                """
            ).strip()
        )
    cards.append("</div>")
    return "".join(cards)


def selected_model_results_row(experiment_results: pd.DataFrame, selected_model: str) -> pd.Series:
    return experiment_results[
        (experiment_results["split"] == "test")
        & (experiment_results["model"] == MODEL_META[selected_model]["label"])
    ].iloc[0]


def pipeline_flow_nodes(selected_model: str, feature_count: int) -> list[tuple[str, str, str, str]]:
    if selected_model == "hybrid":
        return [
            ("Input", "Raw wafer map", "64 x 64", "Original spatial defect layout before the two branches split."),
            ("Tabular", "Geometry features", f"{feature_count} features", "Coverage, edge, radial, component, and skeleton statistics."),
            ("Tensor", "CNN tensor", "4 x 64 x 64", "Valid mask, defect mask, edge distance, and center distance."),
            ("CNN", "CNN probabilities", "8", "The CNN turns the tensor view into class probabilities."),
            ("Fusion", "Hybrid merge", f"{feature_count + len(LABELS)} inputs", "Tabular features and CNN probabilities are fused in the final ensemble."),
            ("Output", "Final decision", "8-way score", "Final class confidence for the selected model lens."),
        ]
    if selected_model == "small_cnn":
        return [
            ("Input", "Raw wafer map", "64 x 64", "Original defect layout before the image-like tensor is built."),
            ("Tensor", "4-channel tensor", "4 x 64 x 64", "Valid mask, defect mask, edge distance, and center distance."),
            ("CNN", "Conv stack", "Feature maps", "Successive convolution blocks learn local-to-global wafer geometry."),
            ("Pool", "Global embedding", "128", "The network compresses the wafer into a compact learned signature."),
            ("Output", "Class logits", "8", "The CNN emits one raw score for each defect class."),
        ]
    model_name = MODEL_SHORT_LABELS[selected_model]
    return [
        ("Input", "Raw wafer map", "64 x 64", "Original wafer layout before feature extraction."),
        ("Mask", "Wafer masks", "2 masks", "Separates valid wafer area and the defect footprint."),
        ("Feature", "Feature vector", f"{feature_count} features", "Engineered geometry and distance signals summarize the wafer."),
        ("Ensemble", model_name, "Tree votes", f"{model_name} evaluates the feature vector across many decision paths."),
        ("Output", "Final decision", "8-way score", "Votes are aggregated into class confidence and prediction."),
    ]


def pipeline_visual_flow_markup(selected_model: str, feature_count: int) -> str:
    html_parts = ['<div class="pipeline-visual-flow">']
    nodes = pipeline_flow_nodes(selected_model, feature_count)
    for index, (kicker, title, shape, note) in enumerate(nodes):
        html_parts.append(
            dedent(
                f"""
                <div class="pipeline-visual-node">
                  <div class="pipeline-node-kicker">{kicker}</div>
                  <div class="pipeline-node-title">{title}</div>
                  <div class="pipeline-node-shape">{shape}</div>
                  <div class="pipeline-node-note">{note}</div>
                </div>
                """
            ).strip()
        )
        if index < len(nodes) - 1:
            html_parts.append('<div class="pipeline-visual-link"></div>')
    html_parts.append("</div>")
    return "".join(html_parts)


def pipeline_story_markup(selected_model: str, feature_count: int) -> str:
    if selected_model == "hybrid":
        headline = "Hybrid fusion walkthrough"
        copy = "The hybrid lens runs two views in parallel: handcrafted geometry for stability and CNN probabilities for harder visual patterns."
        cards = [
            (
                "Input and features",
                f"The wafer first becomes a {feature_count}-feature geometry summary including coverage, edge distance, radial position, and skeleton statistics.",
                ["Geometry", "Coverage", "Edge cues"],
            ),
            (
                "CNN branch",
                "In parallel, the 4-channel tensor is read by the CNN so local defect shapes and neighborhood context are preserved.",
                ["Tensor", "CNN", "Spatial context"],
            ),
            (
                "Fusion decision",
                "The final hybrid decision is made by combining the stable tabular branch with the more expressive CNN probability surface.",
                ["Fusion", "8-class score", "Final lens"],
            ),
        ]
    else:
        model_name = MODEL_SHORT_LABELS[selected_model]
        if selected_model == "small_cnn":
            headline = "Small CNN inference path"
            copy = "This lens stays fully in the image-like tensor branch: the wafer is converted into 4 channels and the CNN learns the pattern directly from spatial context."
            cards = [
                (
                    "Spatial input",
                    "The wafer remains in image form so local islands, ring structure, and boundary cues are preserved instead of being compressed too early.",
                    ["4 channels", "Spatial", "Context"],
                ),
                (
                    "Learned filters",
                    "Convolution blocks build feature maps that respond to local fragments first and broader wafer geometry later.",
                    ["Conv blocks", "Feature maps", "Embedding"],
                ),
                (
                    "Direct decision",
                    "The CNN produces the class scores directly from the learned embedding without the handcrafted feature branch.",
                    ["CNN only", "8-class score", "Direct output"],
                ),
            ]
        else:
            headline = f"{model_name} decision path"
            copy = "This lens stays fully in the handcrafted feature space: the wafer is summarized into geometry statistics and the ensemble makes the final class decision from that vector."
            cards = [
                (
                    "Raw wafer map",
                    "The valid mask and defect mask define the usable region and the defect footprint before any model-specific scoring begins.",
                    ["Overlay", "Mask", "Raw layout"],
                ),
                (
                    "Feature vector",
                    f"The wafer is compressed into {feature_count} engineered signals such as defect ratio, radial mean, edge distance, anisotropy, and skeleton fill.",
                    ["Tabular features", "Geometry", "Distances"],
                ),
                (
                    "Ensemble output",
                    f"{model_name} votes across many decision paths to produce the final 8-class prediction and confidence score.",
                    ["Tree splits", "Vote", "Final class"],
                ),
            ]

    html_parts = [
        '<div class="pipeline-theater">',
        f'<div class="pipeline-topline"><strong>{headline}</strong><span>{copy}</span></div>',
        pipeline_visual_flow_markup(selected_model, feature_count),
        '<div class="branch-strip">',
    ]
    for title, body, chips in cards:
        chip_markup = "".join([f'<span class="branch-chip">{chip}</span>' for chip in chips])
        html_parts.append(
            f"""
            <div class="branch-card">
              <strong>{title}</strong>
              <p>{body}</p>
              <div class="branch-chip-row">{chip_markup}</div>
            </div>
            """
        )
    html_parts.append("</div></div>")
    return "".join(html_parts)


def pipeline_stage_rows(selected_model: str, feature_count: int) -> list[dict[str, str]]:
    if selected_model == "small_cnn":
        return cnn_stage_rows()
    if selected_model == "hybrid":
        return [
            {"Stage": "Raw wafer map", "Shape": "64 x 64 map", "Meaning": "Original spatial defect layout before either branch starts."},
            {"Stage": "Handcrafted branch", "Shape": f"{feature_count} features", "Meaning": "Coverage, radial, edge, component, and skeleton statistics."},
            {"Stage": "CNN tensor branch", "Shape": "4 x 64 x 64", "Meaning": "Valid mask, defect mask, edge distance, center distance."},
            {"Stage": "CNN probabilities", "Shape": "8", "Meaning": "The CNN converts the tensor view into 8 class probabilities."},
            {"Stage": "Fusion layer", "Shape": f"{feature_count + len(LABELS)} inputs", "Meaning": "Feature vector and CNN probabilities are combined in the final tree ensemble."},
            {"Stage": "Hybrid decision", "Shape": "8", "Meaning": "Final class scores and the selected prediction for the current lens."},
        ]
    model_name = MODEL_SHORT_LABELS[selected_model]
    return [
        {"Stage": "Raw wafer map", "Shape": "64 x 64 map", "Meaning": "Original wafer layout before engineered statistics are extracted."},
        {"Stage": "Valid and defect masks", "Shape": "2 masks", "Meaning": "Separates usable wafer area from the defect footprint."},
        {"Stage": "Feature vector", "Shape": f"{feature_count} features", "Meaning": "Tabular summary of density, radial, edge, component, and skeleton cues."},
        {"Stage": f"{model_name} ensemble", "Shape": "Decision paths", "Meaning": "Multiple tree paths evaluate the engineered feature vector."},
        {"Stage": "Class confidence", "Shape": "8", "Meaning": "The ensemble aggregates votes into class confidences."},
    ]


def render_model_summary(row: pd.Series) -> None:
    columns = st.columns(4)
    for column, (model_key, meta) in zip(columns, MODEL_META.items(), strict=True):
        status = "Correct" if row[f"{model_key}_correct"] else "Miss"
        with column:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="mini-model-kicker">{MODEL_SHORT_LABELS[model_key]}</div>
                    <div class="mini-model-value" style="color:{meta['color']};">{row[f"{model_key}_pred"]}</div>
                    <div class="mini-model-note">Confidence {row[f"{model_key}_confidence"]:.3f} | {status}</div>
                    """,
                    unsafe_allow_html=True,
                )


def render_sample_card(row: pd.Series, tensor: np.ndarray, key_prefix: str) -> None:
    selected_model = get_selected_model_key()
    status = "Correct" if row[f"{selected_model}_correct"] else "Mismatch"
    with st.container(border=True):
        show_image(st, render_overlay_image(tensor, size=320), fill=True)
        st.markdown(
            f"""
            <div class="sample-card-title">{row['sample_id']}</div>
            <div class="sample-card-grid">
              <div class="sample-card-item">
                <span class="sample-card-label">True label</span>
                <span class="sample-card-value">{row['true_label']}</span>
              </div>
              <div class="sample-card-item">
                <span class="sample-card-label">Prediction</span>
                <span class="sample-card-value">{row[f'{selected_model}_pred']}</span>
              </div>
              <div class="sample-card-item">
                <span class="sample-card-label">Confidence</span>
                <span class="sample-card-value">{row[f'{selected_model}_confidence']:.3f}</span>
              </div>
              <div class="sample-card-item">
                <span class="sample-card-label">Lot</span>
                <span class="sample-card-value">{row['lotName']}</span>
              </div>
            </div>
            <div class="sample-card-status">{status} on the current lens | Defect density {row['defect_density']:.3f}</div>
            """,
            unsafe_allow_html=True,
        )
        action_columns = st.columns(2, gap="small")
        if action_columns[0].button("Spotlight", key=f"{key_prefix}_case_{row['sample_id']}"):
            queue_navigation("Wafer Spotlight", sample_id=str(row["sample_id"]), lot_name=str(row["lotName"]))
        if action_columns[1].button("Lot", key=f"{key_prefix}_lot_{row['sample_id']}"):
            queue_navigation("Lot Explorer", sample_id=str(row["sample_id"]), lot_name=str(row["lotName"]))


def overview_page(data: dict[str, object]) -> None:
    manifest = data["manifest"]
    experiment_results = data["experiment_results"]
    selection_summary = data["selection_summary"]
    preprocess_summary = data["preprocess_summary"]
    images = data["images"]
    class_summary = data["class_summary"]
    presentation_cases = data["presentation_cases"]
    sample_lookup = data["sample_id_to_index"]
    selected_model = get_selected_model_key()

    best_model = selection_summary["best_model_selected_by_val_macro_f1"]
    best_accuracy = selection_summary["best_model_test_accuracy"]
    best_macro_f1 = selection_summary["best_model_test_macro_f1"]
    hero_sample_id = presentation_cases["hero_samples"][0] if presentation_cases.get("hero_samples") else manifest["sample_id"].iloc[0]
    hero_index = sample_lookup[hero_sample_id]
    hero_row = manifest.iloc[hero_index]

    hero_left, hero_right = st.columns([1.05, 0.95], gap="large")
    with hero_left:
        st.markdown(
            f"""
            <div class="hero-card">
              <div class="hero-kicker">Presentation-first benchmark tour</div>
              <div class="hero-title">Wafer Defect Explorer</div>
              <p class="hero-subtitle">A presentation-first showcase for the leakage-safe 8-class wafer benchmark. The first screen should help a new viewer understand the wafer visual, the trust signal, and the recommended story path in a few seconds.</p>
              <div class="badge-row">
                <span class="badge accent-badge">Best model: {best_model}</span>
                <span class="badge">Test accuracy {best_accuracy:.3f}</span>
                <span class="badge soft-badge">Macro F1 {best_macro_f1:.3f}</span>
                <span class="badge">Lot-held-out split</span>
                <span class="badge soft-badge">8 defect classes</span>
              </div>
              <ul class="hero-proof-list">
                <li>Start with a clear wafer example instead of opening on a wall of metrics.</li>
                <li>Move naturally from overview to gallery, spotlight, and presentation without changing the visual language.</li>
                <li>Keep every claim tied to the bundled benchmark artifacts so the demo feels trustworthy.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hero_right:
        with st.container(border=True):
            show_image(st, render_overlay_image(images[hero_index], size=330), fill=True)
            st.markdown(
                f"""
                <div class="sample-card-title">Visual anchor for the first impression</div>
                <div class="sample-card-status">Start with a wafer before the charts. This opening example stays consistent with the current model lens so the first impression already matches the rest of the demo.</div>
                <div class="badge-row">
                  <span class="badge accent-badge">True label: {hero_row['true_label']}</span>
                  <span class="badge soft-badge">{MODEL_SHORT_LABELS[selected_model]} prediction: {hero_row[f'{selected_model}_pred']}</span>
                  <span class="badge">Confidence {hero_row[f'{selected_model}_confidence']:.3f}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    metric_columns = st.columns(3, gap="large")
    sample_count = summary_stat(preprocess_summary, "sample_count", "n_samples", default=len(manifest))
    lot_count = summary_stat(preprocess_summary, "lot_count", "n_lots", default=manifest["lotName"].nunique())
    metric_columns[0].markdown(
        metric_card("Samples", f"{sample_count:,}", "Filtered to the 8 defect classes"),
        unsafe_allow_html=True,
    )
    metric_columns[1].markdown(
        metric_card("Lots", f"{lot_count:,}", "No lot overlap across train / val / test"),
        unsafe_allow_html=True,
    )
    metric_columns[2].markdown(
        metric_card("Best macro F1", f"{best_macro_f1:.3f}", "Balanced performance across all defect families", accent="#0F8B8D"),
        unsafe_allow_html=True,
    )

    action_columns = st.columns(3, gap="medium")
    if action_columns[0].button("Open Gallery", key="quick_gallery"):
        queue_navigation("Wafer Gallery")
    if action_columns[1].button("Open Spotlight", key="quick_spotlight"):
        queue_navigation("Wafer Spotlight")
    if action_columns[2].button("Start Presentation", key="quick_presentation"):
        queue_navigation("Presentation Mode")

    st.markdown(
        """
        <div class="overview-flow-strip">
          <span class="overview-flow-label">Recommended flow</span>
          <span class="overview-flow-step active">1. See the wafer</span>
          <span class="overview-flow-arrow">→</span>
          <span class="overview-flow-step">2. Compare predictions</span>
          <span class="overview-flow-arrow">→</span>
          <span class="overview-flow-step">3. Tell the benchmark story</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary_left, summary_right = st.columns([0.9, 1.1], gap="large")
    with summary_left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Presenter takeaway</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="story-box">
                  <strong>Current model lens</strong><br/><br/>
                  {MODEL_META[selected_model]['label']}<br/>
                  {MODEL_STORIES[selected_model]}
                  <ul>
                    <li>The test score is credible because entire lots are held out together.</li>
                    <li>The overview now stays focused on the headline message instead of stacking many competing visuals.</li>
                    <li>Use Gallery for browsing, Spotlight for one wafer, and Presentation Mode for the clean demo path.</li>
                  </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with summary_right:
        with st.container(border=True):
            st.markdown('<div class="section-title">Benchmark scorecard</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-copy">One chart is enough here: it shows why the hybrid model is the default lens for the presentation.</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(model_bar_chart(experiment_results), use_container_width=True)

    with st.container(border=True):
        st.markdown('<div class="section-title">Class snapshot</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-copy">A compact table keeps the overview readable while still showing class coverage and headline quality.</div>',
            unsafe_allow_html=True,
        )
        display_frame = class_summary[["true_label", "sample_count", "lot_count", "hybrid_accuracy", "hybrid_confidence"]].copy()
        display_frame["hybrid_accuracy"] = display_frame["hybrid_accuracy"].map(lambda value: f"{value:.3f}")
        display_frame["hybrid_confidence"] = display_frame["hybrid_confidence"].map(lambda value: f"{value:.3f}")
        display_frame = display_frame.rename(
            columns={
                "true_label": "Class",
                "sample_count": "Samples",
                "lot_count": "Lots",
                "hybrid_accuracy": "Hybrid acc.",
                "hybrid_confidence": "Mean conf.",
            }
        )
        st.dataframe(display_frame, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">Featured wafers</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Three strong examples are enough to establish the visual language without overcrowding the first page.</div>',
        unsafe_allow_html=True,
    )
    columns = st.columns(3, gap="large")
    for column, sample_id in zip(columns, presentation_cases["hero_samples"][:3], strict=False):
        if sample_id not in sample_lookup:
            continue
        index = sample_lookup[sample_id]
        row = manifest.iloc[index]
        with column:
            render_sample_card(row, images[index], key_prefix=f"overview_{sample_id}")


def gallery_page(data: dict[str, object]) -> None:
    manifest = data["manifest"]
    images = data["images"]
    class_descriptions = data["class_descriptions"]
    global_model = get_selected_model_key()

    st.markdown('<div class="section-title">Wafer Gallery</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Browse the saved dataset like a visual catalog. Filter by split, label, lot, model behavior, or confidence.</div>',
        unsafe_allow_html=True,
    )

    filter_top = st.columns(3, gap="medium")
    selected_split = filter_top[0].selectbox("Split", ["all", "train", "val", "test"], index=3)
    selected_true_label = filter_top[1].selectbox("True label", ["all", *LABELS], index=0)
    selected_model = filter_top[2].selectbox(
        "Model focus",
        list(MODEL_META.keys()),
        format_func=lambda key: MODEL_META[key]["label"],
        index=list(MODEL_META.keys()).index(global_model),
        key="gallery_model_focus",
    )
    filter_bottom = st.columns(3, gap="medium")
    lot_query = filter_bottom[0].text_input("Lot contains", value=st.session_state.get("selected_lot", ""))
    selected_status = filter_bottom[1].selectbox(
        "Status",
        ["all", "correct", "incorrect", "hard_case", "model_disagreement"],
        index=0,
    )
    selected_sort = filter_bottom[2].selectbox(
        "Sort",
        ["highest confidence", "lowest confidence", "largest defect density", "sample id"],
        index=0,
    )

    filtered = manifest.copy()
    if selected_split != "all":
        filtered = filtered[filtered["split"] == selected_split]
    if selected_true_label != "all":
        filtered = filtered[filtered["true_label"] == selected_true_label]
    if lot_query.strip():
        filtered = filtered[filtered["lotName"].str.contains(lot_query.strip(), case=False, na=False)]

    if selected_status == "correct":
        filtered = filtered[filtered[f"{selected_model}_correct"]]
    elif selected_status == "incorrect":
        filtered = filtered[~filtered[f"{selected_model}_correct"]]
    elif selected_status == "hard_case":
        filtered = filtered[filtered["hard_case"]]
    elif selected_status == "model_disagreement":
        filtered = filtered[filtered["model_disagreement"]]

    if selected_sort == "highest confidence":
        filtered = filtered.sort_values(f"{selected_model}_confidence", ascending=False)
    elif selected_sort == "lowest confidence":
        filtered = filtered.sort_values(f"{selected_model}_confidence", ascending=True)
    elif selected_sort == "largest defect density":
        filtered = filtered.sort_values("defect_density", ascending=False)
    else:
        filtered = filtered.sort_values("sample_id")

    if len(filtered) == 0:
        st.warning("No wafers matched the current filter.")
        return

    info_columns = st.columns(3)
    info_columns[0].markdown(
        metric_card("Matching wafers", f"{len(filtered):,}", "Current gallery result set", accent="#2563EB"),
        unsafe_allow_html=True,
    )
    mean_confidence = float(filtered[f"{selected_model}_confidence"].mean()) if len(filtered) else 0.0
    info_columns[1].markdown(
        metric_card("Mean confidence", f"{mean_confidence:.3f}", f"{MODEL_META[selected_model]['label']} on the filtered set", accent=MODEL_META[selected_model]["color"]),
        unsafe_allow_html=True,
    )
    disagreement_rate = float(filtered["model_disagreement"].mean()) if len(filtered) else 0.0
    info_columns[2].markdown(
        metric_card("Disagreement rate", f"{disagreement_rate:.3f}", "Fraction of wafers where models disagree", accent="#C026D3"),
        unsafe_allow_html=True,
    )

    if selected_true_label != "all":
        st.info(class_descriptions[selected_true_label])

    page_size = 9
    max_page = max(1, (len(filtered) - 1) // page_size + 1)
    if int(st.session_state.get("gallery_page_number", 1)) > max_page:
        st.session_state["gallery_page_number"] = 1
    page_controls = st.columns([0.24, 0.28, 1], gap="medium")
    page_number = page_controls[0].number_input("Page", min_value=1, max_value=max_page, step=1, key="gallery_page_number")
    page_controls[1].markdown(
        f"<div style='margin-top:2.1rem;color:#486581;font-weight:700;'>of {max_page}</div>",
        unsafe_allow_html=True,
    )
    page_slice = filtered.iloc[(page_number - 1) * page_size : page_number * page_size]

    grid_columns = st.columns(3, gap="large")
    for position, (_, row) in enumerate(page_slice.iterrows()):
        with grid_columns[position % 3]:
            render_sample_card(row, images[int(row["array_index"])], key_prefix="gallery")


def spotlight_page(data: dict[str, object]) -> None:
    manifest = data["manifest"]
    images = data["images"]
    features = data["features"]
    feature_index = data["feature_index"]
    probabilities = data["probabilities"]
    sample_lookup = data["sample_id_to_index"]
    class_descriptions = data["class_descriptions"]
    selected_model = get_selected_model_key()

    hero_samples = data["presentation_cases"].get("hero_samples", [])
    default_sample = hero_samples[0] if hero_samples else manifest["sample_id"].iloc[0]
    selected_sample_id = st.session_state.get("selected_sample_id", default_sample)
    selected_lot = st.session_state.get("selected_lot", "")
    if selected_sample_id not in sample_lookup:
        selected_sample_id = default_sample

    st.markdown('<div class="section-title">Wafer Spotlight</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Select a wafer, inspect the four-channel view, compare model predictions, and check the local explanation cues.</div>',
        unsafe_allow_html=True,
    )

    selector_columns = st.columns([1, 1, 1.35], gap="medium")
    split_filter = selector_columns[0].selectbox("Split filter", ["all", "train", "val", "test"], index=3)
    lot_candidates = manifest["lotName"].drop_duplicates().tolist()
    lot_options = [""] + lot_candidates
    lot_index = lot_options.index(selected_lot) if selected_lot in lot_options else 0
    chosen_lot = selector_columns[1].selectbox("Lot filter", lot_options, index=lot_index)

    filtered = manifest.copy()
    if split_filter != "all":
        filtered = filtered[filtered["split"] == split_filter]
    if chosen_lot:
        filtered = filtered[filtered["lotName"] == chosen_lot]
        st.session_state["selected_lot"] = chosen_lot

    sample_options = filtered["sample_id"].tolist() if len(filtered) else manifest["sample_id"].tolist()
    sample_index = sample_options.index(selected_sample_id) if selected_sample_id in sample_options else 0
    selected_sample_id = selector_columns[2].selectbox("Sample", sample_options, index=sample_index)

    st.session_state["selected_sample_id"] = selected_sample_id
    selected_index = sample_lookup[selected_sample_id]
    row = manifest.iloc[selected_index]
    st.session_state["selected_lot"] = row["lotName"]

    left, right = st.columns([1.0, 1.0], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Wafer view</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-copy">This page now keeps only the overlay image so the pattern reads immediately during a presentation.</div>',
                unsafe_allow_html=True,
            )
            show_image(st, render_overlay_image(images[selected_index], size=560), fill=True)

    with right:
        with st.container(border=True):
            st.markdown('<span class="spotlight-tag">Selected wafer</span>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="hero-card">
                  <div class="hero-title" style="font-size:2.05rem;">{row['sample_id']}</div>
                  <p class="hero-subtitle">{class_descriptions[row['true_label']]}</p>
                  <div class="badge-row">
                    <span class="badge accent-badge">True label: {row['true_label']}</span>
                    <span class="badge soft-badge">{MODEL_SHORT_LABELS[selected_model]}: {row[f'{selected_model}_pred']}</span>
                    <span class="badge">Lot {row['lotName']}</span>
                    <span class="badge">Split {row['split']}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        render_model_summary(row)

        with st.container(border=True):
            model_choice = st.selectbox(
                "Probability panel",
                list(MODEL_META.keys()),
                format_func=lambda key: MODEL_META[key]["label"],
                index=list(MODEL_META.keys()).index(selected_model),
                key="spotlight_probability_model",
            )
            st.markdown(
                '<div class="section-copy">Only the top class probabilities are shown so the confidence message stays legible.</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                probability_chart(probabilities[model_choice][selected_index], color=MODEL_META[model_choice]["color"]),
                use_container_width=True,
            )

    insight_left, insight_right = st.columns([0.95, 1.05], gap="large")
    with insight_left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Why the model leans this way</div>', unsafe_allow_html=True)
            explanation = build_case_explanation(str(row[f"{model_choice}_pred"]), row, feature_index, features[selected_index])
            st.markdown('<div class="story-box">', unsafe_allow_html=True)
            for reason in explanation:
                st.write(f"- {reason}")
            st.markdown("</div>", unsafe_allow_html=True)

    with insight_right:
        with st.container(border=True):
            st.markdown('<div class="section-title">Key measurement snapshot</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-copy">A short table is easier to present than several extra explanation images.</div>',
                unsafe_allow_html=True,
            )
            feature_snapshot = pd.DataFrame(
                [
                    {"Signal": "Defect density", "Value": f"{row['defect_density']:.3f}", "Meaning": "Share of valid wafer area marked defective"},
                    {"Signal": "Defect coverage", "Value": f"{features[selected_index][feature_index['defect_ratio']]:.3f}", "Meaning": "How broad the defect area is"},
                    {"Signal": "Center distance", "Value": f"{features[selected_index][feature_index['radial_mean']]:.3f}", "Meaning": "Lower values indicate a more central pattern"},
                    {"Signal": "Edge distance", "Value": f"{features[selected_index][feature_index['edge_distance_mean']]:.3f}", "Meaning": "Lower values indicate a boundary-hugging pattern"},
                    {"Signal": "Line-like strength", "Value": f"{features[selected_index][feature_index['largest_component_anisotropy']]:.3f}", "Meaning": "Higher values suggest a directional or scratch-like shape"},
                ]
            )
            st.dataframe(feature_snapshot, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">Same lot neighbors</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Nearby wafers from the same lot help show whether the selected wafer is isolated or part of a repeated pattern.</div>',
        unsafe_allow_html=True,
    )
    lot_frame = manifest[manifest["lotName"] == row["lotName"]].sort_values("waferIndex")
    lot_frame = lot_frame[lot_frame["sample_id"] != row["sample_id"]].head(3)
    columns = st.columns(3, gap="large")
    for column, (_, lot_row) in zip(columns, lot_frame.iterrows(), strict=False):
        with column:
            render_sample_card(lot_row, images[int(lot_row["array_index"])], key_prefix="same_lot")


def lot_page(data: dict[str, object]) -> None:
    manifest = data["manifest"]
    images = data["images"]
    lot_summary = data["lot_summary"]
    selected_model = get_selected_model_key()

    st.markdown('<div class="section-title">Lot Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Move from a single wafer to the lot level. Inspect consistency, disagreement, confidence trends, and representative wafers inside one manufacturing group.</div>',
        unsafe_allow_html=True,
    )

    control_columns = st.columns([1, 1, 1.2], gap="medium")
    split_choice = control_columns[0].selectbox("Split", ["all", "train", "val", "test"], index=3)
    sort_choice = control_columns[1].selectbox(
        "Sort lots by",
        ["highest error rate", "largest lot", "highest disagreement", "highest confidence"],
        index=0,
    )
    current_lot = st.session_state.get("selected_lot", "")

    lot_frame = lot_summary.copy()
    if split_choice != "all":
        lot_frame = lot_frame[lot_frame["split"] == split_choice]

    if sort_choice == "highest error rate":
        lot_frame = lot_frame.sort_values(["hybrid_accuracy", "wafer_count"], ascending=[True, False])
    elif sort_choice == "largest lot":
        lot_frame = lot_frame.sort_values(["wafer_count", "hybrid_accuracy"], ascending=[False, False])
    elif sort_choice == "highest disagreement":
        lot_frame = lot_frame.sort_values(["disagreement_rate", "wafer_count"], ascending=[False, False])
    else:
        lot_frame = lot_frame.sort_values(["hybrid_mean_confidence", "wafer_count"], ascending=[False, False])

    lot_options = lot_frame["lotName"].astype(str).tolist()
    if not lot_options:
        st.warning("No lots matched the current filter.")
        return

    default_index = lot_options.index(current_lot) if current_lot in lot_options else 0
    selected_lot = control_columns[2].selectbox("Lot", lot_options, index=default_index)
    st.session_state["selected_lot"] = selected_lot

    selected_lot_row = lot_frame[lot_frame["lotName"] == selected_lot].iloc[0]
    selected_wafers = manifest[manifest["lotName"] == selected_lot].sort_values("waferIndex")
    selected_accuracy = float(selected_wafers[f"{selected_model}_correct"].mean())
    selected_confidence = float(selected_wafers[f"{selected_model}_confidence"].mean())

    metric_columns = st.columns(5)
    metric_columns[0].markdown(
        metric_card("Wafers in lot", f"{int(selected_lot_row['wafer_count'])}", "Saved wafers inside the selected lot", accent="#2563EB"),
        unsafe_allow_html=True,
    )
    metric_columns[1].markdown(
        metric_card(f"{MODEL_META[selected_model]['label']} accuracy", f"{selected_accuracy:.3f}", "Accuracy within this lot", accent=MODEL_META[selected_model]["color"]),
        unsafe_allow_html=True,
    )
    metric_columns[2].markdown(
        metric_card("Mean confidence", f"{selected_confidence:.3f}", f"Average {MODEL_META[selected_model]['label']} confidence", accent="#0F8B8D"),
        unsafe_allow_html=True,
    )
    metric_columns[3].markdown(
        metric_card("Disagreement rate", f"{selected_lot_row['disagreement_rate']:.3f}", "How often models disagree", accent="#C026D3"),
        unsafe_allow_html=True,
    )
    metric_columns[4].markdown(
        metric_card("Dominant label", str(selected_lot_row["dominant_true_label"]), f"{selected_lot_row['dominant_true_share']:.0%} of wafers in this lot"),
        unsafe_allow_html=True,
    )

    story_left, story_right = st.columns([0.92, 1.08], gap="large")
    with story_left:
        st.markdown('<div class="section-title">Lot narrative</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="story-box">
              <strong>{selected_lot}</strong><br/><br/>
              {build_lot_story(
                  accuracy=selected_accuracy,
                  disagreement_rate=float(selected_lot_row['disagreement_rate']),
                  unique_true_labels=int(selected_lot_row['unique_true_labels']),
              )}
            </div>
            """,
            unsafe_allow_html=True,
        )
        label_counts = selected_wafers["true_label"].value_counts().reindex(LABELS).fillna(0)
        label_chart = px.bar(
            x=label_counts.index,
            y=label_counts.values,
            color=label_counts.index,
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        label_chart.update_layout(
            height=320,
            margin=dict(l=12, r=12, t=10, b=12),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            xaxis_title="True label",
            yaxis_title="Wafer count",
        )
        st.plotly_chart(label_chart, use_container_width=True)

    with story_right:
        st.markdown('<div class="section-title">Model behavior inside this lot</div>', unsafe_allow_html=True)
        st.plotly_chart(lot_model_chart(selected_wafers), use_container_width=True)
        timeline_model = st.selectbox(
            "Confidence timeline model",
            list(MODEL_META.keys()),
            format_func=lambda key: MODEL_META[key]["label"],
            index=list(MODEL_META.keys()).index(selected_model),
            key="lot_timeline_model",
        )
        st.plotly_chart(lot_timeline_chart(selected_wafers, timeline_model), use_container_width=True)
        st.plotly_chart(lot_density_chart(selected_wafers, timeline_model), use_container_width=True)

    st.markdown('<div class="section-title">Representative wafers in this lot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Browse the lot as a small visual strip and jump into any wafer case with one click.</div>',
        unsafe_allow_html=True,
    )
    gallery_columns = st.columns(3, gap="large")
    for position, (_, row) in enumerate(selected_wafers.head(9).iterrows()):
        with gallery_columns[position % 3]:
            render_sample_card(row, images[int(row["array_index"])], key_prefix="lot")


def comparison_page(data: dict[str, object]) -> None:
    experiment_results = data["experiment_results"]
    feature_importances = data["feature_importances"]
    feature_names = data["feature_names"]
    selected_model = get_selected_model_key()
    st.markdown('<div class="section-title">Model Lab</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Compare the four benchmark models through headline scores, class recall, and confusion structure.</div>',
        unsafe_allow_html=True,
    )

    test_rows = experiment_results[experiment_results["split"] == "test"].reset_index(drop=True)
    columns = st.columns(4)
    for column, (_, row) in zip(columns, test_rows.iterrows(), strict=False):
        accent = "#FF6B35" if row["model"] == "HybridRandomForestOOF" else "#102A43"
        column.markdown(
            metric_card(
                row["model"],
                f"{row['macro_f1']:.3f}",
                f"Accuracy {row['accuracy']:.3f}",
                accent=accent,
            ),
            unsafe_allow_html=True,
        )

    top_left, top_right = st.columns([1.0, 1.0], gap="large")
    with top_left:
        st.markdown('<div class="section-title">Score comparison</div>', unsafe_allow_html=True)
        st.plotly_chart(model_bar_chart(experiment_results), use_container_width=True)

    with top_right:
        st.markdown('<div class="section-title">Recall heatmap</div>', unsafe_allow_html=True)
        recall_columns = [
            "recall_Center",
            "recall_Donut",
            "recall_Edge-Loc",
            "recall_Edge-Ring",
            "recall_Loc",
            "recall_Random",
            "recall_Scratch",
            "recall_Near-full",
        ]
        recall_frame = (
            test_rows[["model", *recall_columns]]
            .set_index("model")
            .rename(columns={column: column.replace("recall_", "") for column in recall_columns})
        )
        heatmap = px.imshow(
            recall_frame,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="Blues",
            zmin=0.0,
            zmax=1.0,
        )
        heatmap.update_layout(height=380, margin=dict(l=12, r=12, t=10, b=12))
        st.plotly_chart(heatmap, use_container_width=True)

    lower_left, lower_right = st.columns([1.08, 0.92], gap="large")
    with lower_left:
        st.markdown('<div class="section-title">Confusion matrix</div>', unsafe_allow_html=True)
        confusion_model = st.selectbox(
            "Model",
            list(MODEL_META.keys()),
            format_func=lambda key: MODEL_META[key]["label"],
            index=list(MODEL_META.keys()).index(selected_model),
            key="comparison_confusion_model",
        )
        confusion_frame = pd.read_csv(REPORTS_DIR / f"confusion_matrix_{confusion_model}_test.csv", index_col=0)
        confusion_figure = px.imshow(
            confusion_frame,
            text_auto=True,
            color_continuous_scale="Blues",
            aspect="auto",
        )
        confusion_figure.update_layout(height=520, margin=dict(l=12, r=12, t=12, b=12))
        st.plotly_chart(confusion_figure, use_container_width=True)

    with lower_right:
        st.markdown('<div class="section-title">Largest confusion pairs</div>', unsafe_allow_html=True)
        pairs = top_confusion_pairs(confusion_frame, top_k=6)
        st.dataframe(pairs, use_container_width=True, hide_index=True)

        hybrid_row = test_rows[test_rows["model"] == "HybridRandomForestOOF"].iloc[0]
        rf_row = test_rows[test_rows["model"] == "RandomForest"].iloc[0]
        scratch_gain = hybrid_row["recall_Scratch"] - rf_row["recall_Scratch"]
        loc_gain = hybrid_row["recall_Loc"] - rf_row["recall_Loc"]
        edge_loc_gain = hybrid_row["recall_Edge-Loc"] - rf_row["recall_Edge-Loc"]
        st.markdown(
            f"""
            <div class="story-box">
              <strong>What improved in the final hybrid model</strong><br/><br/>
              Scratch recall improved by {scratch_gain:+.3f}.<br/>
              Loc recall improved by {loc_gain:+.3f}.<br/>
              Edge-Loc recall improved by {edge_loc_gain:+.3f}.<br/><br/>
              The main tradeoff is that the CNN alone remains weaker overall, even though it helps the hybrid model on hard visual patterns.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Model internals</div>', unsafe_allow_html=True)
    internals_left, internals_right = st.columns([1.0, 1.0], gap="large")
    with internals_left:
        st.markdown(
            f"""
            <div class="story-box">
              <strong>{MODEL_META[selected_model]['label']}</strong><br/><br/>
              {MODEL_STORIES[selected_model]}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.html(pipeline_story_markup(selected_model, len(feature_names)))
        if selected_model in feature_importances:
            st.plotly_chart(
                feature_importance_chart(feature_importances[selected_model], MODEL_META[selected_model]["color"]),
                use_container_width=True,
            )
        else:
            st.plotly_chart(cnn_architecture_chart(), use_container_width=True)

    with internals_right:
        if selected_model in feature_importances:
            top_frame = feature_importances[selected_model].sort_values("importance", ascending=False).head(10).copy()
            top_frame["importance"] = top_frame["importance"].map(lambda value: f"{value:.3f}")
            st.dataframe(top_frame, use_container_width=True, hide_index=True)
        else:
            cnn_stage_frame = pd.DataFrame(cnn_stage_rows())
            st.dataframe(cnn_stage_frame, use_container_width=True, hide_index=True)


def pipeline_page(data: dict[str, object]) -> None:
    manifest = data["manifest"]
    images = data["images"]
    features = data["features"]
    feature_index = data["feature_index"]
    feature_names = data["feature_names"]
    feature_z = data["feature_z"]
    experiment_results = data["experiment_results"]
    feature_importances = data["feature_importances"]
    sample_lookup = data["sample_id_to_index"]
    selected_model = get_selected_model_key()

    default_sample = st.session_state.get("selected_sample_id", manifest["sample_id"].iloc[0])
    if default_sample not in sample_lookup:
        default_sample = manifest["sample_id"].iloc[0]

    selected_results = selected_model_results_row(experiment_results, selected_model)

    st.markdown('<div class="section-title">Pipeline Studio</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-copy">See how the raw wafer map becomes model-ready data for <strong>{MODEL_META[selected_model]["label"]}</strong>. This page now changes with the current model lens, so the pipeline reflects the actual branch structure behind the selected model.</div>',
        unsafe_allow_html=True,
    )

    sample_options = manifest["sample_id"].tolist()
    selected_sample_id = st.selectbox(
        "Sample for preprocessing walkthrough",
        sample_options,
        index=sample_options.index(default_sample),
    )
    st.session_state["selected_sample_id"] = selected_sample_id
    selected_index = sample_lookup[selected_sample_id]
    row = manifest.iloc[selected_index]
    vector = features[selected_index]
    feature_count = len(feature_names)

    metric_columns = st.columns(3, gap="large")
    metric_columns[0].markdown(
        metric_card("Selected lens", MODEL_META[selected_model]["label"], MODEL_STORIES[selected_model], accent=MODEL_META[selected_model]["color"]),
        unsafe_allow_html=True,
    )
    metric_columns[1].markdown(
        metric_card("Test accuracy", f"{selected_results['accuracy']:.3f}", f"Macro F1 {selected_results['macro_f1']:.3f} on the held-out test split", accent="#2563EB"),
        unsafe_allow_html=True,
    )
    sample_status = "Correct" if bool(row[f"{selected_model}_correct"]) else "Miss"
    metric_columns[2].markdown(
        metric_card("Current sample", str(row[f"{selected_model}_pred"]), f"Confidence {row[f'{selected_model}_confidence']:.3f} | {sample_status}", accent=MODEL_META[selected_model]["color"]),
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Model flow</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">The diagram below is now model-aware. Change the current model lens in the sidebar and this flow, the stage ledger, and the supporting panels update together.</div>',
        unsafe_allow_html=True,
    )
    st.html(pipeline_story_markup(selected_model, feature_count))

    stage_left, stage_right = st.columns([1.0, 1.0], gap="large")
    with stage_left:
        if selected_model in {"hybrid", "small_cnn"}:
            st.markdown('<div class="section-title">Tensor inputs</div>', unsafe_allow_html=True)
            channel_columns = st.columns(2)
            show_image(channel_columns[0], render_overlay_image(images[selected_index], size=300), caption="Overlay", fill=True)
            show_image(channel_columns[1], render_channel_image(images[selected_index][1], "grayscale", size=300), caption="Defect mask", fill=True)
            channel_columns = st.columns(2)
            show_image(channel_columns[0], render_channel_image(images[selected_index][2], "edge", size=300), caption="Edge distance", fill=True)
            show_image(channel_columns[1], render_channel_image(images[selected_index][3], "center", size=300), caption="Center distance", fill=True)
        else:
            st.markdown('<div class="section-title">Raw wafer input</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-copy">The tree ensemble lenses do not read the tensor branch directly. They rely on the engineered geometry summary extracted from this wafer.</div>',
                unsafe_allow_html=True,
            )
            show_image(st, render_overlay_image(images[selected_index], size=420), fill=True)

    with stage_right:
        if selected_model == "small_cnn":
            st.markdown('<div class="section-title">Tensor snapshot</div>', unsafe_allow_html=True)
            feature_snapshot = pd.DataFrame(
                [
                    {"Signal": "Tensor channels", "Value": "4", "Meaning": "Valid mask, defect mask, edge distance, center distance"},
                    {"Signal": "Spatial resolution", "Value": "64 x 64", "Meaning": "The CNN keeps the wafer in image-like form"},
                    {"Signal": "Valid pixels", "Value": f"{int(row['valid_pixels'])}", "Meaning": "Usable wafer cells"},
                    {"Signal": "Defect pixels", "Value": f"{int(row['defect_pixels'])}", "Meaning": "Marked defect cells"},
                    {"Signal": "Defect density", "Value": f"{row['defect_density']:.3f}", "Meaning": "The CNN still sees the same spatial defect footprint"},
                ]
            )
        elif selected_model == "hybrid":
            st.markdown('<div class="section-title">Fusion snapshot</div>', unsafe_allow_html=True)
            feature_snapshot = pd.DataFrame(
                [
                    {"Signal": "Handcrafted features", "Value": f"{feature_count}", "Meaning": "Geometry summary fed into the tree branch"},
                    {"Signal": "CNN class probabilities", "Value": "8", "Meaning": "Spatial branch output merged into the hybrid ensemble"},
                    {"Signal": "Defect density", "Value": f"{row['defect_density']:.3f}", "Meaning": "Global coverage signal shared across both branches"},
                    {"Signal": "Edge distance mean", "Value": f"{vector[feature_index['edge_distance_mean']]:.3f}", "Meaning": "Boundary proximity cue inside the tabular branch"},
                    {"Signal": "Line-like strength", "Value": f"{vector[feature_index['largest_component_anisotropy']]:.3f}", "Meaning": "A strong hybrid signal for scratch-like patterns"},
                ]
            )
        else:
            st.markdown('<div class="section-title">Feature engineering snapshot</div>', unsafe_allow_html=True)
            feature_snapshot = pd.DataFrame(
                [
                    {"Feature": "Valid pixels", "Value": f"{int(row['valid_pixels'])}", "Interpretation": "Usable wafer cells"},
                    {"Feature": "Defect pixels", "Value": f"{int(row['defect_pixels'])}", "Interpretation": "Marked defect cells"},
                    {"Feature": "Defect density", "Value": f"{row['defect_density']:.3f}", "Interpretation": "Defect share of the valid region"},
                    {"Feature": "Radial mean", "Value": f"{vector[feature_index['radial_mean']]:.3f}", "Interpretation": "How central the defect mass is"},
                    {"Feature": "Edge distance mean", "Value": f"{vector[feature_index['edge_distance_mean']]:.3f}", "Interpretation": "Average distance from the wafer edge"},
                    {"Feature": "Anisotropy", "Value": f"{vector[feature_index['largest_component_anisotropy']]:.3f}", "Interpretation": "Line-like strength of the largest defect component"},
                    {"Feature": "Skeleton fill", "Value": f"{vector[feature_index['skeleton_fill_ratio']]:.3f}", "Interpretation": "Density of the defect skeleton"},
                ]
            )
        st.dataframe(feature_snapshot, use_container_width=True, hide_index=True)

    bottom_left, bottom_right = st.columns([0.95, 1.05], gap="large")
    with bottom_left:
        st.markdown('<div class="section-title">Stage ledger</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(pipeline_stage_rows(selected_model, feature_count)), use_container_width=True, hide_index=True)

    with bottom_right:
        if selected_model in feature_importances:
            st.markdown(f'<div class="section-title">What drives {MODEL_SHORT_LABELS[selected_model]}</div>', unsafe_allow_html=True)
            st.plotly_chart(
                feature_importance_chart(feature_importances[selected_model], MODEL_META[selected_model]["color"]),
                use_container_width=True,
            )
        else:
            st.markdown('<div class="section-title">CNN architecture</div>', unsafe_allow_html=True)
            st.plotly_chart(cnn_architecture_chart(), use_container_width=True)

    st.markdown('<div class="section-title">Sample fingerprint</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">This chart stays sample-specific so you can compare the current wafer against the benchmark average, no matter which model lens is active.</div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        feature_profile_chart(feature_z, feature_index, selected_index),
        use_container_width=True,
    )


def presentation_page(data: dict[str, object]) -> None:
    manifest = data["manifest"]
    images = data["images"]
    features = data["features"]
    feature_index = data["feature_index"]
    sample_lookup = data["sample_id_to_index"]
    presentation_sequence = data["presentation_cases"]["presentation_sequence"]
    selected_model = get_selected_model_key()

    st.markdown('<div class="section-title">Presentation Mode</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">A curated path for live demos. Use the controls below and let the app walk through the story in a clean sequence.</div>',
        unsafe_allow_html=True,
    )

    if not presentation_sequence:
        st.warning("No curated presentation steps are available.")
        return

    current_step = st.session_state.get("presentation_step", 0)
    current_step = min(max(current_step, 0), len(presentation_sequence) - 1)
    st.session_state["presentation_step"] = current_step
    step = presentation_sequence[current_step]
    sample_id = step["sample_id"]
    selected_index = sample_lookup[sample_id]
    row = manifest.iloc[selected_index]
    story_points = build_presentation_points(step, row, feature_index, features[selected_index], selected_model)

    controls = st.columns([1, 1, 5, 1, 1])
    if controls[0].button("First"):
        st.session_state["presentation_step"] = 0
        st.rerun()
    if controls[1].button("Prev"):
        st.session_state["presentation_step"] = max(0, current_step - 1)
        st.rerun()
    controls[2].markdown(
        f"<div style='text-align:center;margin-top:0.55rem;color:#486581;'>Step {current_step + 1} / {len(presentation_sequence)}</div>",
        unsafe_allow_html=True,
    )
    if controls[3].button("Next"):
        st.session_state["presentation_step"] = min(len(presentation_sequence) - 1, current_step + 1)
        st.rerun()
    if controls[4].button("Last"):
        st.session_state["presentation_step"] = len(presentation_sequence) - 1
        st.rerun()

    st.html(presentation_progress_markup(presentation_sequence, current_step))

    left, right = st.columns([1.02, 0.98], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Current wafer</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-copy">Presentation Mode keeps the wafer image plain and centered so the pattern reads cleanly without extra visual effects.</div>',
                unsafe_allow_html=True,
            )
            show_image(st, render_overlay_image(images[selected_index], size=500), fill=True)
            st.markdown(
                f"""
                <div class="badge-row">
                  <span class="badge">Sample {row['sample_id']}</span>
                  <span class="badge">Lot {row['lotName']}</span>
                  <span class="badge">Split {row['split']}</span>
                  <span class="badge">Density {row['defect_density']:.3f}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with right:
        st.html(presentation_story_markup(step, row, story_points, selected_model))
        st.html(presentation_model_grid_markup(row, selected_model))
        action_columns = st.columns(2)
        if action_columns[0].button("Open spotlight"):
            queue_navigation("Wafer Spotlight", sample_id=str(row["sample_id"]), lot_name=str(row["lotName"]))
        if action_columns[1].button("Open lot"):
            queue_navigation("Lot Explorer", sample_id=str(row["sample_id"]), lot_name=str(row["lotName"]))


def main() -> None:
    data = load_data()
    hero_samples = data["presentation_cases"].get("hero_samples", [])
    default_sample = hero_samples[0] if hero_samples else data["manifest"]["sample_id"].iloc[0]
    st.session_state.setdefault("nav_page", "Overview")
    st.session_state.setdefault("nav_page_radio", st.session_state["nav_page"])
    st.session_state.setdefault("selected_sample_id", default_sample)
    st.session_state.setdefault("selected_lot", "")
    st.session_state.setdefault("selected_model_key", "hybrid")
    pending_page = st.session_state.pop("pending_nav_page", None)
    if pending_page in PAGES:
        st.session_state["nav_page"] = pending_page
        st.session_state["nav_page_radio"] = pending_page
    if st.session_state.get("nav_page") not in PAGES:
        st.session_state["nav_page"] = "Overview"
    if st.session_state.get("nav_page_radio") not in PAGES:
        st.session_state["nav_page_radio"] = st.session_state["nav_page"]

    page = st.sidebar.radio("Navigate", PAGES, key="nav_page_radio")
    st.session_state["nav_page"] = page
    selected_model = st.sidebar.selectbox(
        "Current model lens",
        list(MODEL_META.keys()),
        index=list(MODEL_META.keys()).index(get_selected_model_key()),
        format_func=lambda key: MODEL_META[key]["label"],
        key="selected_model_key",
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(MODEL_STORIES[selected_model])
    st.sidebar.caption("Python is the only prerequisite. The launcher installs app packages automatically on first run.")
    st.sidebar.caption("All views are powered by the saved benchmark artifacts already bundled with the app.")

    if page == "Overview":
        overview_page(data)
    elif page == "Wafer Gallery":
        gallery_page(data)
    elif page == "Wafer Spotlight":
        spotlight_page(data)
    elif page == "Lot Explorer":
        lot_page(data)
    elif page == "Model Lab":
        comparison_page(data)
    elif page == "Pipeline Studio":
        pipeline_page(data)
    else:
        presentation_page(data)


if __name__ == "__main__":
    main()
