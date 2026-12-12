"""NeuroVision AI | BraTS 2020 Clinical Neuro-Oncology & MRI Analytics Suite.
Run with:  python -m streamlit run app.py
"""
import json

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi
from scipy import stats

import analysis as an
import config
from utils_io import find_seg

# ------------------------------------------------------------------ Page Config
st.set_page_config(
    page_title="NeuroVision AI | BraTS 2020 Clinical Command Center",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ Cyber-Clinical Palette
BG_MAIN = "#030712"
BG_CARD = "#0B1120"
BG_ELEVATED = "#111C35"
BORDER_SUBTLE = "rgba(0, 240, 255, 0.22)"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"

CYAN = "#00F0FF"       # Neon Diagnostic Cyan
EMERALD = "#00F5A0"    # Bio-Emerald
VIOLET = "#A855F7"     # Electric Violet (NCR/NET)
BLUE = "#3B82F6"       # Clinical Cobalt (Edema)
ORANGE = "#FF8A00"     # Surgical Amber (LGG / Enhancing)
MAGENTA = "#FF2E93"    # Alert Magenta

GRADE_COLORS = {"HGG": CYAN, "LGG": ORANGE}
CLASS_RGB = {
    1: (0.66, 0.33, 0.97),   # NCR/NET (#A855F7)
    2: (0.23, 0.51, 0.96),   # Edema   (#3B82F6)
    4: (1.00, 0.54, 0.00),   # Enhancing (#FF8A00)
}
CLASS_HEX = {1: VIOLET, 2: BLUE, 4: ORANGE}
CLASS_NAMES = {1: "NCR/NET", 2: "Edema", 4: "Enhancing"}
MODS = list(config.MODALITIES)
MOD_INFO = {
    "flair": ("T2-FLAIR", "CSF Suppressed", "Highlights peritumoral edema & infiltrative margins around the core.", CYAN),
    "t1": ("T1-Weighted", "Anatomical Baseline", "Maps normal brain structure, ventricles, and cortical boundaries.", EMERALD),
    "t1ce": ("T1-Contrast (Gd)", "Active Core", "Gadolinium lights up blood-brain barrier breakdown & enhancing tumour.", ORANGE),
    "t2": ("T2-Weighted", "Fluid & Edema", "Brightens fluid-rich tissue to delineate whole-tumour extent.", VIOLET),
}
REGION_NAMES = {"ncr": "NCR/NET", "ed": "Edema", "et": "Enhancing", "nab": "Normal brain"}


def render_html(html_str: str):
    """Strip leading indentation so Streamlit Markdown never renders HTML as a code block."""
    cleaned = "\n".join(line.lstrip() for line in html_str.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# ------------------------------------------------------------------ Inline SVG Icons & Animated Figures
ICONS = {
    "users": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "activity": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "layers": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "target": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "shield": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "heart": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/></svg>',
    "cpu": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "zap": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
    "brain": '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#00F0FF" stroke-width="1.8"><path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96.44 2.5 2.5 0 0 1-2.96-3.08 3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 1.98-3A2.5 2.5 0 0 1 9.5 2Z"/><path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96.44 2.5 2.5 0 0 0 2.96-3.08 3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-1.98-3A2.5 2.5 0 0 0 14.5 2Z"/></svg>',
}

MINI_HUMAN_SVG = """
<svg width="38" height="42" viewBox="0 0 40 44" class="mini-human">
<circle cx="20" cy="8" r="5" fill="rgba(0,240,255,0.2)" stroke="#00F0FF" stroke-width="1.5"/>
<circle cx="21.5" cy="7.5" r="2" fill="#FF8A00" class="mini-tumor"/>
<path d="M12 16 Q20 13 28 16 L31 28 L27 29 L25 20 L24 40 L20 40 L20 28 L16 40 L12 40 L15 20 L13 29 L9 28 Z" fill="rgba(168,85,247,0.18)" stroke="#A855F7" stroke-width="1.3"/>
<line x1="20" y1="13" x2="20" y2="27" stroke="#00F5A0" stroke-width="1.4" stroke-dasharray="2 2"/>
</svg>
"""

MINI_BRAIN_SVG = """
<svg width="42" height="42" viewBox="0 0 120 120" class="mini-human">
<circle cx="60" cy="60" r="50" fill="rgba(0,240,255,0.06)" stroke="rgba(0,240,255,0.45)" stroke-width="2" stroke-dasharray="8 5" class="orbit-ring"/>
<path d="M58 28 C44 28 36 37 36 48 C29 51 28 60 32 67 C29 74 35 84 46 85 C49 91 54 93 58 91 Z" fill="rgba(0,240,255,0.16)" stroke="#00F0FF" stroke-width="2.5"/>
<path d="M62 28 C76 28 84 37 84 48 C91 51 92 60 88 67 C91 74 85 84 74 85 C71 91 66 93 62 91 Z" fill="rgba(168,85,247,0.16)" stroke="#A855F7" stroke-width="2.5"/>
<circle cx="74" cy="54" r="6" fill="#FF8A00" class="tumor-pulse"/>
</svg>
"""

BRAIN_SCANNER_SVG = """
<div class="scanner-box">
<svg viewBox="0 0 120 120" width="96" height="96" xmlns="http://www.w3.org/2000/svg">
<defs>
<linearGradient id="brainGrad" x1="0%" y1="0%" x2="100%" y2="100%">
<stop offset="0%" stop-color="#00F0FF" stop-opacity="0.98"/>
<stop offset="50%" stop-color="#A855F7" stop-opacity="0.92"/>
<stop offset="100%" stop-color="#00F5A0" stop-opacity="0.95"/>
</linearGradient>
<linearGradient id="beamGrad" x1="0%" y1="0%" x2="100%" y2="0%">
<stop offset="0%" stop-color="#00F0FF" stop-opacity="0"/>
<stop offset="50%" stop-color="#00F0FF" stop-opacity="0.95"/>
<stop offset="100%" stop-color="#00F0FF" stop-opacity="0"/>
</linearGradient>
</defs>
<circle cx="60" cy="60" r="54" fill="rgba(0,240,255,0.05)" stroke="rgba(0,240,255,0.35)" stroke-width="1.5" stroke-dasharray="7 4" class="orbit-ring"/>
<circle cx="60" cy="60" r="45" fill="none" stroke="rgba(168,85,247,0.3)" stroke-width="1" stroke-dasharray="3 5" class="orbit-ring-rev"/>
<path d="M58 26 C44 26 35 35 35 46 C28 49 26 58 30 65 C27 73 33 84 44 85 C47 92 54 94 58 92 Z" fill="rgba(0,240,255,0.12)" stroke="url(#brainGrad)" stroke-width="2.2"/>
<path d="M62 26 C76 26 85 35 85 46 C92 49 94 58 90 65 C93 73 87 84 76 85 C73 92 66 94 62 92 Z" fill="rgba(168,85,247,0.12)" stroke="url(#brainGrad)" stroke-width="2.2"/>
<circle cx="74" cy="54" r="7" fill="rgba(255,138,0,0.4)" stroke="#FF8A00" stroke-width="2" class="tumor-pulse"/>
<rect x="18" y="25" width="84" height="3.5" rx="1.75" fill="url(#beamGrad)" class="scan-beam"/>
</svg>
</div>
"""

# ------------------------------------------------------------------ Global CSS (::before, ::after, Hover, 3D Flip, Animations)
render_html(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

@keyframes fadeSlideUp {{
    from {{ opacity: 0; transform: translateY(18px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes pulseDot {{
    0%, 100% {{ transform: scale(1); box-shadow: 0 0 0 0 rgba(0, 245, 160, 0.75); }}
    50%      {{ transform: scale(1.25); box-shadow: 0 0 0 7px rgba(0, 245, 160, 0); }}
}}
@keyframes scanBeam {{
    0%   {{ transform: translateY(0px); opacity: 0.25; }}
    50%  {{ transform: translateY(66px); opacity: 1; }}
    100% {{ transform: translateY(0px); opacity: 0.25; }}
}}
@keyframes spinSlow {{
    from {{ transform: rotate(0deg); transform-origin: 60px 60px; }}
    to   {{ transform: rotate(360deg); transform-origin: 60px 60px; }}
}}
@keyframes spinRev {{
    from {{ transform: rotate(360deg); transform-origin: 60px 60px; }}
    to   {{ transform: rotate(0deg); transform-origin: 60px 60px; }}
}}
@keyframes tumorPulse {{
    0%, 100% {{ r: 6; opacity: 0.85; }}
    50%      {{ r: 10; opacity: 1; }}
}}
@keyframes miniPulse {{
    0%, 100% {{ opacity: 0.6; transform: scale(1); transform-origin: 21.5px 7.5px; }}
    50%      {{ opacity: 1; transform: scale(1.45); transform-origin: 21.5px 7.5px; }}
}}
@keyframes floatBrain {{
    0%, 100% {{ transform: translateY(0px); }}
    50%      {{ transform: translateY(-6px); }}
}}
@keyframes borderSweep {{
    0%   {{ background-position: 0% 50%; }}
    50%  {{ background-position: 100% 50%; }}
    100% {{ background-position: 0% 50%; }}
}}
@keyframes ecgDash {{
    to {{ stroke-dashoffset: -120; }}
}}

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: {TEXT_PRIMARY};
    scroll-behavior: smooth;
}}

.stApp {{
    background: radial-gradient(circle at 12% 8%, #0D1E42 0%, {BG_MAIN} 48%, #02040A 100%);
    color: {TEXT_PRIMARY};
}}

header[data-testid="stHeader"] {{
    background: rgba(3, 7, 18, 0.84);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid {BORDER_SUBTLE};
}}

section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #02050D 0%, #070F24 55%, #0B1530 100%);
    border-right: 1px solid {BORDER_SUBTLE};
}}
section[data-testid="stSidebar"] * {{ color: #E2E8F0; }}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stMultiSelect label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stRadio label {{
    color: #94A3B8 !important;
    font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
}}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
    background-color: rgba(0, 240, 255, 0.05);
    border-color: rgba(0, 240, 255, 0.24);
    color: #F8FAFC; border-radius: 10px;
}}

/* Hover Glow on Every Chart & Table Container */
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {{
    position: relative;
    border-radius: 16px;
    border: 1px solid rgba(0, 240, 255, 0.16);
    padding: 4px;
    background: rgba(11, 17, 32, 0.75);
    transition: transform 0.28s ease, box-shadow 0.28s ease, border-color 0.28s ease;
    animation: fadeSlideUp 0.55s ease-out;
}}
div[data-testid="stPlotlyChart"]:hover, div[data-testid="stDataFrame"]:hover {{
    transform: translateY(-4px);
    border-color: rgba(0, 240, 255, 0.55);
    box-shadow: 0 14px 34px -8px rgba(0, 240, 255, 0.22);
}}

/* Brand Box */
.brand-box {{
    position: relative; display: flex; align-items: center; gap: 12px; padding: 14px;
    background: linear-gradient(135deg, rgba(0, 240, 255, 0.10), rgba(168, 85, 247, 0.12));
    border: 1px solid rgba(0, 240, 255, 0.32); border-radius: 14px; margin-bottom: 14px;
    overflow: hidden; transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
.brand-box::before {{
    content: ""; position: absolute; top: 0; left: -100%; width: 60%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(0, 240, 255, 0.24), transparent);
    transition: left 0.6s ease;
}}
.brand-box:hover::before {{ left: 140%; }}
.brand-box:hover {{ transform: translateY(-2px); box-shadow: 0 8px 24px rgba(0, 240, 255, 0.24); }}
.brand-title {{ font-size: 1.06rem; font-weight: 800; color: #FFFFFF; margin: 0; }}
.brand-sub {{ font-size: 0.73rem; color: #94A3B8; margin: 0; }}

/* Hero Banner with ::before and ::after */
.hero-banner {{
    position: relative; overflow: hidden; display: flex; justify-content: space-between;
    align-items: center; gap: 20px;
    background: linear-gradient(125deg, #081126 0%, #0E1F47 50%, #072F3D 100%);
    animation: fadeSlideUp 0.45s ease-out; border-radius: 18px; padding: 24px 28px;
    margin-bottom: 22px; color: #FFFFFF;
    box-shadow: 0 20px 44px -12px rgba(0, 0, 0, 0.72);
    border: 1px solid rgba(0, 240, 255, 0.28);
    transition: border-color 0.3s ease, box-shadow 0.3s ease, transform 0.3s ease;
}}
.hero-banner::before {{
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3.5px;
    background: linear-gradient(90deg, {CYAN}, {VIOLET}, {MAGENTA}, {EMERALD}, {ORANGE}, {CYAN});
    background-size: 200% 200%; animation: borderSweep 4.5s linear infinite;
}}
.hero-banner::after {{
    content: ""; position: absolute; width: 280px; height: 280px; right: -60px; top: -90px;
    background: radial-gradient(circle, rgba(0, 240, 255, 0.18), transparent 70%);
    pointer-events: none;
}}
.hero-banner:hover {{
    transform: translateY(-2px);
    border-color: rgba(0, 240, 255, 0.65);
    box-shadow: 0 22px 48px -10px rgba(0, 240, 255, 0.28);
}}
.hero-left {{ flex: 1; z-index: 1; }}
.hero-top {{ display: flex; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }}
.hero-badge {{
    display: inline-flex; align-items: center; gap: 8px;
    background: rgba(0, 240, 255, 0.12); border: 1px solid rgba(0, 240, 255, 0.35);
    color: #CFFAFE; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em;
    text-transform: uppercase; padding: 5px 12px; border-radius: 999px;
}}
.live-dot {{
    width: 8px; height: 8px; border-radius: 50%; background: {EMERALD};
    display: inline-block; animation: pulseDot 1.8s infinite;
}}
.hero-title {{
    font-size: 1.88rem; font-weight: 800; margin: 0 0 6px 0; letter-spacing: -0.025em;
    background: linear-gradient(90deg, #FFFFFF 0%, {CYAN} 55%, {EMERALD} 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}}
.hero-sub {{ font-size: 0.94rem; color: #CBD5E1; margin: 0; line-height: 1.55; max-width: 780px; }}

/* Animated Section Flexbox Bar with Mini-Human + Mini-Brain + ::before / ::after + ECG Pulse */
.sec-bar {{
    position: relative; overflow: hidden; display: flex; align-items: center;
    justify-content: space-between; flex-wrap: wrap; gap: 12px;
    background: linear-gradient(90deg, rgba(11, 17, 32, 0.96) 0%, rgba(17, 28, 53, 0.92) 100%);
    border: 1px solid rgba(0, 240, 255, 0.24); border-radius: 14px;
    padding: 12px 18px; margin: 18px 0 14px 0;
    transition: transform 0.28s ease, border-color 0.28s ease, box-shadow 0.28s ease;
}}
.sec-bar::before {{
    content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
    background: linear-gradient(180deg, {CYAN}, {VIOLET}, {EMERALD});
}}
.sec-bar::after {{
    content: ""; position: absolute; top: 0; left: -100%; width: 55%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(0, 240, 255, 0.14), transparent);
    transition: left 0.7s ease;
}}
.sec-bar:hover::after {{ left: 150%; }}
.sec-bar:hover {{
    transform: translateX(5px) scale(1.005);
    border-color: rgba(0, 240, 255, 0.6);
    box-shadow: 0 10px 26px rgba(0, 240, 255, 0.16);
}}
.sec-left {{ display: flex; align-items: center; gap: 12px; }}
.sec-ico {{
    width: 38px; height: 38px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
    background: rgba(0, 240, 255, 0.12); color: {CYAN}; border: 1px solid rgba(0, 240, 255, 0.35);
    transition: transform 0.3s ease;
}}
.sec-bar:hover .sec-ico {{ transform: rotate(12deg) scale(1.12); }}
.sec-title {{ font-size: 1.05rem; font-weight: 700; color: #FFFFFF; margin: 0; }}
.sec-sub {{ font-size: 0.78rem; color: #94A3B8; margin: 0; }}
.sec-right {{ display: flex; align-items: center; gap: 12px; }}
.ecg-path {{ stroke: {EMERALD}; stroke-width: 2; fill: none; stroke-dasharray: 60; animation: ecgDash 2.2s linear infinite; }}
.mini-human {{ animation: floatBrain 3.2s ease-in-out infinite; }}
.mini-tumor {{ animation: miniPulse 1.6s ease-in-out infinite; }}

/* Animated Brain Scanner SVG */
.scanner-box {{ z-index: 1; animation: floatBrain 3.8s ease-in-out infinite; flex-shrink: 0; transition: transform 0.35s ease; }}
.scanner-box:hover {{ transform: scale(1.12) rotate(6deg); }}
.scan-beam {{ animation: scanBeam 2.6s ease-in-out infinite; }}
.orbit-ring {{ animation: spinSlow 20s linear infinite; }}
.orbit-ring-rev {{ animation: spinRev 14s linear infinite; }}
.tumor-pulse {{ animation: tumorPulse 2s ease-in-out infinite; }}

/* Flexbox KPI Grid with ::before sweep & ::after glow */
.kpi-grid {{ display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 22px; animation: fadeSlideUp 0.55s ease-out; }}
.kpi-card {{
    flex: 1 1 175px;
    background: linear-gradient(160deg, {BG_CARD} 0%, {BG_ELEVATED} 100%);
    border: 1px solid {BORDER_SUBTLE}; border-radius: 14px; padding: 16px 18px;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.38);
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease, border-color 0.28s ease;
    position: relative; overflow: hidden; cursor: pointer;
}}
.kpi-card::before {{
    content: ""; position: absolute; top: 0; left: -120%; width: 70%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.10), transparent);
    transform: skewX(-20deg); transition: left 0.65s ease;
}}
.kpi-card:hover::before {{ left: 150%; }}
.kpi-card::after {{
    content: ""; position: absolute; bottom: -24px; right: -24px; width: 80px; height: 80px; border-radius: 50%;
    background: radial-gradient(circle, rgba(0, 240, 255, 0.24), transparent 70%);
    opacity: 0; transition: opacity 0.3s ease;
}}
.kpi-card:hover::after {{ opacity: 1; }}
.kpi-card:hover {{
    transform: translateY(-7px) scale(1.03);
    box-shadow: 0 18px 36px -6px rgba(0, 240, 255, 0.32);
    border-color: rgba(0, 240, 255, 0.7);
}}
.kpi-accent {{ position: absolute; top: 0; left: 0; right: 0; height: 3.5px; }}
.kpi-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
.kpi-label {{ font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: {TEXT_MUTED}; }}
.kpi-icon {{ width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center; transition: transform 0.3s ease; }}
.kpi-card:hover .kpi-icon {{ transform: rotate(14deg) scale(1.18); }}
.kpi-value {{ font-size: 1.65rem; font-weight: 800; color: #FFFFFF; letter-spacing: -0.02em; line-height: 1.15; margin-bottom: 4px; }}
.kpi-sub {{ font-size: 0.78rem; font-weight: 500; color: #94A3B8; }}

/* Pipeline Stage Cards */
.pipe-grid {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 12px 0 22px 0; }}
.pipe-card {{
    flex: 1 1 200px; position: relative; overflow: hidden;
    background: linear-gradient(155deg, #0A1328, #122142);
    border: 1px solid rgba(0, 240, 255, 0.22); border-radius: 14px; padding: 14px 16px;
    transition: transform 0.28s ease, border-color 0.28s ease, box-shadow 0.28s ease;
}}
.pipe-card::before {{
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, {CYAN}, {VIOLET}, {EMERALD});
}}
.pipe-card:hover {{
    transform: translateY(-5px);
    border-color: rgba(0, 245, 160, 0.6);
    box-shadow: 0 12px 26px rgba(0, 245, 160, 0.18);
}}
.pipe-step {{ font-size: 0.7rem; font-weight: 800; color: {EMERALD}; text-transform: uppercase; letter-spacing: 0.06em; }}
.pipe-name {{ font-size: 1rem; font-weight: 700; color: #FFFFFF; margin: 4px 0; }}
.pipe-desc {{ font-size: 0.8rem; color: #94A3B8; line-height: 1.45; }}

/* 3D Flip Modality Cards */
.flip-grid {{ display: flex; flex-wrap: wrap; gap: 14px; margin: 12px 0 22px 0; }}
.flip-card {{ flex: 1 1 210px; background: transparent; height: 138px; perspective: 1000px; cursor: pointer; }}
.flip-inner {{ position: relative; width: 100%; height: 100%; transition: transform 0.65s cubic-bezier(0.22, 1, 0.36, 1); transform-style: preserve-3d; }}
.flip-card:hover .flip-inner {{ transform: rotateY(180deg); }}
.flip-front, .flip-back {{
    position: absolute; width: 100%; height: 100%; -webkit-backface-visibility: hidden; backface-visibility: hidden;
    border-radius: 14px; padding: 16px 18px; box-sizing: border-box; border: 1px solid {BORDER_SUBTLE};
    display: flex; flex-direction: column; justify-content: space-between;
}}
.flip-front {{ background: linear-gradient(150deg, #0B1328 0%, #132040 100%); box-shadow: 0 8px 20px rgba(0,0,0,0.35); }}
.flip-back {{ background: linear-gradient(150deg, #0F254A 0%, #093545 100%); border-color: rgba(0, 240, 255, 0.5); transform: rotateY(180deg); box-shadow: 0 12px 28px rgba(0, 240, 255, 0.24); }}
.flip-tag {{ display: inline-block; font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; padding: 3px 8px; border-radius: 999px; width: fit-content; }}
.flip-title {{ font-size: 1.15rem; font-weight: 800; color: #FFFFFF; margin: 4px 0 2px 0; }}
.flip-hint {{ font-size: 0.74rem; color: #94A3B8; }}
.flip-desc {{ font-size: 0.84rem; color: #E2E8F0; line-height: 1.45; }}

/* Native stMetric Dark Override */
div[data-testid="stMetric"] {{
    background: linear-gradient(160deg, {BG_CARD} 0%, {BG_ELEVATED} 100%);
    border: 1px solid {BORDER_SUBTLE}; border-top: 3px solid {CYAN};
    border-radius: 12px; padding: 14px 16px; transition: transform 0.2s ease, border-color 0.2s ease;
}}
div[data-testid="stMetric"]:hover {{ transform: translateY(-4px); border-color: rgba(0, 240, 255, 0.6); }}
div[data-testid="stMetricValue"] {{ color: #FFFFFF !important; font-weight: 800; }}
div[data-testid="stMetricLabel"] p {{ color: {TEXT_MUTED} !important; font-weight: 600; }}

/* Clinical Card */
.clinical-card {{
    position: relative;
    background: linear-gradient(145deg, rgba(11, 17, 32, 0.94), rgba(17, 28, 53, 0.90));
    border: 1px solid {BORDER_SUBTLE}; border-left: 4px solid {EMERALD};
    border-radius: 14px; padding: 18px 22px; margin: 14px 0;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.32); animation: fadeSlideUp 0.6s ease-out;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
.clinical-card:hover {{ transform: translateY(-3px); box-shadow: 0 14px 32px rgba(0, 245, 160, 0.18); }}
.clinical-card h4 {{ margin: 0 0 8px 0; color: #FFFFFF; font-size: 1rem; font-weight: 700; }}
.clinical-card p {{ margin: 0; color: #CBD5E1; font-size: 0.93rem; line-height: 1.65; }}

/* Legend Strip */
.legend-strip {{
    display: flex; gap: 18px; flex-wrap: wrap; background: rgba(11, 17, 32, 0.96); color: #E2E8F0;
    padding: 11px 18px; border-radius: 12px; margin-bottom: 12px; font-size: 0.85rem; font-weight: 600;
    align-items: center; border: 1px solid rgba(0, 240, 255, 0.24);
}}
.legend-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 7px; box-shadow: 0 0 10px currentColor; }}

/* Status Pills */
.status-pill {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; margin: 2px 4px 4px 0; }}
.status-ok {{ background: rgba(0, 245, 160, 0.14); color: #6EE7B7; border: 1px solid rgba(0, 245, 160, 0.35); }}
.status-miss {{ background: rgba(255, 138, 0, 0.14); color: #FCD34D; border: 1px solid rgba(255, 138, 0, 0.35); }}

button[data-baseweb="tab"] {{ font-weight: 600; font-size: 0.9rem; color: #94A3B8; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color: {CYAN} !important; }}
div.stDownloadButton > button {{
    background: linear-gradient(135deg, {BLUE}, {VIOLET}); color: #FFFFFF; border: none;
    border-radius: 10px; font-weight: 600; transition: transform 0.2s ease, box-shadow 0.2s ease;
}}
div.stDownloadButton > button:hover {{ transform: translateY(-2px); box-shadow: 0 8px 22px rgba(0, 240, 255, 0.38); }}
</style>
""")

LABELS = {
    "wt_ml": "Whole tumour (mL)", "tc_ml": "Tumour core (mL)", "ncr_ml": "NCR/NET (mL)",
    "ed_ml": "Edema (mL)", "et_ml": "Enhancing (mL)", "brain_ml": "Brain volume (mL)",
    "tumor_brain_pct": "Tumour / brain (%)", "tc_wt": "Core / whole", "ncr_wt": "NCR / whole",
    "ed_wt": "Edema / whole", "et_wt": "Enhancing / whole",
    "equiv_diameter_mm": "Equivalent diameter (mm)", "bbox_x_mm": "Bounding box x (mm)",
    "bbox_y_mm": "Bounding box y (mm)", "bbox_z_mm": "Bounding box z (mm)",
    "bbox_fill": "Box fill ratio", "surface_irregularity": "Surface irregularity",
    "n_cc": "Components (all)", "n_cc_big": "Components >= 0.5 mL", "largest_cc_frac": "Largest component share",
    "z_extent_slices": "Axial slices with tumour", "max_slice_area_mm2": "Largest slice area (mm²)",
    "cent_x_mm": "Centroid x (mm)", "cent_y_mm": "Centroid y (mm)", "cent_z_mm": "Centroid z (mm)",
    "x_offset_mm": "Midline offset x (mm)", "dist_from_center_mm": "Distance from brain centre (mm)",
    "t1ce_et_contrast": "T1ce contrast, enhancing vs normal", "flair_ed_contrast": "FLAIR contrast, edema vs normal",
    "t1ce_tc_std": "T1ce heterogeneity in core", "flair_wt_std": "FLAIR heterogeneity in tumour",
    "Age": "Age (years)", "Survival_days": "Survival (days)",
}


def lab(c):
    if c in LABELS:
        return LABELS[c]
    for m in MODS:
        for r, rn in REGION_NAMES.items():
            if c == f"{m}_{r}":
                return f"{m.upper()} mean z, {rn}"
        for s, sn in (("mean", "mean"), ("std", "std"), ("p99", "99th pct")):
            if c == f"raw_{m}_{s}":
                return f"{m.upper()} raw {sn}"
    return c


def hero(badge, title, subtitle, right_tag="BraTS 2020 · 1 mm³ Isotropic"):
    render_html(f"""
    <div class="hero-banner">
        <div class="hero-left">
            <div class="hero-top">
                <div class="hero-badge"><span class="live-dot"></span>{badge}</div>
                <div class="hero-badge" style="background:rgba(15,23,42,0.55);">{right_tag}</div>
            </div>
            <div class="hero-title">{title}</div>
            <p class="hero-sub">{subtitle}</p>
        </div>
        {BRAIN_SCANNER_SVG}
    </div>
    """)


def section_bar(icon_key, title, subtitle):
    ico = ICONS.get(icon_key, ICONS["activity"])
    render_html(f"""
    <div class="sec-bar">
        <div class="sec-left">
            <div class="sec-ico">{ico}</div>
            <div>
                <p class="sec-title">{title}</p>
                <p class="sec-sub">{subtitle}</p>
            </div>
        </div>
        <div class="sec-right">
            {MINI_BRAIN_SVG}
            {MINI_HUMAN_SVG}
            <svg width="86" height="24" viewBox="0 0 86 24">
                <polyline class="ecg-path" points="0,12 18,12 24,4 30,20 36,8 42,12 62,12 68,6 73,17 78,12 86,12"/>
            </svg>
        </div>
    </div>
    """)


def kpi_grid(cards):
    parts = ['<div class="kpi-grid">']
    for c in cards:
        color = c.get("color", CYAN)
        bg = c.get("bg", "rgba(0, 240, 255, 0.14)")
        icon_svg = ICONS.get(c.get("icon", "activity"), ICONS["activity"])
        parts.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-accent" style="background:{color};"></div>'
            f'<div class="kpi-head">'
            f'<span class="kpi-label">{c["label"]}</span>'
            f'<span class="kpi-icon" style="background:{bg};color:{color};">{icon_svg}</span>'
            f'</div>'
            f'<div class="kpi-value">{c["value"]}</div>'
            f'<div class="kpi-sub">{c.get("sub", "")}</div>'
            f'</div>'
        )
    parts.append("</div>")
    render_html("".join(parts))


def render_pipeline_cards():
    steps = [
        ("Stage 01 · Input", "4-Channel 3D MRI", "Co-registered FLAIR, T1, T1ce, and T2 volumes stacked at 1 mm³."),
        ("Stage 02 · Vision AI", "3D Attention U-Net", "Attention gates suppress healthy tissue and isolate tumour sub-regions."),
        ("Stage 03 · Metrics", "Dice Score & Voxels", "Evaluates WT, TC, and ET overlap and computes exact tumour volume (mL)."),
        ("Stage 04 · ML + NLP", "Prognosis & Report", "k-NN similarity matching + automated natural-language clinical summary."),
    ]
    parts = ['<div class="pipe-grid">']
    for stp, name, desc in steps:
        parts.append(
            f'<div class="pipe-card">'
            f'<div class="pipe-step">{stp}</div>'
            f'<div class="pipe-name">{name}</div>'
            f'<div class="pipe-desc">{desc}</div>'
            f'</div>'
        )
    parts.append("</div>")
    render_html("".join(parts))


def render_interactive_3d_brain_canvas(n_patients, hgg_n, lgg_n):
    html_code = f"""
    <div style="background:linear-gradient(135deg,#060D1E,#0D1B38);border:1px solid rgba(0,240,255,0.28);border-radius:16px;padding:14px 18px;display:flex;align-items:center;justify-content:space-between;gap:16px;font-family:Inter,sans-serif;color:#F8FAFC;box-shadow:0 14px 30px rgba(0,0,0,0.55);">
      <div style="flex:1;min-width:220px;">
        <div style="display:inline-flex;align-items:center;gap:6px;background:rgba(0,245,160,0.14);border:1px solid rgba(0,245,160,0.35);color:#00F5A0;font-size:11px;font-weight:700;padding:4px 10px;border-radius:999px;margin-bottom:8px;">
          <span style="width:7px;height:7px;border-radius:50%;background:#00F5A0;display:inline-block;"></span>
          LIVE 3D NEURAL TELEMETRY
        </div>
        <h3 style="margin:0 0 6px 0;font-size:18px;font-weight:800;color:#FFFFFF;">Interactive 3D Brain &amp; Head Hologram</h3>
        <p style="margin:0 0 12px 0;font-size:12.5px;color:#94A3B8;line-height:1.5;">
          Move your mouse across the 3D hologram to tilt &amp; inspect the cranial wireframe, cortical nodes, and active glioma focus.
        </p>
        <div style="display:flex;gap:10px;flex-wrap:wrap;font-size:11.5px;">
          <span style="background:rgba(0,240,255,0.12);border:1px solid rgba(0,240,255,0.3);padding:4px 9px;border-radius:8px;color:#00F0FF;"><b>{n_patients}</b> Scans</span>
          <span style="background:rgba(168,85,247,0.12);border:1px solid rgba(168,85,247,0.3);padding:4px 9px;border-radius:8px;color:#C084FC;"><b>{hgg_n}</b> HGG / <b>{lgg_n}</b> LGG</span>
          <span style="background:rgba(255,138,0,0.12);border:1px solid rgba(255,138,0,0.3);padding:4px 9px;border-radius:8px;color:#FF8A00;">4-Ch Attention U-Net Ready</span>
        </div>
      </div>
      <canvas id="brainCanvas" width="320" height="220" style="cursor:grab;border-radius:12px;background:radial-gradient(circle, rgba(0,240,255,0.08) 0%, rgba(3,7,18,0.85) 75%);border:1px solid rgba(0,240,255,0.18);"></canvas>
    </div>
    <script>
      const canvas = document.getElementById('brainCanvas');
      const ctx = canvas.getContext('2d');
      let mx = 0, my = 0, angle = 0;

      canvas.addEventListener('mousemove', (e) => {{
        const r = canvas.getBoundingClientRect();
        mx = ((e.clientX - r.left) / r.width - 0.5) * 1.4;
        my = ((e.clientY - r.top) / r.height - 0.5) * 1.1;
      }});
      canvas.addEventListener('mouseleave', () => {{ mx = 0; my = 0; }});

      const pts = [];
      for (let i = 0; i < 85; i++) {{
        const phi = Math.acos(1 - 2 * (i + 0.5) / 85);
        const theta = Math.PI * (1 + Math.sqrt(5)) * i;
        pts.push({{
          x: 56 * Math.sin(phi) * Math.cos(theta),
          y: 48 * Math.cos(phi) - 6,
          z: 62 * Math.sin(phi) * Math.sin(theta),
          tumor: (i % 19 === 0)
        }});
      }}
      const skull = [];
      for (let i = 0; i < 36; i++) {{
        const a = (i / 36) * Math.PI * 2;
        skull.push({{ x: 74 * Math.cos(a), y: 12 * Math.sin(a * 2) - 4, z: 78 * Math.sin(a) }});
      }}

      function proj(p, ax, ay) {{
        const cosY = Math.cos(ay), sinY = Math.sin(ay);
        const cosX = Math.cos(ax), sinX = Math.sin(ax);
        let x1 = p.x * cosY - p.z * sinY;
        let z1 = p.z * cosY + p.x * sinY;
        let y2 = p.y * cosX - z1 * sinX;
        let z2 = z1 * cosX + p.y * sinX;
        const scale = 230 / (230 + z2);
        return {{ x: 160 + x1 * scale, y: 112 + y2 * scale, z: z2, s: scale, tumor: p.tumor }};
      }}

      function draw() {{
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        angle += 0.015;
        const ay = angle + mx;
        const ax = 0.22 + my;

        ctx.beginPath();
        skull.forEach((p, idx) => {{
          const q = proj(p, ax, ay);
          if (idx === 0) ctx.moveTo(q.x, q.y);
          else ctx.lineTo(q.x, q.y);
        }});
        ctx.closePath();
        ctx.strokeStyle = 'rgba(0, 240, 255, 0.25)';
        ctx.lineWidth = 1.2;
        ctx.stroke();

        const projected = pts.map(p => proj(p, ax, ay));
        for (let i = 0; i < projected.length; i++) {{
          for (let j = i + 1; j < projected.length; j++) {{
            const dx = projected[i].x - projected[j].x;
            const dy = projected[i].y - projected[j].y;
            if (dx * dx + dy * dy < 900) {{
              ctx.beginPath();
              ctx.moveTo(projected[i].x, projected[i].y);
              ctx.lineTo(projected[j].x, projected[j].y);
              ctx.strokeStyle = (projected[i].tumor || projected[j].tumor)
                ? 'rgba(255, 138, 0, 0.32)' : 'rgba(0, 240, 255, 0.14)';
              ctx.lineWidth = 0.9;
              ctx.stroke();
            }}
          }}
        }}

        projected.sort((a, b) => b.z - a.z);
        const pulse = 1 + 0.35 * Math.sin(angle * 4);
        projected.forEach(q => {{
          ctx.beginPath();
          const rad = q.tumor ? 3.8 * pulse * q.s : 2.1 * q.s;
          ctx.arc(q.x, q.y, rad, 0, Math.PI * 2);
          ctx.fillStyle = q.tumor ? '#FF8A00' : (q.z < 0 ? '#00F0FF' : '#A855F7');
          ctx.fill();
        }});

        const scanY = 110 + 75 * Math.sin(angle * 1.4);
        const grad = ctx.createLinearGradient(20, scanY, 300, scanY);
        grad.addColorStop(0, 'rgba(0,245,160,0)');
        grad.addColorStop(0.5, 'rgba(0,245,160,0.7)');
        grad.addColorStop(1, 'rgba(0,245,160,0)');
        ctx.fillStyle = grad;
        ctx.fillRect(30, scanY, 260, 2);

        requestAnimationFrame(draw);
      }}
      draw();
    </script>
    """
    components.html(html_code, height=252)


def render_treatment_journey_canvas():
    html_code = """
    <div style="background:linear-gradient(135deg,#070E22,#121B3A);border:1px solid rgba(0,245,160,0.32);border-radius:16px;padding:14px 20px;display:flex;align-items:center;justify-content:space-between;gap:18px;font-family:Inter,sans-serif;color:#F8FAFC;box-shadow:0 14px 32px rgba(0,0,0,0.52);">
      <div style="flex:1;min-width:230px;">
        <div style="display:inline-flex;align-items:center;gap:6px;background:rgba(255,46,147,0.14);border:1px solid rgba(255,46,147,0.4);color:#FF7AB8;font-size:11px;font-weight:700;padding:4px 10px;border-radius:999px;margin-bottom:8px;">
          AI-GUIDED THERAPY &amp; RECOVERY
        </div>
        <h3 style="margin:0 0 6px 0;font-size:17.5px;font-weight:800;color:#FFFFFF;">Brain Lesion Localization → Targeted Treatment → Healing</h3>
        <p style="margin:0 0 10px 0;font-size:12.5px;color:#CBD5E1;line-height:1.5;">
          Watch the live simulation: Attention U-Net pinpoints the glioma core, targeted therapy beams reduce tumour volume, and healthy neural activity restores. <b>Hover over the patient</b> to boost therapy speed.
        </p>
        <div id="stageLabel" style="font-size:13px;font-weight:700;color:#00F0FF;">Stage 1: Detecting Glioma Lesion...</div>
      </div>
      <canvas id="treatCanvas" width="360" height="190" style="border-radius:12px;background:radial-gradient(circle, rgba(0,245,160,0.08) 0%, rgba(3,7,18,0.92) 78%);border:1px solid rgba(0,245,160,0.22);cursor:pointer;"></canvas>
    </div>
    <script>
      const tc = document.getElementById('treatCanvas');
      const tctx = tc.getContext('2d');
      const lbl = document.getElementById('stageLabel');
      let prog = 0, boost = false;

      tc.addEventListener('mouseenter', () => boost = true);
      tc.addEventListener('mouseleave', () => boost = false);

      function drawTreat() {
        tctx.clearRect(0, 0, tc.width, tc.height);
        prog = (prog + (boost ? 0.012 : 0.0045)) % 1.0;

        const cx = 180, cy = 92;
        tctx.beginPath();
        tctx.arc(cx, cy - 24, 34, 0, Math.PI * 2);
        tctx.fillStyle = 'rgba(0, 240, 255, 0.08)';
        tctx.fill();
        tctx.strokeStyle = 'rgba(0, 240, 255, 0.5)';
        tctx.lineWidth = 1.8;
        tctx.stroke();

        tctx.beginPath();
        tctx.moveTo(cx - 56, cy + 72);
        tctx.quadraticCurveTo(cx - 52, cy + 20, cx - 18, cy + 12);
        tctx.lineTo(cx + 18, cy + 12);
        tctx.quadraticCurveTo(cx + 52, cy + 20, cx + 56, cy + 72);
        tctx.strokeStyle = 'rgba(168, 85, 247, 0.45)';
        tctx.lineWidth = 1.8;
        tctx.stroke();

        tctx.beginPath();
        tctx.ellipse(cx, cy - 26, 24, 20, 0, 0, Math.PI * 2);
        tctx.fillStyle = 'rgba(59, 130, 246, 0.16)';
        tctx.fill();
        tctx.strokeStyle = '#38BDF8';
        tctx.lineWidth = 1.5;
        tctx.stroke();

        let tumorFrac = 1.0;
        if (prog < 0.25) {
          tumorFrac = 1.0;
          lbl.innerHTML = 'Stage 1: Active Glioma Detected (FLAIR + T1ce)';
          lbl.style.color = '#FF8A00';
        } else if (prog < 0.75) {
          tumorFrac = 1.0 - (prog - 0.25) / 0.50;
          lbl.innerHTML = 'Stage 2: AI-Guided Targeted Therapy Active...';
          lbl.style.color = '#00F0FF';
        } else {
          tumorFrac = 0.06;
          lbl.innerHTML = 'Stage 3: Tumour Reduced · Healthy Tissue Restored ✓';
          lbl.style.color = '#00F5A0';
        }

        if (prog >= 0.25 && prog < 0.75) {
          const tx = cx + 9, ty = cy - 30;
          [[40, 20], [320, 20], [40, 160], [320, 160]].forEach(([bx, by]) => {
            tctx.beginPath();
            tctx.moveTo(bx, by);
            tctx.lineTo(tx, ty);
            tctx.strokeStyle = 'rgba(0, 245, 160, 0.55)';
            tctx.lineWidth = 1.6;
            tctx.stroke();
          });
        }

        const tx = cx + 9, ty = cy - 30;
        if (tumorFrac > 0.08) {
          tctx.beginPath();
          tctx.arc(tx, ty, 13 * tumorFrac, 0, Math.PI * 2);
          tctx.fillStyle = 'rgba(255, 46, 147, 0.28)';
          tctx.fill();
          tctx.beginPath();
          tctx.arc(tx, ty, 7 * tumorFrac, 0, Math.PI * 2);
          tctx.fillStyle = '#FF8A00';
          tctx.fill();
        } else {
          tctx.beginPath();
          tctx.arc(tx, ty, 8, 0, Math.PI * 2);
          tctx.fillStyle = 'rgba(0, 245, 160, 0.5)';
          tctx.fill();
        }

        tctx.fillStyle = 'rgba(255,255,255,0.1)';
        tctx.fillRect(30, 174, 300, 5);
        tctx.fillStyle = prog < 0.25 ? '#FF8A00' : (prog < 0.75 ? '#00F0FF' : '#00F5A0');
        tctx.fillRect(30, 174, 300 * prog, 5);

        requestAnimationFrame(drawTreat);
      }
      drawTreat();
    </script>
    """
    components.html(html_code, height=224)


def render_human_anatomy_scanner():
    html_code = """
    <div style="background:linear-gradient(135deg,#070E20,#0D1B38);border:1px solid rgba(168,85,247,0.32);border-radius:16px;padding:16px 22px;display:flex;align-items:center;justify-content:space-between;gap:20px;font-family:Inter,sans-serif;color:#F8FAFC;box-shadow:0 14px 32px rgba(0,0,0,0.5);">
      <canvas id="bodyCanvas" width="260" height="240" style="border-radius:12px;background:radial-gradient(circle, rgba(168,85,247,0.12) 0%, rgba(3,7,18,0.92) 75%);border:1px solid rgba(168,85,247,0.28);cursor:crosshair;"></canvas>
      <div style="flex:1;min-width:240px;">
        <div style="display:inline-flex;align-items:center;gap:6px;background:rgba(168,85,247,0.16);border:1px solid rgba(168,85,247,0.4);color:#D8B4FE;font-size:11px;font-weight:700;padding:4px 10px;border-radius:999px;margin-bottom:8px;">
          ANATOMICAL NEURO-SCANNER
        </div>
        <h3 style="margin:0 0 8px 0;font-size:18px;font-weight:800;color:#FFFFFF;">Full-Body &amp; Cranial Neural Telemetry</h3>
        <p style="margin:0 0 12px 0;font-size:13px;color:#CBD5E1;line-height:1.55;">
          Live anatomical wireframe tracking central nervous system pathways (Brain → Spinal Cord) alongside real-time vital telemetry. Hover over the scanner to highlight cranial &amp; thoracic scan zones.
        </p>
        <div style="display:flex;gap:12px;flex-wrap:wrap;">
          <div style="background:rgba(0,240,255,0.08);border:1px solid rgba(0,240,255,0.28);border-radius:10px;padding:8px 12px;flex:1;min-width:110px;">
            <div style="font-size:10px;color:#94A3B8;font-weight:700;text-transform:uppercase;">Cranial Field</div>
            <div style="font-size:15px;font-weight:800;color:#00F0FF;">3.0 Tesla MRI</div>
          </div>
          <div style="background:rgba(0,245,160,0.08);border:1px solid rgba(0,245,160,0.28);border-radius:10px;padding:8px 12px;flex:1;min-width:110px;">
            <div style="font-size:10px;color:#94A3B8;font-weight:700;text-transform:uppercase;">Neural Sync</div>
            <div style="font-size:15px;font-weight:800;color:#00F5A0;">99.4% Co-Reg</div>
          </div>
          <div style="background:rgba(255,138,0,0.08);border:1px solid rgba(255,138,0,0.28);border-radius:10px;padding:8px 12px;flex:1;min-width:110px;">
            <div style="font-size:10px;color:#94A3B8;font-weight:700;text-transform:uppercase;">Target ROI</div>
            <div style="font-size:15px;font-weight:800;color:#FF8A00;">Glioma Core</div>
          </div>
        </div>
      </div>
    </div>
    <script>
      const bc = document.getElementById('bodyCanvas');
      const bctx = bc.getContext('2d');
      let t = 0, hoverY = -1;

      bc.addEventListener('mousemove', (e) => {{
        const r = bc.getBoundingClientRect();
        hoverY = e.clientY - r.top;
      }});
      bc.addEventListener('mouseleave', () => {{ hoverY = -1; }});

      const bodyOutline = [
        [130, 18], [144, 24], [148, 38], [142, 52], [148, 62],
        [178, 72], [192, 118], [184, 146], [174, 142], [166, 94],
        [156, 86], [154, 138], [160, 190], [154, 228], [140, 228],
        [136, 154], [130, 148], [124, 154], [120, 228], [106, 228],
        [100, 190], [106, 138], [104, 86], [94, 94], [86, 142],
        [76, 146], [68, 118], [82, 72], [112, 62], [118, 52],
        [112, 38], [116, 24]
      ];

      function drawBody() {{
        bctx.clearRect(0, 0, bc.width, bc.height);
        t += 0.035;

        bctx.strokeStyle = 'rgba(0, 240, 255, 0.06)';
        bctx.lineWidth = 1;
        for (let y = 20; y < 240; y += 24) {{
          bctx.beginPath(); bctx.moveTo(0, y); bctx.lineTo(260, y); bctx.stroke();
        }}

        bctx.beginPath();
        bodyOutline.forEach((p, idx) => {{
          if (idx === 0) bctx.moveTo(p[0], p[1]);
          else bctx.lineTo(p[0], p[1]);
        }});
        bctx.closePath();
        bctx.fillStyle = 'rgba(0, 240, 255, 0.07)';
        bctx.fill();
        bctx.strokeStyle = 'rgba(0, 240, 255, 0.55)';
        bctx.lineWidth = 1.6;
        bctx.stroke();

        bctx.beginPath();
        bctx.moveTo(130, 48);
        bctx.lineTo(130, 140);
        bctx.strokeStyle = '#A855F7';
        bctx.lineWidth = 2.2;
        bctx.stroke();

        const pulseY = 140 - ((t * 32) % 95);
        bctx.beginPath();
        bctx.arc(130, pulseY, 3.8, 0, Math.PI * 2);
        bctx.fillStyle = '#00F5A0';
        bctx.fill();

        const brainPulse = 1 + 0.18 * Math.sin(t * 2.5);
        bctx.beginPath();
        bctx.arc(130, 34, 11 * brainPulse, 0, Math.PI * 2);
        bctx.fillStyle = 'rgba(0, 240, 255, 0.28)';
        bctx.fill();
        bctx.beginPath();
        bctx.arc(135, 32, 3.5, 0, Math.PI * 2);
        bctx.fillStyle = '#FF8A00';
        bctx.fill();

        const heartBeat = 1 + 0.25 * Math.abs(Math.sin(t * 3));
        bctx.beginPath();
        bctx.arc(136, 88, 4.5 * heartBeat, 0, Math.PI * 2);
        bctx.fillStyle = 'rgba(255, 46, 147, 0.75)';
        bctx.fill();

        const sy = (hoverY >= 0) ? hoverY : (120 + 100 * Math.sin(t * 0.8));
        const g = bctx.createLinearGradient(30, sy, 230, sy);
        g.addColorStop(0, 'rgba(0, 245, 160, 0)');
        g.addColorStop(0.5, 'rgba(0, 245, 160, 0.9)');
        g.addColorStop(1, 'rgba(0, 245, 160, 0)');
        bctx.fillStyle = g;
        bctx.fillRect(30, sy - 1.5, 200, 3);

        requestAnimationFrame(drawBody);
      }}
      drawBody();
    </script>
    """
    components.html(html_code, height=275)


def render_modality_flip_cards():
    cards = ['<div class="flip-grid">']
    for m in MODS:
        title, tag, desc, col = MOD_INFO[m]
        cards.append(
            f'<div class="flip-card"><div class="flip-inner">'
            f'<div class="flip-front">'
            f'<span class="flip-tag" style="background:rgba(0,240,255,0.12);color:{col};border:1px solid {col};">{tag}</span>'
            f'<div><div class="flip-title">{title}</div>'
            f'<div class="flip-hint">Hover to flip clinical role ↻</div></div>'
            f'</div>'
            f'<div class="flip-back">'
            f'<span class="flip-tag" style="background:rgba(0,245,160,0.14);color:{EMERALD};border:1px solid {EMERALD};">{m.upper()} Channel</span>'
            f'<div class="flip-desc">{desc}</div>'
            f'</div>'
            f'</div></div>'
        )
    cards.append("</div>")
    render_html("".join(cards))


# ------------------------------------------------------------------ Dark Clinical Plotly Helper
def show(fig, key=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(11, 17, 32, 0.90)",
        plot_bgcolor="rgba(6, 11, 22, 0.72)",
        margin=dict(l=18, r=18, t=58, b=18),
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#E2E8F0"),
        title_font=dict(size=15.5, color="#FFFFFF", family="Inter, Segoe UI, sans-serif"),
        hoverlabel=dict(bgcolor="#030712", bordercolor=CYAN, font_size=12, font_color="#FFFFFF"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(gridcolor="rgba(0, 240, 255, 0.08)", zerolinecolor="rgba(148, 163, 184, 0.25)")
    fig.update_yaxes(gridcolor="rgba(0, 240, 255, 0.08)", zerolinecolor="rgba(148, 163, 184, 0.25)")
    for kw in (
        {"width": "stretch", "theme": None},
        {"use_container_width": True, "theme": None},
        {"use_container_width": True},
    ):
        try:
            st.plotly_chart(fig, key=key, **kw)
            return
        except TypeError:
            continue


def table(df, height=350):
    for kw in ({"width": "stretch"}, {"use_container_width": True}):
        try:
            st.dataframe(df, height=height, **kw)
            return
        except TypeError:
            continue


# ------------------------------------------------------------------ Data Loading & ML Backend
@st.cache_data
def load_all():
    eda = pd.read_csv(config.OUT_DIR / "eda" / "eda_stats.csv")
    sp = json.loads((config.OUT_DIR / "splits.json").read_text())
    id2split = {i: s for s, ids in sp["splits"].items() for i in ids}
    eda["split"] = eda["id"].map(id2split).fillna("unassigned")
    fpath = config.OUT_DIR / "features.csv"
    has = fpath.exists()
    if has:
        f = pd.read_csv(fpath, dtype={"labels": str})
        extra = [c for c in f.columns if c == "id" or c not in eda.columns]
        eda = eda.merge(f[extra], on="id", how="left")
    for new, old in (("ed_ml", "edema_ml"), ("et_ml", "enh_ml")):
        if new not in eda.columns:
            eda[new] = eda[old]
    if "tc_ml" not in eda.columns:
        eda["tc_ml"] = eda["ncr_ml"] + eda["et_ml"]
    return eda, has


@st.cache_data
def load_atlas():
    p = config.OUT_DIR / "atlas.npz"
    if not p.exists():
        return None
    a = np.load(p)
    return {k: a[k] for k in a.files}


@st.cache_data(max_entries=6, show_spinner="Loading MRI volume...")
def load_volume(case_id, modality):
    f = config.TRAIN_DIR / case_id / f"{case_id}_{modality}.nii"
    return np.asanyarray(nib.load(f).dataobj).astype(np.float32)


@st.cache_data(max_entries=6, show_spinner="Loading segmentation mask...")
def load_seg(case_id):
    return np.asanyarray(nib.load(find_seg(config.TRAIN_DIR / case_id)).dataobj).astype(np.uint8)


@st.cache_data(max_entries=4, show_spinner="Reconstructing 3D tumour surface...")
def surface_points(case_id, max_pts=2500):
    seg = load_seg(case_id)
    rng = np.random.default_rng(0)
    out = {}
    for lbl in (1, 2, 4):
        m = seg == lbl
        if not m.any():
            continue
        pts = np.argwhere(m & ~ndi.binary_erosion(m))
        if len(pts) > max_pts:
            pts = pts[rng.choice(len(pts), max_pts, replace=False)]
        out[lbl] = pts
    return out


@st.cache_data(show_spinner="Reading preprocessed crop metadata...")
def crop_stats():
    rows, total = [], 0
    prep_dir = config.OUT_DIR / "preprocessed"
    if not prep_dir.exists():
        return pd.DataFrame(), 0
    for p in sorted(prep_dir.glob("BraTS*.npz")):
        if ".tmp" in p.name:
            continue
        total += p.stat().st_size
        with np.load(p) as d:
            bb, sh = d["bbox"], d["shape"]
        size = (bb[:, 1] - bb[:, 0]).astype(int)
        rows.append({
            "id": p.stem,
            "crop_x": size[0],
            "crop_y": size[1],
            "crop_z": size[2],
            "kept_pct": 100.0 * np.prod(size) / np.prod(sh.astype(int)),
        })
    return pd.DataFrame(rows), total


@st.cache_data
def find_similar_patients(D, case_id, top_k=5):
    cand = [c for c in [
        "wt_ml", "ncr_wt", "ed_wt", "et_wt", "equiv_diameter_mm",
        "surface_irregularity", "t1ce_et_contrast", "flair_ed_contrast",
    ] if c in D.columns and D[c].notna().mean() > 0.85]
    if len(cand) < 3 or case_id not in D["id"].values:
        return pd.DataFrame()
    X, _ = an.prepare_matrix(D, cand)
    idx = int(D.index[D["id"] == case_id][0])
    dists = np.linalg.norm(X - X[idx], axis=1)
    order = np.argsort(dists)
    neighbors = [i for i in order if i != idx][:top_k]
    rows = []
    for i in neighbors:
        sim = 100.0 * np.exp(-dists[i] / max(len(cand), 1))
        r = D.iloc[i]
        rows.append({
            "Patient ID": r["id"],
            "Grade": r["Grade"],
            "Similarity": f"{sim:.1f}%",
            "Whole Tumour (mL)": round(float(r["wt_ml"]), 1),
            "Enhancing (mL)": round(float(r["et_ml"]), 1),
            "Survival (days)": int(r["Survival_days"]) if pd.notna(r["Survival_days"]) else "—",
        })
    return pd.DataFrame(rows)


def need(flag, what):
    if not flag:
        st.warning(f"This view requires **{what}**. Run `python {what}` first, then refresh.")
        st.stop()


# ------------------------------------------------------------------ MRI Drawing & Cine Helpers
def draw(ax, img2d, seg2d, mode, alpha, regions, vmin, vmax, title, xlim=None, ylim=None, cross=None):
    ax.imshow(img2d.T, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    if seg2d is not None and mode == "Fill":
        rgba = np.zeros(seg2d.shape + (4,), dtype=np.float32)
        for lbl in regions:
            m = seg2d == lbl
            rgba[m, :3] = CLASS_RGB[lbl]
            rgba[m, 3] = alpha
        ax.imshow(rgba.transpose(1, 0, 2), origin="lower")
    elif seg2d is not None and mode == "Outline":
        for lbl in regions:
            m = seg2d == lbl
            if m.any():
                ax.contour(m.T.astype(float), levels=[0.5], colors=[CLASS_RGB[lbl]], linewidths=1.6)
    if cross is not None:
        ax.axvline(cross[0], color="#FACC15", lw=0.8, alpha=0.75, ls="--")
        ax.axhline(cross[1], color="#FACC15", lw=0.8, alpha=0.75, ls="--")
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title, color="#F8FAFC", fontsize=10.5, fontweight="bold", pad=6)
    ax.axis("off")


def build_cine_figure(vol, seg, vmin, vmax, alpha, regions, n_frames=22):
    d = vol.shape[2]
    lo_z = min(12, max(d // 6, 0))
    hi_z = max(d - 1 - lo_z, lo_z + 1)
    z_idx = np.linspace(lo_z, hi_z, min(n_frames, d), dtype=int)
    frames, slider_steps = [], []
    first_rgb = None
    for zi in z_idx:
        sl = np.clip((vol[:, :, zi].T - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        rgb = np.stack([sl, sl, sl], axis=-1)
        s2 = seg[:, :, zi].T
        for lbl in regions:
            m = s2 == lbl
            if m.any():
                rgb[m] = (1.0 - alpha) * rgb[m] + alpha * np.array(CLASS_RGB[lbl])
        rgb_u8 = np.flipud((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        if first_rgb is None:
            first_rgb = rgb_u8
        frames.append(go.Frame(data=[go.Image(z=rgb_u8)], name=str(zi)))
        slider_steps.append({
            "args": [[str(zi)], {"frame": {"duration": 110, "redraw": True}, "mode": "immediate"}],
            "label": str(zi),
            "method": "animate",
        })

    return go.Figure(
        data=[go.Image(z=first_rgb)],
        frames=frames,
        layout=go.Layout(
            title="Animated Axial MRI Cine-Loop (Press Play)",
            height=540,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            updatemenus=[{
                "type": "buttons",
                "showactive": False,
                "x": 0.02, "y": 1.08,
                "buttons": [
                    {"label": "▶ Play Scan", "method": "animate",
                     "args": [None, {"frame": {"duration": 120, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}]},
                    {"label": "⏸ Pause", "method": "animate",
                     "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
                ],
            }],
            sliders=[{
                "active": 0,
                "steps": slider_steps,
                "currentvalue": {"prefix": "Axial Slice Z = ", "font": {"color": CYAN}},
                "pad": {"t": 20},
            }],
        ),
    )


def pick_case(D, key):
    st.subheader("Patient Selector")
    split_opts = sorted(D["split"].dropna().unique().tolist())
    split = st.multiselect("Split", split_opts, default=split_opts, key=f"{key}_s")
    grade_opts = sorted(D["Grade"].dropna().unique().tolist())
    grade = st.multiselect("Grade", grade_opts, default=grade_opts, key=f"{key}_g")
    pool = D[D.split.isin(split) & D.Grade.isin(grade)]
    if pool.empty:
        st.warning("No patients match the selected filters.")
        st.stop()
    return st.selectbox("Patient ID", pool["id"].tolist(), key=f"{key}_p")


def build_clinical_summary(row):
    grade_txt = "High-Grade Glioma (HGG)" if row.Grade == "HGG" else "Low-Grade Glioma (LGG)"
    wt, tc, et, ed, ncr = float(row.wt_ml), float(row.tc_ml), float(row.et_ml), float(row.ed_ml), float(row.ncr_ml)
    et_pct = (et / wt * 100.0) if wt > 0 else 0.0
    ed_pct = (ed / wt * 100.0) if wt > 0 else 0.0

    enh_html = (
        f"active contrast-enhancing core measures <b>{et:.1f} mL</b> ({et_pct:.0f}% of whole tumour)"
        if et > 0 else "<b>no measurable contrast-enhancing component</b> (0.0 mL)"
    )
    enh_txt = (
        f"active contrast-enhancing core measures {et:.1f} mL ({et_pct:.0f}% of whole tumour)"
        if et > 0 else "no measurable contrast-enhancing component (0.0 mL)"
    )
    extra_html, extra_txt = [], []
    if "tumor_brain_pct" in row and pd.notna(row["tumor_brain_pct"]):
        extra_html.append(f"occupying <b>{row['tumor_brain_pct']:.1f}%</b> of brain parenchyma")
        extra_txt.append(f"occupying {row['tumor_brain_pct']:.1f}% of brain parenchyma")
    if "Age" in row and pd.notna(row["Age"]):
        extra_html.append(f"age <b>{row['Age']:.0f} yrs</b>")
        extra_txt.append(f"age {row['Age']:.0f} yrs")
    if "Survival_days" in row and pd.notna(row["Survival_days"]):
        extra_html.append(f"survival <b>{row['Survival_days']:.0f} days</b>")
        extra_txt.append(f"survival {row['Survival_days']:.0f} days")

    meta_h = f" ({', '.join(extra_html)})" if extra_html else ""
    meta_t = f" ({', '.join(extra_txt)})" if extra_txt else ""

    html = (
        f"Subject <b>{row.id}</b> is classified as <b>{grade_txt}</b>{meta_h}. "
        f"Total segmented lesion volume is <b>{wt:.1f} mL</b>, comprising a tumour core of "
        f"<b>{tc:.1f} mL</b> (NCR/NET: {ncr:.1f} mL) and peritumoral edema of <b>{ed:.1f} mL</b> "
        f"({ed_pct:.0f}% of lesion). The {enh_html}."
    )
    plain = (
        f"Subject {row.id} | {grade_txt}{meta_t}\n"
        f"Whole Tumour: {wt:.1f} mL | Tumour Core: {tc:.1f} mL | NCR/NET: {ncr:.1f} mL | "
        f"Edema: {ed:.1f} mL ({ed_pct:.0f}%)\n"
        f"Enhancing Finding: The {enh_txt}."
    )
    return html, plain


# ================================================================== PAGES
def page_overview(D, has_feat):
    hgg_n = int((D.Grade == "HGG").sum())
    lgg_n = int((D.Grade == "LGG").sum())

    render_interactive_3d_brain_canvas(len(D), hgg_n, lgg_n)

    kpi_grid([
        {"label": "Total Cohort", "value": f"{len(D)}", "sub": f"{hgg_n} HGG · {lgg_n} LGG", "color": CYAN, "bg": "rgba(0,240,255,0.14)", "icon": "users"},
        {"label": "Median Tumour", "value": f"{D.wt_ml.median():.1f} mL", "sub": f"IQR: {D.wt_ml.quantile(0.25):.0f}–{D.wt_ml.quantile(0.75):.0f} mL", "color": EMERALD, "bg": "rgba(0,245,160,0.14)", "icon": "activity"},
        {"label": "Volume Range", "value": f"{D.wt_ml.min():.0f}–{D.wt_ml.max():.0f} mL", "sub": "Whole-tumour span", "color": VIOLET, "bg": "rgba(168,85,247,0.14)", "icon": "layers"},
        {"label": "No Enhancing Core", "value": f"{int((D.et_ml == 0).sum())}", "sub": f"{(D.et_ml == 0).mean()*100:.1f}% of cohort", "color": ORANGE, "bg": "rgba(255,138,0,0.14)", "icon": "target"},
        {"label": "With Survival Data", "value": f"{int(D.Survival_days.notna().sum())}", "sub": "HGG prognosis subset", "color": BLUE, "bg": "rgba(59,130,246,0.14)", "icon": "heart"},
        {"label": "Pipeline Status", "value": "Ready" if has_feat else "Partial", "sub": "Features & splits synced", "color": EMERALD if has_feat else ORANGE, "bg": "rgba(0,245,160,0.14)", "icon": "shield"},
    ])

    section_bar("zap", "Clinical AI Pipeline Architecture", "End-to-end MRI Vision, Attention U-Net & NLP Reporting")
    render_pipeline_cards()

    section_bar("heart", "AI-Guided Diagnosis & Treatment Simulation", "Live patient brain-tumour targeting & recovery cycle")
    render_treatment_journey_canvas()

    section_bar("layers", "Multi-Modal MRI Channels", "Hover any card to flip 180° and inspect its clinical role")
    render_modality_flip_cards()

    section_bar("activity", "Volumetric Cohort Analytics", "Distribution & sub-region composition across HGG and LGG")
    a, b = st.columns(2)
    with a:
        fig = px.histogram(
            D, x="wt_ml", color="Grade", nbins=35, barmode="overlay", opacity=0.78,
            marginal="box", color_discrete_map=GRADE_COLORS,
            labels={"wt_ml": "Whole tumour volume (mL)"},
            title="Whole Tumour Volume Distribution by Grade",
        )
        show(fig)
    with b:
        comp = D.groupby("Grade")[["ncr_ml", "ed_ml", "et_ml"]].mean().reset_index().melt(
            id_vars="Grade", var_name="region", value_name="mL"
        )
        comp["region"] = comp["region"].map({"ncr_ml": "NCR/NET", "ed_ml": "Edema", "et_ml": "Enhancing"})
        fig = px.bar(
            comp, x="Grade", y="mL", color="region", barmode="stack",
            color_discrete_map={"NCR/NET": VIOLET, "Edema": BLUE, "Enhancing": ORANGE},
            title="Mean Tumour Sub-Region Composition (mL)",
            text=comp["mL"].map("{:.1f}".format),
        )
        show(fig)

    section_bar("cpu", "Live Human Body & Cranial Telemetry", "Interactive full-body anatomical scanner with real-time neural pulse")
    render_human_anatomy_scanner()

    section_bar("target", "Class Imbalance & Cohort Hierarchy", "Why Attention U-Net + Dice/CE Loss are essential")
    a, b = st.columns(2)
    with a:
        fr = D[["frac_bg", "frac_ncr", "frac_edema", "frac_enh"]].mean()
        imb = pd.DataFrame({
            "class": ["Background", "NCR/NET", "Edema", "Enhancing"],
            "share": fr.values * 100,
        })
        fig = px.bar(
            imb, x="class", y="share", log_y=True, color="class",
            text=imb["share"].map("{:.2f}%".format),
            color_discrete_sequence=[EMERALD, VIOLET, BLUE, ORANGE],
            title="Voxel Class Imbalance (% of Brain Volume, Log Scale)",
            labels={"share": "Share (%)", "class": ""},
        )
        fig.update_layout(showlegend=False)
        show(fig)
    with b:
        sun = D.copy()
        sun["Enhancing"] = np.where(sun["et_ml"] > 0, "ET Present", "No ET")
        sun_agg = sun.groupby(["Grade", "split", "Enhancing"]).size().reset_index(name="patients")
        fig = px.sunburst(
            sun_agg, path=["Grade", "split", "Enhancing"], values="patients",
            color="Grade", color_discrete_map=GRADE_COLORS,
            title="Interactive Cohort Hierarchy: Grade → Split → Enhancing",
        )
        show(fig)

    section_bar("shield", "Sub-Region Spread & Clinical Completeness", "Violin distributions & metadata availability")
    a, b = st.columns(2)
    with a:
        long = D.melt(
            id_vars=["id", "Grade"], value_vars=["ncr_ml", "ed_ml", "et_ml"],
            var_name="region", value_name="ml",
        )
        long["region"] = long["region"].map({"ncr_ml": "NCR/NET", "ed_ml": "Edema", "et_ml": "Enhancing"})
        fig = px.violin(
            long, x="region", y="ml", color="Grade", box=True,
            color_discrete_map=GRADE_COLORS,
            title="Sub-Region Volume Spread by Grade (mL)",
            labels={"ml": "Volume (mL)", "region": ""},
        )
        show(fig)
    with b:
        miss = pd.DataFrame({
            "field": ["Age", "Survival_days", "Extent_of_Resection"],
            "available": [int(D[c].notna().sum()) for c in ("Age", "Survival_days", "Extent_of_Resection")],
        })
        miss["missing"] = len(D) - miss["available"]
        fig = px.bar(
            miss.melt(id_vars="field"), x="field", y="value", color="variable", barmode="stack",
            color_discrete_map={"available": EMERALD, "missing": "#334155"},
            title="Clinical Metadata Completeness (Survival = HGG Only)",
            labels={"value": "Patients", "field": ""},
        )
        show(fig)


def page_slices(D):
    hero(
        "Radiology Workstation · 3D MPR + Animated Cine",
        "Multi-Planar MRI & Tumour Mask Workstation",
        "Inspect synchronized sagittal, coronal, and axial planes, play animated brain MRI cine-loops, "
        "spin the 3D tumour surface, and retrieve radiomically similar patients.",
    )

    with st.sidebar:
        case = pick_case(D, "sv")
        modality = st.selectbox("Primary Sequence", MODS, index=2, format_func=str.upper)
        st.subheader("Viewer Controls")
        mode = st.radio("Mask Overlay", ["Fill", "Outline", "Off"], horizontal=True)
        alpha = st.slider("Overlay Opacity", 0.05, 1.0, 0.50, 0.05)
        regions = st.multiselect("Visible Sub-Regions", [1, 2, 4], default=[1, 2, 4], format_func=CLASS_NAMES.get)
        p_lo, p_hi = st.slider("Window / Contrast (%)", 0.0, 100.0, (1.0, 99.5), 0.5)
        crop = st.checkbox("Zoom to Brain Box", True)
        cross = st.checkbox("Synchronized Crosshair", True)

    vol, seg = load_volume(case, modality), load_seg(case)
    row = D[D.id == case].iloc[0]
    nz = vol[vol > 0]
    vmin, vmax = (np.percentile(nz, p_lo), np.percentile(nz, p_hi)) if nz.size else (0.0, 1.0)
    idx = np.where(vol > 0)
    pad = 3
    lo = [max(int(i.min()) - pad, 0) for i in idx] if idx[0].size else [0, 0, 0]
    hi = [int(i.max()) + pad for i in idx] if idx[0].size else list(vol.shape)
    cen = [int(np.where(seg > 0)[i].mean()) for i in range(3)] if (seg > 0).any() else [s // 2 for s in vol.shape]

    kpi_grid([
        {"label": "Glioma Grade", "value": row.Grade, "sub": f"Split: {row.split}", "color": GRADE_COLORS.get(row.Grade, CYAN), "bg": "rgba(0,240,255,0.14)", "icon": "shield"},
        {"label": "Whole Tumour", "value": f"{row.wt_ml:.1f} mL", "sub": "Total lesion volume", "color": CYAN, "bg": "rgba(0,240,255,0.14)", "icon": "layers"},
        {"label": "Tumour Core", "value": f"{row.tc_ml:.1f} mL", "sub": "NCR/NET + Enhancing", "color": VIOLET, "bg": "rgba(168,85,247,0.14)", "icon": "target"},
        {"label": "Edema", "value": f"{row.ed_ml:.1f} mL", "sub": f"{(row.ed_ml/max(row.wt_ml,1e-6)*100):.0f}% of whole", "color": BLUE, "bg": "rgba(59,130,246,0.14)", "icon": "activity"},
        {"label": "Enhancing", "value": f"{row.et_ml:.1f} mL", "sub": f"{(row.et_ml/max(row.wt_ml,1e-6)*100):.0f}% active core", "color": ORANGE, "bg": "rgba(255,138,0,0.14)", "icon": "heart"},
    ])

    summary_html, summary_plain = build_clinical_summary(row)
    c_rep, c_dl = st.columns([5, 1])
    with c_rep:
        render_html(f"""
        <div class="clinical-card">
            <h4>Automated Clinical Summary (NLP Report Layer)</h4>
            <p>{summary_html}</p>
        </div>
        """)
    with c_dl:
        st.write("")
        st.download_button(
            "Download Report (.txt)",
            summary_plain.encode("utf-8"),
            file_name=f"{case}_clinical_report.txt",
            mime="text/plain",
        )

    render_html(f"""
    <div class="legend-strip">
        <span><span class="legend-dot" style="background:{VIOLET};color:{VIOLET};"></span>NCR / NET (Label 1)</span>
        <span><span class="legend-dot" style="background:{BLUE};color:{BLUE};"></span>Peritumoral Edema (Label 2)</span>
        <span><span class="legend-dot" style="background:{ORANGE};color:{ORANGE};"></span>GD-Enhancing Tumour (Label 4)</span>
        <span style="margin-left:auto;color:#94A3B8;">Active Sequence: <b style="color:{CYAN};">{modality.upper()}</b></span>
    </div>
    """)

    section_bar("cpu", "Interactive Multi-Planar & 3D Viewports", "Switch tabs for Cine-Loop animation and 360° 3D rotation")
    t1, t2, t3, t4, t5 = st.tabs([
        "Three Planes (MPR)",
        "🎬 Animated Cine-Loop",
        "All 4 Modalities",
        "🧊 3D Rotating Tumour",
        "Similar Patients (ML k-NN)",
    ])

    with t1:
        s = st.columns(3)
        x = s[0].slider("Sagittal (X)", 0, vol.shape[0] - 1, cen[0], key=f"x_{case}")
        y = s[1].slider("Coronal (Y)", 0, vol.shape[1] - 1, cen[1], key=f"y_{case}")
        z = s[2].slider("Axial (Z)", 0, vol.shape[2] - 1, cen[2], key=f"z_{case}")
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#030712")
        lim = lambda a, b: ((lo[a], hi[a]) if crop else None, (lo[b], hi[b]) if crop else None)
        draw(axes[0], vol[x], seg[x], mode, alpha, regions, vmin, vmax, f"Sagittal · x={x}",
             *lim(1, 2), (y, z) if cross else None)
        draw(axes[1], vol[:, y], seg[:, y], mode, alpha, regions, vmin, vmax, f"Coronal · y={y}",
             *lim(0, 2), (x, z) if cross else None)
        draw(axes[2], vol[:, :, z], seg[:, :, z], mode, alpha, regions, vmin, vmax, f"Axial · z={z}",
             *lim(0, 1), (x, y) if cross else None)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        areas = pd.DataFrame({
            "slice": np.arange(vol.shape[2]),
            "Whole": (seg > 0).sum(axis=(0, 1)),
            "NCR/NET": (seg == 1).sum(axis=(0, 1)),
            "Edema": (seg == 2).sum(axis=(0, 1)),
            "Enhancing": (seg == 4).sum(axis=(0, 1)),
        })
        fig = px.line(
            areas.melt(id_vars="slice"), x="slice", y="value", color="variable",
            color_discrete_map={"Whole": "#FFFFFF", "NCR/NET": VIOLET, "Edema": BLUE, "Enhancing": ORANGE},
            labels={"value": "Tumour area (voxels)", "slice": "Axial slice (z)"},
            title="Lesion Cross-Sectional Area Across Axial Slices",
        )
        fig.add_vline(x=z, line_dash="dash", line_color=MAGENTA, annotation_text=f"z={z}")
        show(fig)

    with t2:
        cine_fig = build_cine_figure(vol, seg, vmin, vmax, alpha if mode != "Off" else 0.0, regions)
        show(cine_fig, key=f"cine_{case}_{modality}")

    with t3:
        z2 = st.slider("Axial Slice (Z)", 0, vol.shape[2] - 1, cen[2], key=f"za_{case}")
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), facecolor="#030712")
        for ax, m in zip(axes, MODS):
            v = load_volume(case, m)
            n2 = v[v > 0]
            vm1, vm2 = (np.percentile(n2, p_lo), np.percentile(n2, p_hi)) if n2.size else (0.0, 1.0)
            draw(
                ax, v[:, :, z2], seg[:, :, z2], mode, alpha, regions,
                vm1, vm2, m.upper(),
                (lo[0], hi[0]) if crop else None, (lo[1], hi[1]) if crop else None,
            )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        cols_info = st.columns(4)
        for col, m in zip(cols_info, MODS):
            col.info(f"**{m.upper()}**: {MOD_INFO[m][2]}")

    with t4:
        pts = surface_points(case)
        fig = go.Figure()
        for lbl, p in pts.items():
            fig.add_trace(go.Scatter3d(
                x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name=CLASS_NAMES[lbl],
                marker=dict(size=2.6, color=CLASS_HEX[lbl], opacity=0.72),
            ))
        rot_frames = [
            go.Frame(layout=dict(
                scene_camera=dict(eye=dict(x=1.7 * np.cos(a), y=1.7 * np.sin(a), z=0.8))
            ))
            for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ]
        fig.frames = rot_frames
        fig.update_layout(
            scene=dict(
                aspectmode="data",
                bgcolor="#030712",
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
            ),
            height=640,
            title=f"3D Tumour Surface Point Cloud — {case}",
            updatemenus=[{
                "type": "buttons",
                "showactive": False,
                "x": 0.02, "y": 1.05,
                "buttons": [
                    {"label": "🔄 Auto-Rotate 3D", "method": "animate",
                     "args": [None, {"frame": {"duration": 90, "redraw": False}, "fromcurrent": True}]},
                    {"label": "⏸ Stop", "method": "animate",
                     "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
                ],
            }],
        )
        show(fig)

    with t5:
        sim_df = find_similar_patients(D, case, top_k=5)
        if sim_df.empty:
            st.info("Run `features.py` to unlock radiomic k-NN patient similarity matching.")
        else:
            st.write(f"Top **5** patients in the BraTS 2020 cohort with the closest radiomic profile to **{case}**:")
            table(sim_df, 240)


def page_atlas(D):
    hero(
        "Spatial Probability Map",
        "Population Tumour Atlas",
        "Voxel-wise tumour frequency across co-registered BraTS patients showing spatial hotspots by grade.",
    )
    A = load_atlas()
    need(A is not None, "features.py")
    freq, counts, tmpl, ds = A["freq"].astype(np.float32), A["counts"], A["template"], int(A["ds"])

    section_bar("target", "Atlas Slice & Projection Controls", "Compare HGG vs LGG spatial occurrence")
    c = st.columns(4)
    cls = c[0].selectbox("Region", ["Whole tumour", "NCR/NET", "Edema", "Enhancing"])
    who = c[1].selectbox("Cohort", ["All", "HGG", "LGG", "HGG minus LGG"])
    plane = c[2].selectbox("Plane", ["Axial", "Coronal", "Sagittal"])
    view = c[3].selectbox("Projection", ["Slice", "Max projection"])

    ci = ["Whole tumour", "NCR/NET", "Edema", "Enhancing"].index(cls)
    h = freq[0, ci] / max(counts[0], 1) * 100
    l = freq[1, ci] / max(counts[1], 1) * 100
    allp = (freq[0, ci] + freq[1, ci]) / max(counts.sum(), 1) * 100
    vol = {"All": allp, "HGG": h, "LGG": l, "HGG minus LGG": h - l}[who]
    axis = {"Axial": 2, "Coronal": 1, "Sagittal": 0}[plane]
    diff = who == "HGG minus LGG"

    if view == "Slice":
        i = st.slider(f"{plane} slice (voxels / {ds})", 0, vol.shape[axis] - 1, vol.shape[axis] // 2)
        heat, base = np.take(vol, i, axis=axis), np.take(tmpl, i, axis=axis)
    else:
        if diff:
            j = np.abs(vol).argmax(axis=axis)
            heat = np.take_along_axis(vol, np.expand_dims(j, axis), axis=axis).squeeze(axis)
        else:
            heat = vol.max(axis=axis)
        base = tmpl.mean(axis=axis)

    thr = 0.5 if not diff else 0.0
    over = np.where(np.abs(heat) > thr, heat, np.nan) if diff else np.where(heat > thr, heat, np.nan)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=base.T, colorscale="gray", showscale=False, hoverinfo="skip"))
    fig.add_trace(go.Heatmap(
        z=over.T, colorscale="RdBu_r" if diff else "Inferno", opacity=0.78,
        zmid=0 if diff else None, zmin=None if diff else 0,
        colorbar=dict(title=dict(text="% pts" if not diff else "% HGG - % LGG")),
        hovertemplate="%{z:.1f}%<extra></extra>",
    ))
    fig.update_yaxes(scaleanchor="x", visible=False)
    fig.update_xaxes(visible=False)
    fig.update_layout(height=640, title=f"{cls}: Spatial Occurrence Frequency ({who})")
    show(fig)

    pk = np.unravel_index(np.argmax(allp), allp.shape)
    m = st.columns(3)
    m[0].metric("Peak Overlap", f"{allp.max():.0f}% of patients")
    m[1].metric("Peak Coordinate (voxel)", ", ".join(str(int(v) * ds) for v in pk))
    m[2].metric("Cohort Size", f"{int(counts.sum())} ({int(counts[0])} HGG / {int(counts[1])} LGG)")


def feature_cols(D):
    g = {
        "Volume": ["wt_ml", "tc_ml", "ncr_ml", "ed_ml", "et_ml", "tumor_brain_pct", "tc_wt", "ncr_wt", "ed_wt", "et_wt"],
        "Shape": ["equiv_diameter_mm", "bbox_x_mm", "bbox_y_mm", "bbox_z_mm", "bbox_fill", "surface_irregularity",
                  "n_cc_big", "largest_cc_frac", "z_extent_slices", "max_slice_area_mm2"],
        "Location": ["cent_x_mm", "cent_y_mm", "cent_z_mm", "x_offset_mm", "dist_from_center_mm"],
        "Intensity": [f"{m}_{r}" for m in MODS for r in REGION_NAMES] +
                     ["t1ce_et_contrast", "flair_ed_contrast", "t1ce_tc_std", "flair_wt_std"],
        "Raw scanner": [f"raw_{m}_{s}" for m in MODS for s in ("mean", "std", "p99")],
        "Clinical": ["Age", "Survival_days"],
    }
    return {k: [c for c in v if c in D.columns] for k, v in g.items() if any(c in D.columns for c in v)}


@st.cache_data
def grade_ranking(D, cols):
    rows = []
    for c in cols:
        a, p = an.auc_mwu(D.loc[D.Grade == "HGG", c], D.loc[D.Grade == "LGG", c])
        rows.append({
            "feature": c, "label": lab(c), "AUC_HGG_gt_LGG": a, "p": p,
            "median_HGG": D.loc[D.Grade == "HGG", c].median(),
            "median_LGG": D.loc[D.Grade == "LGG", c].median(),
        })
    r = pd.DataFrame(rows)
    r["q_FDR"] = an.fdr(r["p"].to_numpy())
    r["separation"] = (r["AUC_HGG_gt_LGG"] - 0.5).abs() * 2
    return r.sort_values("separation", ascending=False)


def page_features(D, has_feat):
    hero(
        "Radiomics & Statistical Biomarkers",
        "Feature Explorer",
        "Compare volumetric, morphological, spatial, and intensity biomarkers across tumour grades.",
    )
    need(has_feat, "features.py")
    G = feature_cols(D)
    section_bar("activity", "Interactive Biomarker Analysis", "Mann-Whitney AUC, FDR correction & Spearman correlations")
    t1, t2, t3, t4 = st.tabs(["Distributions", "HGG vs LGG Ranking", "Correlations", "Scatter Matrix"])

    with t1:
        c = st.columns(2)
        grp = c[0].selectbox("Feature Group", list(G))
        f = c[1].selectbox("Feature", G[grp], format_func=lab)
        a, p = an.auc_mwu(D.loc[D.Grade == "HGG", f], D.loc[D.Grade == "LGG", f])
        m = st.columns(4)
        m[0].metric("Median HGG", f"{D.loc[D.Grade == 'HGG', f].median():.2f}")
        m[1].metric("Median LGG", f"{D.loc[D.Grade == 'LGG', f].median():.2f}")
        m[2].metric("AUC (HGG > LGG)", "n/a" if np.isnan(a) else f"{a:.2f}")
        m[3].metric("Mann-Whitney p", "n/a" if np.isnan(p) else f"{p:.1e}")
        l, r = st.columns(2)
        with l:
            show(px.violin(
                D, x="Grade", y=f, color="Grade", box=True, points="all",
                color_discrete_map=GRADE_COLORS, labels={f: lab(f)}, title=lab(f),
            ))
        with r:
            show(px.histogram(
                D, x=f, color="Grade", barmode="overlay", opacity=0.72, nbins=35,
                color_discrete_map=GRADE_COLORS, labels={f: lab(f)}, title="Distribution",
            ))

    with t2:
        cols = [c for g, v in G.items() if g not in ("Clinical",) for c in v]
        R = grade_ranking(D, cols)
        top = R.head(25).iloc[::-1].copy()
        top["direction"] = np.where(top["AUC_HGG_gt_LGG"] > 0.5, "Higher in HGG", "Higher in LGG")
        fig = px.bar(
            top, x="separation", y="label", orientation="h", color="direction",
            color_discrete_map={"Higher in HGG": CYAN, "Higher in LGG": ORANGE},
            labels={"separation": "Separation power |2×AUC - 1|", "label": ""},
            title="Top Discriminative Features: HGG vs LGG",
        )
        fig.update_layout(height=700, legend_title_text="")
        show(fig)
        table(R[["label", "AUC_HGG_gt_LGG", "median_HGG", "median_LGG", "p", "q_FDR"]].round(4), 380)

    with t3:
        defaults = [c for c in [
            "wt_ml", "ncr_ml", "ed_ml", "et_ml", "tumor_brain_pct", "equiv_diameter_mm",
            "surface_irregularity", "bbox_fill", "t1ce_et_contrast", "flair_ed_contrast",
            "Age", "Survival_days",
        ] if c in D.columns]
        allc = [c for v in G.values() for c in v]
        sel = st.multiselect("Features", allc, default=defaults, format_func=lab)
        if len(sel) >= 2:
            C = D[sel].corr(method="spearman")
            fig = px.imshow(
                C.rename(index=lab, columns=lab), zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                text_auto=".2f" if len(sel) <= 14 else False, aspect="auto",
                title="Spearman Rank Correlation Matrix",
            )
            fig.update_layout(height=max(500, 40 * len(sel)))
            show(fig)

    with t4:
        allc = [c for v in G.values() for c in v]
        sel = st.multiselect(
            "Pick 3 to 5 features", allc,
            default=[c for c in ["wt_ml", "et_wt", "equiv_diameter_mm", "t1ce_et_contrast"] if c in allc],
            format_func=lab, key="sm",
        )
        if len(sel) >= 2:
            fig = px.scatter_matrix(
                D, dimensions=sel[:5], color="Grade", color_discrete_map=GRADE_COLORS,
                labels={c: lab(c) for c in sel}, opacity=0.65,
            )
            fig.update_traces(diagonal_visible=False, marker=dict(size=4.5))
            fig.update_layout(height=760)
            show(fig)


@st.cache_data
def silhouettes(X):
    return {k: an.silhouette(X, an.kmeans(X, k)) for k in range(2, 7)}


def page_phenotypes(D, has_feat):
    hero(
        "Unsupervised Machine Learning",
        "Tumour Phenotype Discovery (PCA + K-Means)",
        "Cluster patients purely by radiomic morphology and intensity signatures without grade labels.",
    )
    need(has_feat, "features.py")
    G = feature_cols(D)
    base = [
        c for g in ("Volume", "Shape", "Intensity") for c in G.get(g, [])
        if not c.startswith("raw_") and c not in ("tc_wt", "n_cc_big")
    ]
    base = [c for c in base if D[c].notna().mean() > 0.9]
    sel = st.multiselect(
        "Clustering Features", base,
        default=[c for c in [
            "wt_ml", "ncr_wt", "ed_wt", "et_wt", "equiv_diameter_mm", "surface_irregularity",
            "bbox_fill", "t1ce_et_contrast", "flair_ed_contrast", "t1ce_tc_std",
        ] if c in base],
        format_func=lab,
    )
    if len(sel) < 3:
        st.info("Pick at least 3 features to run PCA & clustering.")
        st.stop()

    X, _ = an.prepare_matrix(D, sel)
    sil = silhouettes(X)
    best = max(sil, key=lambda k: sil[k] if not np.isnan(sil[k]) else -1)
    c = st.columns([1, 2])
    k = c[0].slider("Number of Clusters (k)", 2, 6, int(best))
    c[1].info("Silhouette scores: " + " · ".join(f"k={a}: **{b:.2f}**" for a, b in sil.items()) +
              f"  (optimal k = **{best}**)")

    labels = an.kmeans(X, k)
    scores, var, comp = an.pca(X, 2)
    P = D[["id", "Grade", "wt_ml", "Survival_days"]].copy()
    P["PC1"], P["PC2"] = scores[:, 0], scores[:, 1]
    P["cluster"] = [f"Cluster {i + 1}" for i in labels]

    section_bar("cpu", "2D PCA Latent Space & Feature Loadings", "Interactive patient phenotype embedding")
    colorby = st.radio("Colour Embedding By", ["cluster", "Grade", "wt_ml"], horizontal=True)
    l, r = st.columns([3, 2])
    kw = dict(color_discrete_map=GRADE_COLORS) if colorby == "Grade" else {}
    with l:
        fig = px.scatter(
            P, x="PC1", y="PC2", color=colorby, hover_data=["id", "wt_ml"],
            title=f"PCA Projection (PC1 {var[0]*100:.0f}% + PC2 {var[1]*100:.0f}% variance)", **kw,
        )
        fig.update_traces(marker=dict(size=7.5, opacity=0.82))
        fig.update_layout(height=520)
        show(fig)
    with r:
        L = pd.DataFrame({"feature": [lab(s) for s in sel], "PC1": comp[0], "PC2": comp[1]})
        L["strength"] = np.hypot(L.PC1, L.PC2)
        show(px.bar(
            L.sort_values("strength").tail(10), x="PC1", y="feature", orientation="h",
            title="Primary Drivers of PC1", labels={"feature": ""}, color_discrete_sequence=[EMERALD],
        ))

    Z = pd.DataFrame(X, columns=[lab(s) for s in sel])
    Z["cluster"] = P["cluster"].values
    prof = Z.groupby("cluster").mean()
    fig = px.imshow(
        prof.T, color_continuous_scale="RdBu_r", zmin=-2, zmax=2, aspect="auto",
        title="Cluster Radiomic Signatures (Mean Z-Score)",
    )
    fig.update_layout(height=max(380, 34 * len(sel)))
    show(fig)

    a, b = st.columns(2)
    with a:
        comp_g = P.groupby(["cluster", "Grade"]).size().reset_index(name="n")
        show(px.bar(
            comp_g, x="cluster", y="n", color="Grade", barmode="stack",
            color_discrete_map=GRADE_COLORS, title="Grade Breakdown per Cluster",
        ))
    with b:
        sv = P.dropna(subset=["Survival_days"])
        if len(sv) > 10:
            show(px.box(
                sv, x="cluster", y="Survival_days", color="cluster", points="all",
                title="Survival Distribution by Cluster (HGG)",
            ))

    rep = []
    for cl in sorted(P.cluster.unique()):
        m = (P.cluster == cl).values
        cen = X[m].mean(axis=0)
        j = np.argmin(((X[m] - cen) ** 2).sum(axis=1))
        rep.append({"Cluster": cl, "Patients": int(m.sum()), "Most Typical Case": P.loc[m, "id"].iloc[j]})
    st.subheader("Cluster Archetypes (Inspect in Slice Viewer)")
    table(pd.DataFrame(rep), 200)


def page_intensity(D, has_feat):
    hero(
        "Multi-Modal Signal Signatures",
        "MRI Sequence Intensity Analysis",
        "Why all 4 MRI channels (FLAIR, T1, T1ce, T2) are essential to separate tumour sub-regions.",
    )
    need(has_feat, "features.py")
    who = st.radio("Cohort Filter", ["All", "HGG", "LGG"], horizontal=True)
    d = D if who == "All" else D[D.Grade == who]

    section_bar("layers", "Cross-Sequence Z-Score Matrix", "Tissue contrast across FLAIR, T1, T1ce, and T2")
    M = pd.DataFrame(
        {REGION_NAMES[r]: [d[f"{m}_{r}"].mean() for m in MODS] for r in REGION_NAMES},
        index=[m.upper() for m in MODS],
    ).T
    fig = px.imshow(
        M, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-2.5, zmax=2.5, aspect="auto",
        title="Mean Normalised Intensity (Z-Score) per Tissue & Sequence",
    )
    fig.update_layout(height=360)
    show(fig)

    mod = st.selectbox("Inspect Sequence", MODS, format_func=str.upper, index=2)
    long = d.melt(
        id_vars=["id", "Grade"], value_vars=[f"{mod}_{r}" for r in REGION_NAMES],
        var_name="region", value_name="z",
    )
    long["region"] = long["region"].map({f"{mod}_{r}": REGION_NAMES[r] for r in REGION_NAMES})
    fig = px.violin(
        long, x="region", y="z", color="region", box=True,
        color_discrete_map={"NCR/NET": VIOLET, "Edema": BLUE, "Enhancing": ORANGE, "Normal brain": EMERALD},
        title=f"{mod.upper()}: Patient-Level Intensity Separation", labels={"z": "Mean z-score", "region": ""},
    )
    fig.update_layout(showlegend=False)
    show(fig)

    a, b = st.columns(2)
    with a:
        show(px.box(
            D, x="Grade", y="t1ce_et_contrast", color="Grade", color_discrete_map=GRADE_COLORS,
            points="all", title="T1ce Contrast: Enhancing Core vs Normal Brain",
        ))
    with b:
        show(px.box(
            D, x="Grade", y="flair_ed_contrast", color="Grade", color_discrete_map=GRADE_COLORS,
            points="all", title="FLAIR Contrast: Edema vs Normal Brain",
        ))


def page_survival(D, has_feat):
    hero(
        "Clinical Prognosis Analytics",
        "Overall Survival Analysis (HGG Cohort)",
        "Kaplan-Meier stratification, log-rank testing, and clinical/radiomic survival correlations.",
    )
    S = D.dropna(subset=["Survival_days", "Age"]).copy()
    st.caption(
        f"{len(S)} HGG patients with numeric survival records (1 censored 'ALIVE' case excluded from event curves)."
    )
    section_bar("heart", "Prognostic Stratification & Survival Telemetry", "Kaplan-Meier curves & Spearman biomarkers")
    t1, t2, t3 = st.tabs(["Kaplan-Meier Curves", "Survival Biomarkers", "Age & Resection"])

    with t1:
        if not has_feat:
            st.warning("Run features.py to enable radiomic stratification.")
            st.stop()
        cand = [
            c for c in feature_cols(S).get("Volume", []) + feature_cols(S).get("Shape", []) +
            feature_cols(S).get("Intensity", []) if S[c].notna().mean() > 0.9
        ] + ["Age"]
        c = st.columns(2)
        f = c[0].selectbox("Stratify Patients By", cand, format_func=lab)
        mode = c[1].radio("Split Strategy", ["Median split", "Tertiles"], horizontal=True)
        x = S[f].fillna(S[f].median())
        if mode == "Median split":
            g = np.where(x > x.median(), "high", "low")
            order = ["low", "high"]
        else:
            q = pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"])
            g, order = q.astype(str).to_numpy(), ["low", "mid", "high"]

        fig = go.Figure()
        cols = {"low": EMERALD, "mid": TEXT_MUTED, "high": ORANGE}
        meds = {}
        for name in order:
            m = g == name
            t, e = S.loc[m, "Survival_days"].to_numpy(), np.ones(m.sum(), int)
            xs, ys = an.km_curve(t, e)
            meds[name] = an.median_survival(xs, ys)
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", line_shape="hv", name=f"{name.title()} (n={m.sum()})",
                line=dict(color=cols[name], width=3),
            ))
        fig.update_layout(
            xaxis_title="Days", yaxis_title="Survival probability", yaxis_range=[0, 1.02],
            title=f"Kaplan-Meier Survival Stratified by {lab(f)}", height=480,
        )
        show(fig)

        mm = st.columns(len(order) + 1)
        for i, name in enumerate(order):
            mm[i].metric(f"Median ({name})", f"{meds[name]:.0f} days")
        if mode == "Median split":
            m = g == "low"
            _, p = an.logrank(
                S.loc[m, "Survival_days"].to_numpy(), np.ones(m.sum(), int),
                S.loc[~m, "Survival_days"].to_numpy(), np.ones((~m).sum(), int),
            )
            mm[-1].metric("Log-Rank p", f"{p:.3g}")

    with t2:
        if not has_feat:
            st.warning("Run features.py to enable this tab.")
            st.stop()
        G = feature_cols(S)
        cols = [c for g, v in G.items() if g not in ("Clinical", "Raw scanner") for c in v if S[c].notna().mean() > 0.9]
        cols += ["Age"]
        rows = []
        for c in cols:
            v = S[[c, "Survival_days"]].dropna()
            rho, p = stats.spearmanr(v[c], v["Survival_days"])
            rows.append({"label": lab(c), "rho": rho, "p": p})
        R = pd.DataFrame(rows)
        R["q_FDR"] = an.fdr(R["p"].to_numpy())
        R["sig"] = np.where(R["q_FDR"] < 0.05, "Significant (q < 0.05)", "Not significant")
        top = R.reindex(R.rho.abs().sort_values(ascending=False).index).head(20).iloc[::-1]
        fig = px.bar(
            top, x="rho", y="label", orientation="h", color="sig",
            color_discrete_map={"Significant (q < 0.05)": CYAN, "Not significant": "#334155"},
            labels={"rho": "Spearman correlation with survival", "label": ""},
            title="Top 20 Features Correlated with Overall Survival",
        )
        fig.update_layout(height=640)
        show(fig)
        table(R.sort_values("p").round(4), 320)

    with t3:
        a, b = st.columns(2)
        with a:
            z = np.polyfit(S.Age, S.Survival_days, 1)
            xs = np.array([S.Age.min(), S.Age.max()])
            fig = px.scatter(
                S, x="Age", y="Survival_days", color="wt_ml", hover_data=["id"],
                color_continuous_scale="Viridis", title="Age vs Survival (Colour = Tumour Volume)",
            )
            fig.add_trace(go.Scatter(
                x=xs, y=np.polyval(z, xs), mode="lines", name="Linear trend",
                line=dict(color=CYAN, dash="dash"),
            ))
            show(fig)
        with b:
            r = S.dropna(subset=["Extent_of_Resection"]) if "Extent_of_Resection" in S else S.iloc[0:0]
            if len(r):
                show(px.box(
                    r, x="Extent_of_Resection", y="Survival_days", color="Extent_of_Resection",
                    points="all", title="Survival by Extent of Resection (GTR vs STR)",
                    color_discrete_sequence=[EMERALD, ORANGE],
                ))
        rho, p = stats.spearmanr(S.Age, S.Survival_days)
        st.metric("Age vs Survival (Spearman rho)", f"{rho:.2f}", f"p = {p:.2g}", delta_color="off")


def page_preprocessing(D):
    hero(
        "Data Harmonisation Pipeline",
        "Preprocessing & Intensity Normalisation",
        "Brain-box cropping (+4 voxel margin), 0.5–99.5 percentile clipping, per-brain Z-scoring, and label remapping.",
    )
    cs, total = crop_stats()
    need(len(cs) > 0, "preprocessing.py")

    kpi_grid([
        {"label": "Processed Cases", "value": f"{len(cs)}", "sub": "Compressed .npz volumes", "color": CYAN, "bg": "rgba(0,240,255,0.14)", "icon": "layers"},
        {"label": "Disk Footprint", "value": f"{total / 1e9:.2f} GB", "sub": "float16 + uint8 masks", "color": EMERALD, "bg": "rgba(0,245,160,0.14)", "icon": "shield"},
        {"label": "Volume Retained", "value": f"{cs.kept_pct.mean():.0f}%", "sub": "After brain-box crop", "color": VIOLET, "bg": "rgba(168,85,247,0.14)", "icon": "target"},
        {"label": "Median Crop", "value": "×".join(str(int(cs[c].median())) for c in ("crop_x", "crop_y", "crop_z")), "sub": "Voxels (X×Y×Z)", "color": ORANGE, "bg": "rgba(255,138,0,0.14)", "icon": "activity"},
    ])

    section_bar("layers", "Crop & Volume Reduction", "Removing empty background accelerates 3D training")
    a, b = st.columns(2)
    with a:
        show(px.histogram(
            cs, x="kept_pct", nbins=30, title="Volume Retained After Brain-Box Cropping (%)",
            color_discrete_sequence=[CYAN],
        ))
    with b:
        show(px.box(
            cs.melt(value_vars=["crop_x", "crop_y", "crop_z"]), x="variable", y="value",
            title="Cropped Axis Dimensions (Voxels)", color_discrete_sequence=[EMERALD],
        ))

    section_bar("activity", "Visual Before & After Verification", "Inspect raw scan, crop box, and Z-scored brain")
    with st.sidebar:
        case = pick_case(D, "pp")
        modality = st.selectbox("Sequence", MODS, index=0, key="pp_mod", format_func=str.upper)
    npz = config.OUT_DIR / "preprocessed" / f"{case}.npz"
    if not npz.exists():
        st.warning("This case has not been preprocessed yet.")
        st.stop()

    d = np.load(npz)
    imgs = d["image"].astype(np.float32)
    bbox = d["bbox"]
    raw = load_volume(case, modality)
    zmax = raw.shape[2] - 1
    z = st.slider("Axial Slice (Z)", 0, zmax, zmax // 2, key=f"ppz_{case}")
    zc = z - int(bbox[2][0])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#030712")
    nz = raw[raw > 0]
    vm1, vm2 = (np.percentile(nz, 1), np.percentile(nz, 99.5)) if nz.size else (0.0, 1.0)
    axes[0].imshow(raw[:, :, z].T, cmap="gray", origin="lower", vmin=vm1, vmax=vm2)
    axes[0].add_patch(Rectangle(
        (bbox[0][0], bbox[1][0]), bbox[0][1] - bbox[0][0], bbox[1][1] - bbox[1][0],
        fill=False, edgecolor=ORANGE, lw=2,
    ))
    axes[0].set_title("1. Raw Scan + Brain Crop Box", color="#F8FAFC", fontweight="bold")
    ch = imgs[MODS.index(modality)]
    if 0 <= zc < ch.shape[2]:
        axes[1].imshow(ch[:, :, zc].T, cmap="gray", origin="lower", vmin=-2, vmax=3)
        axes[2].imshow((ch[:, :, zc] != 0).T, cmap="gray", origin="lower")
    axes[1].set_title("2. Cropped + Z-Scored", color="#F8FAFC", fontweight="bold")
    axes[2].set_title("3. Active Brain Mask", color="#F8FAFC", fontweight="bold")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    a, b = st.columns(2)
    with a:
        if nz.size:
            show(px.histogram(
                x=nz[::20], nbins=80, title="Raw Voxel Intensities", labels={"x": "Intensity"},
                color_discrete_sequence=[ORANGE],
            ))
    with b:
        ch_nz = ch[ch != 0]
        if ch_nz.size:
            show(px.histogram(
                x=ch_nz[::20], nbins=80, title="Clipped + Z-Scored Intensities", labels={"x": "Z-score"},
                color_discrete_sequence=[CYAN],
            ))


def page_patch(D, has_feat):
    hero(
        "3D Attention U-Net Architecture Planning",
        "Patch Size & Sliding-Window Calculator",
        "Balance GPU VRAM constraints against tumour receptive-field coverage and sliding-window inference cost.",
    )
    need(has_feat, "features.py")
    sizes = D[["bbox_x_mm", "bbox_y_mm", "bbox_z_mm"]].dropna().to_numpy()
    ps = list(range(48, 177, 16))
    fit = pd.DataFrame({"patch": ps, "fits": [an.cumulative_fit(sizes, p) * 100 for p in ps]})
    brain = D[["ext_x", "ext_y", "ext_z"]].mean().to_numpy()
    fit["windows"] = [an.n_windows(brain, p) for p in ps]
    fit["voxels (millions)"] = [p ** 3 / 1e6 for p in ps]

    section_bar("cpu", "Patch Coverage vs Inference Cost", "Optimizing 3D receptive field for GPU training")
    a, b = st.columns(2)
    with a:
        fig = px.line(
            fit, x="patch", y="fits", markers=True,
            title="Patients Whose Entire Tumour Fits in One Cubic Patch (%)",
            labels={"patch": "Patch edge (voxels)", "fits": "% of patients"},
            color_discrete_sequence=[CYAN],
        )
        fig.update_layout(yaxis_range=[0, 102])
        show(fig)
    with b:
        show(px.bar(
            fit, x="patch", y="windows", title="Sliding-Window Passes per Brain (50% Overlap)",
            labels={"patch": "Patch edge (voxels)", "windows": "Windows"}, color_discrete_sequence=[EMERALD],
        ))

    p = st.select_slider("Select Target Patch Edge (voxels)", ps, value=96)
    r = fit[fit.patch == p].iloc[0]
    m = st.columns(4)
    m[0].metric("Voxels / Patch", f"{r['voxels (millions)']:.2f} M")
    m[1].metric("Full-Tumour Coverage", f"{r.fits:.0f}% of cases")
    m[2].metric("Inference Windows", int(r.windows))
    m[3].metric("Median Tumour Box", " × ".join(f"{v:.0f}" for v in np.median(sizes, axis=0)) + " mm")

    show(px.histogram(
        pd.DataFrame(sizes, columns=["x", "y", "z"]).melt(), x="value", color="variable",
        barmode="overlay", opacity=0.65, nbins=40, title="Tumour Bounding-Box Extent per Axis (mm)",
    ))


def page_quality(D, has_feat):
    hero(
        "Dataset Integrity & Edge-Case Audit",
        "Data Quality Diagnostics",
        "Identify outliers, empty enhancing cores, multi-focal lesions, and missing clinical fields before training.",
    )
    flags = pd.DataFrame({"id": D["id"], "Grade": D["Grade"], "wt_ml": D["wt_ml"]})
    flags["Tiny tumour (<5 mL)"] = D["wt_ml"] < 5
    flags["No enhancing region"] = D["et_ml"] == 0
    flags["No NCR/NET region"] = D["ncr_ml"] == 0
    q1, q3 = D["wt_ml"].quantile([0.25, 0.75])
    flags["Very large (IQR outlier)"] = D["wt_ml"] > q3 + 3 * (q3 - q1)
    flags["Short axial extent (<110)"] = D["ext_z"] < 110
    if has_feat and "labels" in D:
        flags["Unexpected labels"] = ~D["labels"].astype(str).str.fullmatch("[0124]+")
        flags["Multi-focal (>3 blobs)"] = D["n_cc_big"] > 3
    flags["Missing survival data"] = D["Survival_days"].isna()

    cols = [c for c in flags.columns if c not in ("id", "Grade", "wt_ml")]
    summ = pd.DataFrame({"Check": cols, "Flagged Patients": [int(flags[c].sum()) for c in cols]})

    section_bar("shield", "Automated Quality Checks", "Edge-case detection across all 369 patients")
    a, b = st.columns([2, 3])
    with a:
        table(summ, 380)
    with b:
        show(px.bar(
            summ.sort_values("Flagged Patients"), x="Flagged Patients", y="Check", orientation="h",
            color_discrete_sequence=[CYAN], title="Flagged Patients per Quality Check",
        ))

    pick = st.selectbox("Inspect Flagged Cohort", cols)
    sub = flags[flags[pick]][["id", "Grade", "wt_ml"]]
    st.write(f"**{len(sub)}** patients flagged for *{pick}*:")
    table(sub, 260)
    st.download_button("Download All Quality Flags (CSV)", flags.to_csv(index=False).encode(), "data_quality_flags.csv")


def page_split(D):
    hero(
        "Leakage-Free Experimental Design",
        "Stratified Patient-Level Split",
        "70% Train / 15% Validation / 15% Test stratified by glioma grade with Kolmogorov-Smirnov balance verification.",
    )
    section_bar("users", "Train / Validation / Test Balance", "Zero patient overlap across splits")
    g = D.groupby(["split", "Grade"]).size().reset_index(name="patients")
    a, b = st.columns(2)
    with a:
        show(px.bar(
            g, x="split", y="patients", color="Grade", barmode="stack", text="patients",
            category_orders={"split": ["train", "val", "test"]}, color_discrete_map=GRADE_COLORS,
            title="Patient Counts & Grade Balance",
        ))
    with b:
        show(px.box(
            D, x="split", y="wt_ml", color="split", points="all",
            category_orders={"split": ["train", "val", "test"]},
            title="Tumour Volume Distribution Across Splits (mL)",
            color_discrete_sequence=[CYAN, EMERALD, ORANGE],
        ))

    rows = []
    for a_, b_ in (("train", "val"), ("train", "test"), ("val", "test")):
        s1 = D.loc[D.split == a_, "wt_ml"].dropna()
        s2 = D.loc[D.split == b_, "wt_ml"].dropna()
        if len(s1) and len(s2):
            ks = stats.ks_2samp(s1, s2)
            rows.append({"Comparison": f"{a_} vs {b_}", "KS Statistic": ks.statistic, "p-value": ks.pvalue})
    st.subheader("Distribution Balance Test (Kolmogorov-Smirnov)")
    st.caption("p-values above 0.05 confirm no statistically significant tumour-volume drift between splits.")
    table(pd.DataFrame(rows).round(3), 160)


# ================================================================== Main Router
eda_ok = (config.OUT_DIR / "eda" / "eda_stats.csv").exists()
splits_ok = (config.OUT_DIR / "splits.json").exists()
if not eda_ok or not splits_ok:
    st.error("Missing `outputs/eda/eda_stats.csv` or `outputs/splits.json`. Run `eda.py` and `splits.py` first.")
    st.stop()

D, HAS_FEAT = load_all()
HAS_ATLAS = (config.OUT_DIR / "atlas.npz").exists()
HAS_PREP = any((config.OUT_DIR / "preprocessed").glob("BraTS*.npz")) if (config.OUT_DIR / "preprocessed").exists() else False

with st.sidebar:
    render_html(f"""
    <div class="brand-box">
        <div>{ICONS["brain"]}</div>
        <div>
            <p class="brand-title">NeuroVision AI</p>
            <p class="brand-sub">Clinical MRI &amp; Glioma Suite</p>
        </div>
    </div>
    """)

    pills = [
        ("EDA", eda_ok),
        ("Splits", splits_ok),
        ("Features", HAS_FEAT),
        ("Atlas", HAS_ATLAS),
        ("Preprocessed", HAS_PREP),
    ]
    pill_html = "".join(
        f"<span class='status-pill {'status-ok' if ok else 'status-miss'}'>{'✓' if ok else '○'} {name}</span>"
        for name, ok in pills
    )
    render_html(pill_html)
    st.markdown("---")

    NAV = [
        ("📊 Executive Overview", "Overview"),
        ("🔬 3D Slice Workstation", "Slice Viewer"),
        ("🗺️ Population Atlas", "Tumour Atlas"),
        ("🧬 Radiomic Biomarkers", "Feature Explorer"),
        ("🤖 Unsupervised Phenotypes", "Tumour Phenotypes"),
        ("⚡ Sequence Intensity", "Intensity Analysis"),
        ("📈 Survival Prognosis", "Survival Analysis"),
        ("⚙️ Harmonisation Pipeline", "Preprocessing"),
        ("📐 3D Patch Planner", "Patch Planning"),
        ("🛡️ Data Quality Audit", "Data Quality"),
        ("✂️ Leakage-Free Split", "Data Split"),
    ]
    choice = st.radio("Navigation", [n[0] for n in NAV])
    page = dict(NAV)[choice]
    st.markdown("---")
    st.caption(f"Cohort: **{len(D)}** patients · **{(D.Grade == 'HGG').sum()}** HGG / **{(D.Grade == 'LGG').sum()}** LGG")

if page == "Overview":
    page_overview(D, HAS_FEAT)
elif page == "Slice Viewer":
    page_slices(D)
elif page == "Tumour Atlas":
    page_atlas(D)
elif page == "Feature Explorer":
    page_features(D, HAS_FEAT)
elif page == "Tumour Phenotypes":
    page_phenotypes(D, HAS_FEAT)
elif page == "Intensity Analysis":
    page_intensity(D, HAS_FEAT)
elif page == "Survival Analysis":
    page_survival(D, HAS_FEAT)
elif page == "Preprocessing":
    page_preprocessing(D)
elif page == "Patch Planning":
    page_patch(D, HAS_FEAT)
elif page == "Data Quality":
    page_quality(D, HAS_FEAT)
else:
    page_split(D)