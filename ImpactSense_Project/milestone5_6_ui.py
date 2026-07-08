"""
ImpactSense - Milestone 5 & 6: Streamlit UI
Week 6: Interactive earthquake impact predictor web app
Run with: streamlit run milestone5_6_ui.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ImpactSense — Earthquake Risk Predictor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}
.main { background: #0d1b2a; }

.hero-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #e63946, #f4a261);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #a8dadc;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}
.metric-card {
    background: linear-gradient(135deg, #1e2d40, #162033);
    border: 1px solid #2d3f55;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.risk-badge {
    font-size: 2.2rem;
    font-weight: 700;
    padding: 1rem 2rem;
    border-radius: 16px;
    display: inline-block;
    margin: 0.5rem 0;
    letter-spacing: 1px;
}
.risk-Low      { background:#1a472a; color:#52b788; border:2px solid #52b788; }
.risk-Moderate { background:#4a3000; color:#f4a261; border:2px solid #f4a261; }
.risk-High     { background:#4a0a0f; color:#e63946; border:2px solid #e63946; }
.risk-Critical { background:#2a0000; color:#ff006e; border:2px solid #ff006e;
                 animation: pulse 1s infinite alternate; }
@keyframes pulse { from { box-shadow: 0 0 0 #ff006e; }
                   to   { box-shadow: 0 0 20px #ff006e55; } }

.info-box {
    background: #1e2d40;
    border-left: 4px solid #457b9d;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
    color: #cdd6f4;
    font-size: 0.92rem;
}
.section-header {
    color: #a8dadc;
    font-size: 1.15rem;
    font-weight: 600;
    border-bottom: 2px solid #2d3f55;
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
CLASS_NAMES   = ['Low', 'Moderate', 'High', 'Critical']
FEATURE_COLS  = [
    'magnitude', 'depth', 'latitude', 'longitude',
    'log_energy', 'fault_proximity_score', 'zone_risk_score',
    'composite_risk', 'depth_zone_enc'
]
MAJOR_FAULT_CENTERS = [
    (36.0, 140.0), (0.0, 125.0), (-35.0, -70.0),
    (38.0, -122.0), (28.0, 84.0),
]
RISK_ADVICE = {
    'Low':      ("🟢 Low Risk",      "Minor or no damage expected. No immediate action required. Standard monitoring recommended."),
    'Moderate': ("🟡 Moderate Risk", "Possible minor structural damage. Local authorities should be on alert. Check buildings in older districts."),
    'High':     ("🔴 High Risk",     "Significant structural damage likely. Activate emergency response teams. Evacuate vulnerable structures."),
    'Critical': ("🚨 Critical Risk", "Catastrophic damage highly probable. Immediate mass evacuation. Deploy all emergency resources NOW."),
}

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def min_fault_distance(lat, lon):
    return min(haversine(lat, lon, fc[0], fc[1]) for fc in MAJOR_FAULT_CENTERS)

def compute_features(mag, depth, lat, lon):
    log_energy = 1.5 * mag + 4.8
    fault_dist = min_fault_distance(lat, lon)
    fault_proximity = 1 - (fault_dist / 15000)   # max ~15000 km
    fault_proximity = max(0, min(1, fault_proximity))
    zone_risk = (mag / 10) * 0.7 + fault_proximity * 0.3
    composite = 0.45*(mag/10) + 0.25*fault_proximity + 0.20*zone_risk + 0.10*(1-depth/700)
    depth_enc  = 0 if depth < 70 else (1 if depth < 300 else 2)
    return {
        'magnitude': mag, 'depth': depth,
        'latitude': lat, 'longitude': lon,
        'log_energy': log_energy,
        'fault_proximity_score': fault_proximity,
        'zone_risk_score': zone_risk,
        'composite_risk': composite,
        'depth_zone_enc': depth_enc
    }

@st.cache_resource
def load_model():
    path = "models/best_model.pkl"
    if os.path.exists(path):
        return joblib.load(path)
    return None

def simple_predict(features: dict) -> tuple[str, float]:
    """Fallback rule-based predictor when no trained model is available."""
    score = features['composite_risk']
    if   score < 0.25: return 'Low',      score
    elif score < 0.50: return 'Moderate', score
    elif score < 0.75: return 'High',     score
    else:              return 'Critical', score

def make_prediction(features: dict):
    model = load_model()
    if model:
        df_in = pd.DataFrame([features])[FEATURE_COLS]
        pred = model.predict(df_in)[0]
        risk = CLASS_NAMES[int(pred)]
        prob = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(df_in)[0]
            prob  = {CLASS_NAMES[i]: float(proba[i]) for i in range(len(CLASS_NAMES))}
        return risk, prob, True
    else:
        risk, score = simple_predict(features)
        prob = {c: 0.05 for c in CLASS_NAMES}
        prob[risk] = 0.75
        return risk, prob, False


def draw_gauge(score: float):
    fig, ax = plt.subplots(figsize=(5, 3), facecolor='#0d1b2a')
    ax.set_facecolor('#0d1b2a')

    zones = [
        (0.00, 0.25, '#52b788', 'Low'),
        (0.25, 0.50, '#f4a261', 'Moderate'),
        (0.50, 0.75, '#e63946', 'High'),
        (0.75, 1.00, '#9d0208', 'Critical'),
    ]
    for start, end, color, label in zones:
        theta = np.linspace(np.pi * (1 - start), np.pi * (1 - end), 100)
        r_outer, r_inner = 1.0, 0.65
        x = np.concatenate([r_outer*np.cos(theta), r_inner*np.cos(theta[::-1])])
        y = np.concatenate([r_outer*np.sin(theta), r_inner*np.sin(theta[::-1])])
        ax.fill(x, y, color=color, alpha=0.85)

    needle_angle = np.pi * (1 - score)
    needle_x = [0, 0.75 * np.cos(needle_angle)]
    needle_y = [0, 0.75 * np.sin(needle_angle)]
    ax.plot(needle_x, needle_y, color='white', linewidth=3, zorder=5)
    ax.add_patch(plt.Circle((0, 0), 0.06, color='white', zorder=6))

    ax.text(0, -0.2, f'Risk: {score:.2f}', ha='center', va='center',
            color='white', fontsize=14, fontweight='bold')
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.4, 1.15)
    ax.axis('off')
    return fig

def draw_probability_bars(prob: dict):
    fig, ax = plt.subplots(figsize=(6, 3), facecolor='#0d1b2a')
    ax.set_facecolor('#1e2d40')

    colors = ['#52b788', '#f4a261', '#e63946', '#9d0208']
    labels = list(prob.keys())
    values = list(prob.values())

    bars = ax.barh(labels, values, color=colors, edgecolor='black',
                   alpha=0.85, height=0.5)
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f'{val*100:.1f}%', va='center', color='white', fontsize=10,
                fontweight='bold')
    ax.set_xlim(0, 1.15)
    ax.set_xlabel('Probability', color='#cdd6f4', fontsize=9)
    ax.set_title('Risk Category Probabilities', color='white', fontsize=11,
                 fontweight='bold')
    ax.tick_params(colors='#cdd6f4')
    for spine in ax.spines.values():
        spine.set_edgecolor('#2d3f55')

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌍 ImpactSense")
    st.markdown("**Earthquake Impact Predictor**")
    st.markdown("---")

    st.markdown('<p class="section-header">📍 Location</p>', unsafe_allow_html=True)
    latitude  = st.slider("Latitude",  -90.0, 90.0,  35.7,  0.1)
    longitude = st.slider("Longitude", -180.0, 180.0, 139.7, 0.1)

    st.markdown('<p class="section-header">⚡ Seismic Parameters</p>', unsafe_allow_html=True)
    magnitude = st.slider("Magnitude (Richter)", 0.0, 10.0, 6.5, 0.1)
    depth     = st.slider("Depth (km)",           0.0, 700.0, 30.0, 1.0)

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Risk", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("""
    <div class='info-box'>
    <b>📌 Depth Zones</b><br>
    🟢 Shallow: 0–70 km<br>
    🟡 Intermediate: 70–300 km<br>
    🔴 Deep: 300–700 km
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────
st.markdown('<h1 class="hero-title">🌍 ImpactSense</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">AI-powered Earthquake Impact & Risk Zone Prediction</p>',
            unsafe_allow_html=True)

col_info1, col_info2, col_info3, col_info4 = st.columns(4)
for col, label, val in zip(
    [col_info1, col_info2, col_info3, col_info4],
    ["🌐 Latitude", "🌐 Longitude", "⚡ Magnitude", "📏 Depth"],
    [f"{latitude:.1f}°", f"{longitude:.1f}°", f"M {magnitude:.1f}", f"{depth:.0f} km"]
):
    with col:
        st.markdown(f"""
        <div class='metric-card'>
            <div style='color:#a8dadc;font-size:0.85rem'>{label}</div>
            <div style='color:white;font-size:1.5rem;font-weight:700'>{val}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

if predict_btn:
    with st.spinner("Analyzing seismic parameters..."):
        features = compute_features(magnitude, depth, latitude, longitude)
        risk, prob, model_used = make_prediction(features)

    label_text, advice_text = RISK_ADVICE[risk]

    # ── Result Row ──
    col_main, col_gauge = st.columns([1, 1])

    with col_main:
        st.markdown(f"""
        <div style='text-align:center; padding:2rem 1rem;
                    background:linear-gradient(135deg,#1e2d40,#162033);
                    border-radius:16px; border:1px solid #2d3f55;'>
            <div style='color:#a8dadc;font-size:1rem;margin-bottom:0.5rem'>
                PREDICTED RISK LEVEL
            </div>
            <div class='risk-badge risk-{risk}'>{label_text}</div>
            <div style='color:#cdd6f4;margin-top:1rem;font-size:0.95rem;
                        max-width:320px;margin-left:auto;margin-right:auto'>
                {advice_text}
            </div>
            <div style='color:#445566;font-size:0.8rem;margin-top:1rem'>
                {"🤖 ML Model" if model_used else "📐 Rule-based estimator"}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_gauge:
        fig_gauge = draw_gauge(features['composite_risk'])
        st.pyplot(fig_gauge, use_container_width=True)

    st.markdown("---")

    # ── Probability bars + feature table ──
    col_prob, col_feat = st.columns([1, 1])

    with col_prob:
        if prob:
            fig_prob = draw_probability_bars(prob)
            st.pyplot(fig_prob, use_container_width=True)

    with col_feat:
        st.markdown("**📊 Computed Feature Values**")
        feat_display = {
            'Log Energy (J)':           f"{features['log_energy']:.2f}",
            'Fault Proximity Score':    f"{features['fault_proximity_score']:.3f}",
            'Zone Risk Score':          f"{features['zone_risk_score']:.3f}",
            'Composite Risk':           f"{features['composite_risk']:.3f}",
            'Depth Zone':               ['Shallow', 'Intermediate', 'Deep'][int(features['depth_zone_enc'])],
        }
        for k, v in feat_display.items():
            col_a, col_b = st.columns([2, 1])
            col_a.markdown(f"<span style='color:#a8dadc'>{k}</span>", unsafe_allow_html=True)
            col_b.markdown(f"<span style='color:white;font-weight:600'>{v}</span>", unsafe_allow_html=True)

    # ── Map ──
    st.markdown("---")
    st.markdown("**📍 Earthquake Location**")
    map_df = pd.DataFrame({'lat': [latitude], 'lon': [longitude]})
    st.map(map_df, zoom=4)

else:
    st.markdown("""
    <div style='text-align:center;padding:4rem 2rem;
                background:linear-gradient(135deg,#1e2d40,#162033);
                border-radius:16px;border:1px dashed #2d3f55;'>
        <div style='font-size:3rem;margin-bottom:1rem'>🔮</div>
        <div style='color:#a8dadc;font-size:1.2rem;font-weight:600'>
            Adjust parameters in the sidebar, then click <b>Predict Risk</b>
        </div>
        <div style='color:#445566;margin-top:0.5rem;font-size:0.9rem'>
            Uses magnitude, depth, location & fault proximity to assess earthquake impact
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#445566;font-size:0.8rem;padding:0.5rem'>
    ImpactSense — AI Earthquake Impact Prediction &nbsp;|&nbsp;
    Built with Streamlit + Scikit-learn &nbsp;|&nbsp;
    For educational and planning purposes only
</div>
""", unsafe_allow_html=True)
