"""
ImpactSense - Milestone 2: Feature Engineering
Week 2: Normalize data, create geospatial clusters, engineer impact labels
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = "outputs/"
DATA_IN    = "data/earthquake_clean.csv"
DATA_OUT   = "data/earthquake_features.csv"


# ─────────────────────────────────────────────
# HELPER: Haversine distance to nearest fault
# (simplified — uses reference fault-line points)
# ─────────────────────────────────────────────
MAJOR_FAULT_CENTERS = [
    (36.0, 140.0),   # Japan Trench
    (0.0, 125.0),    # Sulawesi
    (-35.0, -70.0),  # Chilean Subduction
    (38.0, -122.0),  # San Andreas
    (28.0, 84.0),    # Himalayan front
]

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def min_fault_distance(lat, lon):
    return min(haversine(lat, lon, fc[0], fc[1]) for fc in MAJOR_FAULT_CENTERS)


# ─────────────────────────────────────────────
# STEP 1: LOAD CLEANED DATA
# ─────────────────────────────────────────────
def load_clean_data() -> pd.DataFrame:
    print("=" * 60)
    print("  IMPACTSENSE — Milestone 2: Feature Engineering")
    print("=" * 60)
    df = pd.read_csv(DATA_IN)
    print(f"\n✅ Loaded clean data: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────────
# STEP 2: ENGINEER FEATURES
# ─────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "─" * 60)
    print("  STEP 2: Feature Engineering")
    print("─" * 60)

    # ── Depth zones ──
    df['depth_zone'] = pd.cut(
        df['depth'],
        bins=[0, 70, 300, 700],
        labels=['shallow', 'intermediate', 'deep']
    ).astype(str)
    print("  ✔ depth_zone created")

    # ── Fault proximity score ──
    print("  ⏳ Computing fault proximity (may take a moment)...")
    df['fault_distance_km'] = df.apply(
        lambda r: min_fault_distance(r['latitude'], r['longitude']), axis=1
    )
    # Invert so closer = higher risk score
    max_dist = df['fault_distance_km'].max()
    df['fault_proximity_score'] = 1 - (df['fault_distance_km'] / max_dist)
    print("  ✔ fault_proximity_score created")

    # ── Energy proxy (Gutenberg–Richter relation) ──
    if 'magnitude' in df.columns:
        df['log_energy'] = 1.5 * df['magnitude'] + 4.8   # log10 of energy in Joules
        df['energy_joules'] = 10 ** df['log_energy']
        print("  ✔ log_energy / energy_joules created")

    # ── Geospatial KMeans clusters (seismic zones) ──
    coords = df[['latitude', 'longitude']].values
    n_clusters = 10
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['seismic_zone'] = kmeans.fit_predict(coords).astype(str)
    print(f"  ✔ seismic_zone created ({n_clusters} clusters via KMeans)")

    # ── Location risk score per seismic zone ──
    zone_risk = df.groupby('seismic_zone')['magnitude'].mean().rename('zone_risk_score')
    df = df.merge(zone_risk, on='seismic_zone', how='left')
    # Normalize 0–1
    df['zone_risk_score'] = (df['zone_risk_score'] - df['zone_risk_score'].min()) / \
                            (df['zone_risk_score'].max() - df['zone_risk_score'].min())
    print("  ✔ zone_risk_score created")

    # ── Composite Risk Score ──
    df['composite_risk'] = (
        0.45 * (df['magnitude'] / 10) +
        0.25 * df['fault_proximity_score'] +
        0.20 * df['zone_risk_score'] +
        0.10 * (1 - df['depth'] / 700)   # shallow = higher risk
    )
    print("  ✔ composite_risk created")

    # ── Target: Risk Category (Classification) ──
    df['risk_category'] = pd.cut(
        df['magnitude'],
        bins=[0, 3, 5, 7, 10],
        labels=['Low', 'Moderate', 'High', 'Critical']
    )
    # Numeric version
    risk_map = {'Low': 0, 'Moderate': 1, 'High': 2, 'Critical': 3}
    df['risk_label'] = df['risk_category'].map(risk_map)
    print("  ✔ risk_category / risk_label (target) created")

    print(f"\n  Risk category distribution:")
    print(df['risk_category'].value_counts().sort_index())

    return df


# ─────────────────────────────────────────────
# STEP 3: SCALE FEATURES
# ─────────────────────────────────────────────
def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "─" * 60)
    print("  STEP 3: Scaling Numeric Features")
    print("─" * 60)

    scale_cols = [c for c in [
        'magnitude', 'depth', 'latitude', 'longitude',
        'log_energy', 'fault_proximity_score',
        'zone_risk_score', 'composite_risk'
    ] if c in df.columns]

    scaler = StandardScaler()
    scaled_vals = scaler.fit_transform(df[scale_cols])
    scaled_df = pd.DataFrame(scaled_vals,
                             columns=[f'{c}_scaled' for c in scale_cols],
                             index=df.index)
    df = pd.concat([df, scaled_df], axis=1)
    print(f"  ✔ Scaled {len(scale_cols)} features (StandardScaler)")

    # ── Label encode categorical ──
    if 'depth_zone' in df.columns:
        le = LabelEncoder()
        df['depth_zone_enc'] = le.fit_transform(df['depth_zone'].astype(str))
        print("  ✔ depth_zone label-encoded")

    return df


# ─────────────────────────────────────────────
# STEP 4: VISUALIZE ENGINEERED FEATURES
# ─────────────────────────────────────────────
def visualize_features(df: pd.DataFrame):
    fig = plt.figure(figsize=(18, 10), facecolor='#0d1b2a')
    fig.suptitle('ImpactSense — Engineered Features Overview',
                 fontsize=20, color='white', fontweight='bold', y=0.99)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
    title_kw = dict(color='white', fontsize=12, fontweight='bold', pad=8)
    label_kw = dict(color='#cdd6f4', fontsize=9)

    def style_ax(ax):
        ax.set_facecolor('#1e2d40')
        ax.tick_params(colors='#cdd6f4', labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor('#2d3f55')

    # 1. Risk Category Pie
    ax1 = fig.add_subplot(gs[0, 0])
    risk_counts = df['risk_category'].value_counts().sort_index()
    colors = ['#52b788', '#f4a261', '#e63946', '#9d0208']
    wedges, texts, autotexts = ax1.pie(
        risk_counts, labels=risk_counts.index,
        autopct='%1.1f%%', startangle=140,
        colors=colors,
        textprops={'color': 'white', 'fontsize': 9},
        wedgeprops={'edgecolor': '#0d1b2a', 'linewidth': 1.5}
    )
    for t in autotexts:
        t.set_color('white')
    ax1.set_title('Risk Category Distribution', **title_kw)
    ax1.set_facecolor('#1e2d40')

    # 2. Composite Risk Distribution
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(df['composite_risk'], bins=40, color='#e63946', edgecolor='black', alpha=0.85)
    ax2.set_title('Composite Risk Score', **title_kw)
    ax2.set_xlabel('Risk Score', **label_kw)
    ax2.set_ylabel('Count', **label_kw)
    style_ax(ax2)

    # 3. Fault Proximity vs Magnitude
    ax3 = fig.add_subplot(gs[0, 2])
    sc = ax3.scatter(df['fault_proximity_score'], df['magnitude'],
                     c=df['risk_label'], cmap='YlOrRd',
                     alpha=0.3, s=8)
    plt.colorbar(sc, ax=ax3, label='Risk Label').ax.yaxis.label.set_color('white')
    ax3.set_title('Fault Proximity vs Magnitude', **title_kw)
    ax3.set_xlabel('Fault Proximity Score', **label_kw)
    ax3.set_ylabel('Magnitude', **label_kw)
    style_ax(ax3)

    # 4. Seismic Zones Map
    ax4 = fig.add_subplot(gs[1, :2])
    scatter = ax4.scatter(df['longitude'], df['latitude'],
                          c=df['seismic_zone'].astype(int),
                          cmap='tab10', alpha=0.4, s=6)
    ax4.set_title('KMeans Seismic Zones (10 Clusters)', **title_kw)
    ax4.set_xlabel('Longitude', **label_kw)
    ax4.set_ylabel('Latitude', **label_kw)
    ax4.set_xlim(-180, 180)
    ax4.set_ylim(-90, 90)
    ax4.set_facecolor('#0a0f1a')
    ax4.tick_params(colors='#cdd6f4')
    for spine in ax4.spines.values():
        spine.set_edgecolor('#2d3f55')

    # 5. Depth Zone Risk
    ax5 = fig.add_subplot(gs[1, 2])
    zone_mag = df.groupby('depth_zone')['magnitude'].mean().sort_values(ascending=False)
    bar_colors = ['#e63946', '#f4a261', '#52b788']
    ax5.barh(zone_mag.index, zone_mag.values, color=bar_colors, edgecolor='black', alpha=0.85)
    ax5.set_title('Avg Magnitude by Depth Zone', **title_kw)
    ax5.set_xlabel('Avg Magnitude', **label_kw)
    style_ax(ax5)

    plt.savefig(f"{OUTPUT_DIR}milestone2_features.png", dpi=150,
                bbox_inches='tight', facecolor='#0d1b2a')
    plt.show()
    print(f"\n💾 Saved → {OUTPUT_DIR}milestone2_features.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_clean_data()
    df = engineer_features(df)
    df = scale_features(df)

    df.to_csv(DATA_OUT, index=False)
    print(f"\n✅ Feature dataset saved → {DATA_OUT}")
    print(f"   Total features: {df.shape[1]}")

    visualize_features(df)
    print("\n🎉 Milestone 2 Complete!\n")
