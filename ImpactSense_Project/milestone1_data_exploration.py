"""
ImpactSense - Milestone 1: Data Exploration & Cleaning
Week 1-2: Load dataset, explore features, clean data, visualize key variables
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
DATA_PATH = "data/earthquake_data.csv"   # Update path after downloading dataset
OUTPUT_DIR = "outputs/"

plt.style.use('seaborn-v0_8-darkgrid')
COLORS = {
    'primary': '#E63946',
    'secondary': '#457B9D',
    'accent': '#F4A261',
    'bg': '#1D3557',
    'light': '#A8DADC'
}


# ─────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load earthquake dataset and show basic info."""
    print("=" * 60)
    print("  IMPACTSENSE — Milestone 1: Data Exploration")
    print("=" * 60)

    df = pd.read_csv(path)
    print(f"\n✅ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print("\n📋 Columns:", list(df.columns))
    print("\n🔍 First 5 rows:")
    print(df.head())
    print("\n📊 Data types:")
    print(df.dtypes)
    return df


# ─────────────────────────────────────────────
# STEP 2: EXPLORE & CLEAN
# ─────────────────────────────────────────────
def explore_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "─" * 60)
    print("  STEP 2: Data Quality Check")
    print("─" * 60)

    # Missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({'Missing': missing, 'Percent (%)': missing_pct})
    print("\n🚨 Missing Values:\n", missing_df[missing_df['Missing'] > 0])

    # Duplicates
    dups = df.duplicated().sum()
    print(f"\n🔁 Duplicate rows: {dups}")
    df = df.drop_duplicates()

    # ── Standardize column names ──
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

    # ── Handle common column name variations ──
    rename_map = {
        'mag': 'magnitude',
        'lat': 'latitude',
        'lon': 'longitude',
        'long': 'longitude',
        'dep': 'depth',
        'place': 'location',
        'type': 'event_type',
        'time': 'datetime',
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # ── Filter to tectonic earthquakes only (if column exists) ──
    if 'event_type' in df.columns:
        df = df[df['event_type'].str.lower() == 'earthquake']
        print(f"\n🌍 After filtering to earthquakes: {len(df):,} rows")

    # ── Drop rows missing critical columns ──
    critical_cols = [c for c in ['magnitude', 'depth', 'latitude', 'longitude'] if c in df.columns]
    before = len(df)
    df = df.dropna(subset=critical_cols)
    print(f"\n🗑️  Dropped {before - len(df)} rows missing critical fields")

    # ── Remove physical impossibilities ──
    if 'magnitude' in df.columns:
        df = df[(df['magnitude'] >= 0) & (df['magnitude'] <= 10)]
    if 'depth' in df.columns:
        df = df[(df['depth'] >= 0) & (df['depth'] <= 700)]
    if 'latitude' in df.columns:
        df = df[(df['latitude'] >= -90) & (df['latitude'] <= 90)]
    if 'longitude' in df.columns:
        df = df[(df['longitude'] >= -180) & (df['longitude'] <= 180)]

    # ── Parse datetime ──
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
        df['year'] = df['datetime'].dt.year
        df['month'] = df['datetime'].dt.month

    # ── Fill remaining numeric NaN with median ──
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    print(f"\n✅ Clean dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print("\n📈 Descriptive Statistics:")
    print(df[critical_cols].describe().round(3))

    return df


# ─────────────────────────────────────────────
# STEP 3: VISUALIZE KEY VARIABLES
# ─────────────────────────────────────────────
def visualize(df: pd.DataFrame):
    print("\n" + "─" * 60)
    print("  STEP 3: Visualizations")
    print("─" * 60)

    fig = plt.figure(figsize=(18, 14), facecolor='#0d1b2a')
    fig.suptitle('ImpactSense — Earthquake Data Exploration',
                 fontsize=22, color='white', fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    label_kw = dict(color='#cdd6f4', fontsize=10)
    title_kw = dict(color='white', fontsize=12, fontweight='bold', pad=10)

    # ── 1. Magnitude Distribution ──
    ax1 = fig.add_subplot(gs[0, 0])
    if 'magnitude' in df.columns:
        ax1.hist(df['magnitude'], bins=40, color=COLORS['primary'],
                 edgecolor='black', alpha=0.85)
        ax1.axvline(df['magnitude'].median(), color=COLORS['accent'],
                    linestyle='--', linewidth=2, label=f"Median: {df['magnitude'].median():.1f}")
        ax1.legend(fontsize=9, facecolor='#1e2d40', labelcolor='white')
    ax1.set_title('Magnitude Distribution', **title_kw)
    ax1.set_xlabel('Magnitude', **label_kw)
    ax1.set_ylabel('Count', **label_kw)
    ax1.set_facecolor('#1e2d40')
    ax1.tick_params(colors='#cdd6f4')
    for spine in ax1.spines.values():
        spine.set_edgecolor('#2d3f55')

    # ── 2. Depth Distribution ──
    ax2 = fig.add_subplot(gs[0, 1])
    if 'depth' in df.columns:
        ax2.hist(df['depth'], bins=40, color=COLORS['secondary'],
                 edgecolor='black', alpha=0.85)
        ax2.axvline(df['depth'].median(), color=COLORS['accent'],
                    linestyle='--', linewidth=2, label=f"Median: {df['depth'].median():.1f} km")
        ax2.legend(fontsize=9, facecolor='#1e2d40', labelcolor='white')
    ax2.set_title('Depth Distribution', **title_kw)
    ax2.set_xlabel('Depth (km)', **label_kw)
    ax2.set_ylabel('Count', **label_kw)
    ax2.set_facecolor('#1e2d40')
    ax2.tick_params(colors='#cdd6f4')
    for spine in ax2.spines.values():
        spine.set_edgecolor('#2d3f55')

    # ── 3. Magnitude vs Depth Scatter ──
    ax3 = fig.add_subplot(gs[0, 2])
    if 'magnitude' in df.columns and 'depth' in df.columns:
        sc = ax3.scatter(df['depth'], df['magnitude'],
                         alpha=0.3, s=8, c=df['magnitude'],
                         cmap='YlOrRd', vmin=0, vmax=9)
        plt.colorbar(sc, ax=ax3, label='Magnitude').ax.yaxis.label.set_color('white')
    ax3.set_title('Magnitude vs Depth', **title_kw)
    ax3.set_xlabel('Depth (km)', **label_kw)
    ax3.set_ylabel('Magnitude', **label_kw)
    ax3.set_facecolor('#1e2d40')
    ax3.tick_params(colors='#cdd6f4')
    for spine in ax3.spines.values():
        spine.set_edgecolor('#2d3f55')

    # ── 4. Global Earthquake Map ──
    ax4 = fig.add_subplot(gs[1, :])
    if 'latitude' in df.columns and 'longitude' in df.columns:
        sizes = df['magnitude'] ** 2.5 if 'magnitude' in df.columns else 5
        colors_map = df['magnitude'] if 'magnitude' in df.columns else COLORS['primary']
        sc2 = ax4.scatter(df['longitude'], df['latitude'],
                          c=colors_map, cmap='YlOrRd',
                          s=sizes, alpha=0.4, vmin=0, vmax=9)
        cb = plt.colorbar(sc2, ax=ax4, orientation='vertical', pad=0.01)
        cb.set_label('Magnitude', color='white')
        cb.ax.yaxis.set_tick_params(color='white')
        plt.setp(cb.ax.yaxis.get_ticklabels(), color='white')
    ax4.set_title('Global Earthquake Distribution (Lat/Lon)', **title_kw)
    ax4.set_xlabel('Longitude', **label_kw)
    ax4.set_ylabel('Latitude', **label_kw)
    ax4.set_facecolor('#0a0f1a')
    ax4.tick_params(colors='#cdd6f4')
    for spine in ax4.spines.values():
        spine.set_edgecolor('#2d3f55')
    ax4.set_xlim(-180, 180)
    ax4.set_ylim(-90, 90)
    ax4.axhline(0, color='#445566', linewidth=0.5)
    ax4.axvline(0, color='#445566', linewidth=0.5)

    # ── 5. Earthquakes per Year ──
    ax5 = fig.add_subplot(gs[2, 0])
    if 'year' in df.columns:
        yearly = df.groupby('year').size()
        ax5.bar(yearly.index, yearly.values, color=COLORS['light'],
                edgecolor='black', alpha=0.85)
    ax5.set_title('Earthquakes per Year', **title_kw)
    ax5.set_xlabel('Year', **label_kw)
    ax5.set_ylabel('Count', **label_kw)
    ax5.set_facecolor('#1e2d40')
    ax5.tick_params(colors='#cdd6f4', axis='x', rotation=45)
    for spine in ax5.spines.values():
        spine.set_edgecolor('#2d3f55')

    # ── 6. Magnitude by Depth Zone ──
    ax6 = fig.add_subplot(gs[2, 1])
    if 'depth' in df.columns and 'magnitude' in df.columns:
        bins = [0, 70, 300, 700]
        labels = ['Shallow\n(0-70km)', 'Intermediate\n(70-300km)', 'Deep\n(300-700km)']
        df_tmp = df.copy()
        df_tmp['depth_zone'] = pd.cut(df_tmp['depth'], bins=bins, labels=labels)
        zone_data = [df_tmp[df_tmp['depth_zone'] == z]['magnitude'].dropna().values for z in labels]
        bp = ax6.boxplot(zone_data, labels=labels, patch_artist=True,
                         medianprops=dict(color=COLORS['accent'], linewidth=2))
        palette = [COLORS['primary'], COLORS['secondary'], COLORS['light']]
        for patch, color in zip(bp['boxes'], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
    ax6.set_title('Magnitude by Depth Zone', **title_kw)
    ax6.set_ylabel('Magnitude', **label_kw)
    ax6.set_facecolor('#1e2d40')
    ax6.tick_params(colors='#cdd6f4')
    for spine in ax6.spines.values():
        spine.set_edgecolor('#2d3f55')

    # ── 7. Correlation Heatmap ──
    ax7 = fig.add_subplot(gs[2, 2])
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    key_cols = [c for c in ['magnitude', 'depth', 'latitude', 'longitude'] if c in num_cols]
    if len(key_cols) >= 2:
        corr = df[key_cols].corr()
        sns.heatmap(corr, ax=ax7, annot=True, fmt='.2f', cmap='coolwarm',
                    linewidths=0.5, annot_kws={'size': 9},
                    cbar_kws={'shrink': 0.8})
        ax7.set_title('Feature Correlation', **title_kw)
        ax7.tick_params(colors='#cdd6f4', labelsize=8)

    plt.savefig(f"{OUTPUT_DIR}milestone1_exploration.png", dpi=150,
                bbox_inches='tight', facecolor='#0d1b2a')
    plt.show()
    print(f"\n💾 Saved → {OUTPUT_DIR}milestone1_exploration.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_data(DATA_PATH)
    df_clean = explore_and_clean(df)

    # Save cleaned data for next milestone
    df_clean.to_csv("data/earthquake_clean.csv", index=False)
    print("\n✅ Cleaned data saved → data/earthquake_clean.csv")

    visualize(df_clean)
    print("\n🎉 Milestone 1 Complete!\n")
