"""
ImpactSense - Milestone 3 & 4: Model Training, Evaluation & Explainability
Week 3–5: Baseline → Advanced models, cross-validation, SHAP, confusion matrix
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib, os, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.preprocessing import label_binarize

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not installed. Run: pip install xgboost")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️  SHAP not installed. Run: pip install shap")

OUTPUT_DIR  = "outputs/"
DATA_PATH   = "data/earthquake_features.csv"
MODEL_DIR   = "models/"

FEATURE_COLS = [
    'magnitude', 'depth', 'latitude', 'longitude',
    'log_energy', 'fault_proximity_score', 'zone_risk_score',
    'composite_risk', 'depth_zone_enc'
]
TARGET = 'risk_label'
CLASS_NAMES = ['Low', 'Moderate', 'High', 'Critical']


# ─────────────────────────────────────────────
# STEP 1: LOAD & SPLIT DATA
# ─────────────────────────────────────────────
def load_and_split():
    print("=" * 60)
    print("  IMPACTSENSE — Milestone 3 & 4: Model Training")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    print(f"\n✅ Using features: {feature_cols}")

    X = df[feature_cols].fillna(0)
    y = df[TARGET].fillna(0).astype(int)

    # Clip labels to valid range
    y = y.clip(0, len(CLASS_NAMES) - 1)

    print(f"\n📊 Class distribution:")
    for i, name in enumerate(CLASS_NAMES):
        cnt = (y == i).sum()
        print(f"   {name}: {cnt:,} ({cnt/len(y)*100:.1f}%)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n✂️  Train: {len(X_train):,}  |  Test: {len(X_test):,}")
    return X_train, X_test, y_train, y_test, feature_cols


# ─────────────────────────────────────────────
# STEP 2: TRAIN ALL MODELS
# ─────────────────────────────────────────────
def build_models():
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=42, class_weight='balanced'
        ),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=8, random_state=42, class_weight='balanced'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42,
            n_jobs=-1, class_weight='balanced'
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42
        ),
    }
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBClassifier(
            n_estimators=200, learning_rate=0.08, max_depth=6,
            random_state=42, use_label_encoder=False,
            eval_metric='mlogloss', n_jobs=-1
        )
    return models


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_cols):
    print("\n" + "─" * 60)
    print("  STEP 2: Training & Evaluating Models")
    print("─" * 60)

    models = build_models()
    results = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    os.makedirs(MODEL_DIR, exist_ok=True)

    for name, model in models.items():
        print(f"\n  🤖 Training: {name}")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        pre = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=skf,
                                    scoring='accuracy', n_jobs=-1)

        results[name] = {
            'model': model,
            'y_pred': y_pred,
            'accuracy': acc,
            'f1_score': f1,
            'precision': pre,
            'recall': rec,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
        }

        print(f"     Accuracy : {acc:.4f}")
        print(f"     F1 Score : {f1:.4f}")
        print(f"     CV Acc   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        joblib.dump(model, f"{MODEL_DIR}{name.replace(' ', '_')}.pkl")

    return results


# ─────────────────────────────────────────────
# STEP 3: VISUALIZE RESULTS
# ─────────────────────────────────────────────
def plot_model_comparison(results: dict):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor='#0d1b2a')
    fig.suptitle('ImpactSense — Model Comparison', fontsize=18,
                 color='white', fontweight='bold')

    model_names = list(results.keys())
    metrics = ['accuracy', 'f1_score', 'precision', 'recall']
    colors = ['#e63946', '#457b9d', '#52b788', '#f4a261']

    title_kw  = dict(color='white', fontsize=12, fontweight='bold')
    label_kw  = dict(color='#cdd6f4', fontsize=9)

    # ── Bar chart: all metrics ──
    ax = axes[0]
    x = np.arange(len(model_names))
    w = 0.18
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [results[n][metric] for n in model_names]
        bars = ax.bar(x + i*w, vals, w, label=metric.replace('_', ' ').title(),
                      color=color, alpha=0.85, edgecolor='black')
    ax.set_xticks(x + w*1.5)
    ax.set_xticklabels([n.replace(' ', '\n') for n in model_names],
                       color='#cdd6f4', fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title('Model Metrics', **title_kw)
    ax.set_ylabel('Score', **label_kw)
    ax.set_facecolor('#1e2d40')
    ax.tick_params(colors='#cdd6f4')
    ax.legend(facecolor='#1e2d40', labelcolor='white', fontsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor('#2d3f55')

    # ── CV scores with error bars ──
    ax2 = axes[1]
    cv_means = [results[n]['cv_mean'] for n in model_names]
    cv_stds  = [results[n]['cv_std']  for n in model_names]
    bar_colors = ['#e63946', '#457b9d', '#52b788', '#f4a261', '#9d4edd'][:len(model_names)]
    bars = ax2.barh(model_names, cv_means, xerr=cv_stds, color=bar_colors,
                    alpha=0.85, edgecolor='black', capsize=4,
                    error_kw=dict(ecolor='white', lw=1.5))
    for bar, val in zip(bars, cv_means):
        ax2.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                 f'{val:.3f}', va='center', color='white', fontsize=9)
    ax2.set_xlim(0, 1.05)
    ax2.set_title('5-Fold Cross-Validation Accuracy', **title_kw)
    ax2.set_xlabel('CV Accuracy', **label_kw)
    ax2.set_facecolor('#1e2d40')
    ax2.tick_params(colors='#cdd6f4')
    for spine in ax2.spines.values():
        spine.set_edgecolor('#2d3f55')

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}milestone3_model_comparison.png", dpi=150,
                bbox_inches='tight', facecolor='#0d1b2a')
    plt.show()
    print(f"💾 Saved → {OUTPUT_DIR}milestone3_model_comparison.png")


def plot_confusion_matrices(results: dict, y_test):
    n = len(results)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows), facecolor='#0d1b2a')
    axes = axes.flatten() if n > 1 else [axes]
    fig.suptitle('ImpactSense — Confusion Matrices', fontsize=18,
                 color='white', fontweight='bold')

    for idx, (name, res) in enumerate(results.items()):
        cm = confusion_matrix(y_test, res['y_pred'])
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

        ax = axes[idx]
        sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    ax=ax, linewidths=0.5, cbar=False,
                    annot_kws={'size': 11, 'weight': 'bold'})
        ax.set_title(f'{name}\nAcc: {res["accuracy"]:.3f}  F1: {res["f1_score"]:.3f}',
                     color='white', fontsize=11)
        ax.set_xlabel('Predicted', color='#cdd6f4', fontsize=9)
        ax.set_ylabel('Actual', color='#cdd6f4', fontsize=9)
        ax.tick_params(colors='#cdd6f4', labelsize=8)

    for j in range(idx+1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}milestone3_confusion_matrices.png", dpi=150,
                bbox_inches='tight', facecolor='#0d1b2a')
    plt.show()
    print(f"💾 Saved → {OUTPUT_DIR}milestone3_confusion_matrices.png")


def plot_feature_importance(results: dict, feature_cols: list):
    tree_models = {n: r for n, r in results.items()
                   if hasattr(r['model'], 'feature_importances_')}
    if not tree_models:
        print("⚠️  No tree-based models for feature importance.")
        return

    n = len(tree_models)
    fig, axes = plt.subplots(1, n, figsize=(8*n, 6), facecolor='#0d1b2a')
    if n == 1:
        axes = [axes]
    fig.suptitle('ImpactSense — Feature Importance', fontsize=18,
                 color='white', fontweight='bold')

    for ax, (name, res) in zip(axes, tree_models.items()):
        importances = res['model'].feature_importances_
        idx = np.argsort(importances)[::-1]
        sorted_features = [feature_cols[i] for i in idx]
        sorted_imp = importances[idx]

        colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(idx)))[::-1]
        ax.barh(sorted_features[::-1], sorted_imp[::-1],
                color=colors[::-1], edgecolor='black', alpha=0.85)
        ax.set_title(name, color='white', fontsize=12, fontweight='bold')
        ax.set_xlabel('Importance', color='#cdd6f4', fontsize=9)
        ax.set_facecolor('#1e2d40')
        ax.tick_params(colors='#cdd6f4', labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor('#2d3f55')

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}milestone4_feature_importance.png", dpi=150,
                bbox_inches='tight', facecolor='#0d1b2a')
    plt.show()
    print(f"💾 Saved → {OUTPUT_DIR}milestone4_feature_importance.png")


def plot_shap(results: dict, X_test: pd.DataFrame, feature_cols: list):
    if not SHAP_AVAILABLE:
        print("⚠️  Skipping SHAP (not installed)")
        return

    # Use best model (highest f1)
    best_name = max(results, key=lambda n: results[n]['f1_score'])
    best_model = results[best_name]['model']
    print(f"\n  🔍 SHAP Explainability on: {best_name}")

    try:
        explainer = shap.TreeExplainer(best_model)
        sample = X_test.sample(min(500, len(X_test)), random_state=42)
        shap_values = explainer.shap_values(sample)

        plt.figure(figsize=(10, 6), facecolor='#0d1b2a')
        if isinstance(shap_values, list):
            # Multi-class: use class 2 (High)
            sv = shap_values[2] if len(shap_values) > 2 else shap_values[0]
        else:
            sv = shap_values

        shap.summary_plot(sv, sample, feature_names=feature_cols,
                          plot_type='bar', show=False,
                          color=plt.cm.YlOrRd)
        plt.title(f'SHAP Feature Importance — {best_name}',
                  color='white', fontsize=14, fontweight='bold')
        plt.gcf().patch.set_facecolor('#0d1b2a')
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}milestone4_shap.png", dpi=150,
                    bbox_inches='tight', facecolor='#0d1b2a')
        plt.show()
        print(f"💾 Saved → {OUTPUT_DIR}milestone4_shap.png")
    except Exception as e:
        print(f"⚠️  SHAP plot failed: {e}")


def print_summary_table(results: dict):
    print("\n" + "=" * 70)
    print("  FINAL MODEL PERFORMANCE SUMMARY")
    print("=" * 70)
    print(f"{'Model':<22} {'Accuracy':>10} {'F1':>8} {'Precision':>11} {'Recall':>8} {'CV Acc':>8}")
    print("─" * 70)
    for name, res in results.items():
        print(f"{name:<22} {res['accuracy']:>10.4f} {res['f1_score']:>8.4f} "
              f"{res['precision']:>11.4f} {res['recall']:>8.4f} "
              f"{res['cv_mean']:>8.4f}")

    best = max(results, key=lambda n: results[n]['f1_score'])
    print("\n" + "─" * 70)
    print(f"  🏆 Best Model: {best}  (F1 = {results[best]['f1_score']:.4f})")
    print("=" * 70)

    # Save best model with a clear name
    joblib.dump(results[best]['model'], f"{MODEL_DIR}best_model.pkl")
    print(f"\n✅ Best model saved → {MODEL_DIR}best_model.pkl")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, feature_cols = load_and_split()
    results = train_and_evaluate(X_train, X_test, y_train, y_test, feature_cols)

    print_summary_table(results)
    plot_model_comparison(results)
    plot_confusion_matrices(results, y_test)
    plot_feature_importance(results, feature_cols)
    plot_shap(results, X_test, feature_cols)

    print("\n🎉 Milestones 3 & 4 Complete!\n")
