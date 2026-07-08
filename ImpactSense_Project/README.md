# 🌍 ImpactSense — Earthquake Impact Prediction

> AI-powered machine learning system that predicts earthquake risk levels using geophysical and geospatial features.

---

## 📁 Project Structure

```
ImpactSense/
├── data/
│   ├── earthquake_data.csv        ← Place your downloaded dataset here
│   ├── earthquake_clean.csv       ← Auto-generated after Milestone 1
│   └── earthquake_features.csv   ← Auto-generated after Milestone 2
├── models/
│   ├── best_model.pkl             ← Auto-saved best model
│   └── *.pkl                      ← All trained models
├── outputs/
│   ├── milestone1_exploration.png
│   ├── milestone2_features.png
│   ├── milestone3_model_comparison.png
│   ├── milestone3_confusion_matrices.png
│   ├── milestone4_feature_importance.png
│   └── milestone4_shap.png
│
├── milestone1_data_exploration.py
├── milestone2_feature_engineering.py
├── milestone3_4_model_training.py
├── milestone5_6_ui.py
├── requirements.txt
└── README.md
```

---

## 🗂️ Dataset

### Recommended Kaggle Datasets (pick one):

| Dataset | Link | Description |
|---|---|---|
| **Earthquake Dataset (Warcoder)** | https://www.kaggle.com/datasets/warcoder/earthquake-dataset | Good general dataset with magnitude, depth, lat/lon |
| **All Earthquakes 1990–2023** | https://www.kaggle.com/datasets/alessandrolobello/the-ultimate-earthquake-dataset-from-1990-2023 | Large comprehensive dataset |
| **Earthquake Alert Dataset** | https://www.kaggle.com/datasets/ahmeduzaki/earthquake-alert-prediction-dataset | Includes alert/damage levels |

**Steps to download:**
1. Create a free account at https://www.kaggle.com
2. Open any of the links above
3. Click **Download** → save the CSV as `data/earthquake_data.csv`

**Required columns** (the code auto-renames common variations):
- `magnitude` / `mag`
- `depth`
- `latitude` / `lat`
- `longitude` / `lon` / `long`

---

## ⚙️ Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Running the Project (Milestone by Milestone)

### Milestone 1 — Data Exploration & Cleaning
```bash
python milestone1_data_exploration.py
```
**Output:** `data/earthquake_clean.csv`, `outputs/milestone1_exploration.png`

---

### Milestone 2 — Feature Engineering
```bash
python milestone2_feature_engineering.py
```
**Output:** `data/earthquake_features.csv`, `outputs/milestone2_features.png`

---

### Milestone 3 & 4 — Model Training & Evaluation
```bash
python milestone3_4_model_training.py
```
**Output:**
- `models/*.pkl` — all trained models
- `outputs/milestone3_model_comparison.png`
- `outputs/milestone3_confusion_matrices.png`
- `outputs/milestone4_feature_importance.png`
- `outputs/milestone4_shap.png`

---

### Milestone 5 & 6 — Streamlit Web UI
```bash
streamlit run milestone5_6_ui.py
```
Opens at `http://localhost:8501` — Interactive risk predictor with:
- Magnitude, depth, lat/lon sliders
- Risk gauge visualization
- Probability bars per category
- Live map of earthquake location

---

## 📊 Models Trained

| Model | Type |
|---|---|
| Logistic Regression | Baseline classifier |
| Decision Tree | Interpretable baseline |
| Random Forest | Ensemble — robust |
| Gradient Boosting | Advanced ensemble |
| XGBoost | Best performance (usually) |

**Target:** `risk_label` — 4-class classification
- `0` = Low (Magnitude < 3)
- `1` = Moderate (3–5)
- `2` = High (5–7)
- `3` = Critical (> 7)

---

## 📈 Evaluation Metrics

- **Accuracy** — overall correct predictions
- **F1-Score (weighted)** — handles class imbalance
- **Precision / Recall** — per-class performance
- **Confusion Matrix** — true vs predicted classes
- **5-fold Cross-Validation** — model generalization
- **Feature Importance** — which inputs matter most
- **SHAP Values** — model explainability

---

## ✨ Engineered Features

| Feature | Description |
|---|---|
| `log_energy` | Seismic energy proxy (Gutenberg-Richter) |
| `fault_proximity_score` | Closeness to major fault lines (0–1) |
| `zone_risk_score` | Historical risk per KMeans cluster |
| `composite_risk` | Weighted combination of risk signals |
| `depth_zone_enc` | Encoded: shallow / intermediate / deep |
| `seismic_zone` | KMeans geographic cluster (10 zones) |

---

## 👥 Team / Submission Info

- **Project:** ImpactSense — Earthquake Impact Prediction
- **Course:** [Your course name here]
- **Dataset Source:** Kaggle
- **Tech Stack:** Python, Scikit-learn, XGBoost, SHAP, Streamlit, Matplotlib
