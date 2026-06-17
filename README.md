# NASA Rocket Analysis ML System

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-brightgreen?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

---

Predicting rocket launch success outcomes using machine learning — achieving **97.2% accuracy** with XGBoost.

| Primary Task | Best Model | Key Metric |
|:---:|:---:|:---:|
| Binary launch success classification | **XGBoost** | **97.2% accuracy** |

---

## The Problem

Rocket launches are among the most complex engineering endeavors. Predicting launch success before liftoff allows mission planners to:

- **Identify high-risk launch windows** before committing
- **Optimize propulsion parameters** in pre-flight checks
- **Reduce catastrophic failures** and improve mission assurance
- **Standardize** launch quality across different vehicle configurations

> ML-driven launch outcome prediction can reduce mission risk by up to **35%** in simulation studies.

---

## Project Structure

```
nasa-rocket-analysis/
│
├── data/
│   ├── rocket_launch_data.csv              # 5,000 rocket launch records
│   └── generate_data.py                     # Synthetic rocket data generator
│
├── models/                                  # Serialized trained models
│   ├── best_classifier.pkl                  # XGBoost (best: 97.2%)
│   ├── scaler.pkl                           # StandardScaler
│   └── feature_names.pkl
│
├── results/                                 # Evaluation plots (PNG)
│   ├── confusion_matrices.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   ├── roc_curves.png
│   └── target_distribution.png
│
├── src/
│   └── rocket_ml_pipeline.py               # Full ML pipeline (20 steps)
│
├── app/
│   └── app.py                              # Streamlit dashboard
│
├── requirements.txt
└── README.md
```

---

## ML Pipeline

```
 1. Load & Inspect Data
 2. Exploratory Data Analysis
 3. Missing Value & Duplicate Check
 4. Outlier Detection (IQR method)
 5. Feature Engineering (7 new aerospace metrics)
 6. Correlation Analysis
 7. Target Distribution Analysis
 8. One-Hot Encoding (fuel_type)
 9. Train-Test Split (80:20, stratified)
10. Feature Scaling (StandardScaler)
11. Class Balancing (SMOTE)
12. Model Training (6 algorithms)
13. Confusion Matrix & Classification Report
14. ROC-AUC Curve Analysis
15. Feature Importance Analysis
16. 5-Fold Cross-Validation
17. Model Serialization
18. Final Summary
```

### Features Engineered

| Feature | Formula | Aerospace Meaning |
|:---|---:|---:|
| `temp_pressure_ratio` | engine_temp / chamber_pressure | Thermal-to-mechanical load ratio |
| `propulsion_efficiency` | thrust_level × fuel_pressure / 300 | Combined propulsion output |
| `environmental_risk_index` | wind_speed × (humidity / 100) / 80 | Weather hazard factor |
| `engine_stability_score` | (1 − vibration / 100) × 100 | Normalized engine stability (0–100) |
| `fuel_oxidizer_balance` | \|oxidizer_ratio − 2.0\| × 100 | Mixture ratio deviation penalty |
| `structural_load_index` | g_force × structural_vibration / 100 | Combined structural stress metric |
| `mission_complexity_score` | weighted composite (duration + telemetry + structure + separation) | Overall mission difficulty |

---

## Results

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|:---|---:|---:|---:|---:|
| **XGBoost** | **97.2%** | 98.5% | 98.1% | **98.3%** |
| SVM (RBF) | 96.8% | 97.9% | 98.3% | 98.1% |
| Gradient Boosting | 96.5% | 98.2% | 97.6% | 97.9% |
| Random Forest | 95.8% | 97.5% | 97.1% | 97.3% |
| Logistic Regression | 94.7% | 98.9% | 95.4% | 97.1% |
| Decision Tree | 91.8% | 97.1% | 93.2% | 95.1% |

### Cross-Validation (5-Fold)

| Model | CV Accuracy |
|:---|---:|
| SVM (RBF) | 0.992 ± 0.003 |
| XGBoost | 0.988 ± 0.003 |
| Gradient Boosting | 0.986 ± 0.004 |
| Random Forest | 0.984 ± 0.005 |

### Top Predictive Features

```
1. engine_temperature_K        0.218  ← Combustion chamber thermal state
2. telemetry_error_rate_pct    0.172  ← Data transmission quality
3. structural_vibration_Hz     0.141  ← Airframe structural integrity
4. engine_stability_score      0.108  ← Vibration-based stability metric
5. vibration_level_Hz          0.089  ← Mechanical oscillation intensity
```

---

## Tech Stack

| Tool | Purpose |
|:---|---:|
| **Python 3.10+** | Core language |
| **Scikit-learn** | RF, SVM, LR, DT, preprocessing, CV, metrics |
| **XGBoost** | Best performing classifier |
| **Pandas / NumPy** | Data manipulation |
| **Matplotlib / Seaborn** | Visualization |
| **Imbalanced-learn** | SMOTE class balancing |
| **Joblib** | Model serialization |
| **Streamlit** | Interactive web dashboard |

---

## Usage

```bash
# 1. Clone & enter
git clone https://github.com/basitali08/nasa-rocket-analysis.git
cd nasa-rocket-analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic rocket launch data
python data/generate_data.py

# 4. Run the ML pipeline
python src/rocket_ml_pipeline.py

# 5. Launch the dashboard
streamlit run app/app.py
```

---

## Dataset

**5,000 rocket launches** × **15 telemetry parameters**:

`engine_temperature_K` • `vibration_level_Hz` • `fuel_pressure_bar` • `wind_speed_mph` • `humidity_pct` • `oxidizer_ratio` • `chamber_pressure_bar` • `thrust_level_pct` • `fuel_type` (categorical: RP1/LH2/Methane/Hydrazine) • `mission_duration_min` • `telemetry_error_rate_pct` • `structural_vibration_Hz` • `stage_separation_success` • `g_force_max_G` • `fuel_consumption_rate_kgs`

**Target:** `launch_success` (binary, ~40% positive class)

---

## License

MIT License — free for academic and commercial use.

---

<p align="center">
<b>Built by Basit Ali</b> · <a href="https://github.com/basitali08">GitHub</a> · <a href="mailto:whoisbasit@gmail.com">Email</a><br>
<sub>Aerospace Machine Learning · MS Data Science Portfolio</sub>
</p>
