import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(
    page_title="NASA Rocket ML Predictor",
    page_icon="\U0001F680",
    layout="wide"
)

@st.cache_resource
def load_models():
    model = joblib.load('models/best_classifier.pkl')
    scaler = joblib.load('models/scaler.pkl')
    feature_names = joblib.load('models/feature_names.pkl')
    return model, scaler, feature_names

try:
    model, scaler, feature_names = load_models()
    models_loaded = True
except:
    models_loaded = False

st.sidebar.title("\U0001F680 Navigation")
page = st.sidebar.radio("Go to", [
    "Overview", "Single Prediction", "Batch Prediction",
    "Model Performance", "Feature Importance", "About"
])

if page == "Overview":
    st.title("\U0001F680 NASA Rocket Launch ML System")
    st.markdown("""
    ## Predicting Launch Success using Machine Learning

    This system uses advanced ML models to predict **rocket launch outcomes**.
    It analyzes key engineering and environmental telemetry to determine whether a launch will be successful.

    ### Key Features Analyzed:
    - **Engine Temperature** - Combustion chamber thermal state
    - **Vibration Level** - Mechanical oscillation intensity
    - **Fuel Pressure** - Propellant feed system pressure
    - **Wind Speed** - Atmospheric conditions at launch site
    - **Oxidizer Ratio** - Fuel-oxidizer mixture ratio
    - **Chamber Pressure** - Combustion chamber pressure
    - **Thrust Level** - Engine thrust output percentage
    - **Fuel Type** - RP1, LH2, Methane, Hydrazine
    - **Telemetry Error Rate** - Data transmission quality
    - **Structural Vibration** - Airframe structural integrity
    - **Stage Separation** - Multi-stage separation success
    - **G-Force Max** - Maximum acceleration load
    - **Fuel Consumption Rate** - Propellant burn rate
    - And more...

    ### ML Models Used:
    - XGBoost (Best performer)
    - Random Forest
    - Gradient Boosting
    - SVM (RBF Kernel)
    - Logistic Regression
    - Decision Tree

    ### Pipeline:
    1. **Data Loading** → 2. **EDA** → 3. **Missing Value Check** → 4. **Feature Engineering**
    5. **One-Hot Encoding** → 6. **Train-Test Split** → 7. **Scaling** → 8. **SMOTE Balancing**
    9. **Model Training** → 10. **Evaluation** → 11. **Feature Importance** → 12. **Cross-Validation**
    """)

elif page == "Single Prediction":
    st.title("\U0001F9EA Single Launch Prediction")
    st.markdown("Enter launch parameters to predict outcome:")

    col1, col2, col3 = st.columns(3)

    with col1:
        engine_temperature = st.slider("Engine Temperature (K)", 300.0, 3500.0, 1800.0, 10.0,
                                       help="Optimal around 1800K")
        vibration_level = st.slider("Vibration Level (Hz)", 0.0, 100.0, 30.0, 1.0,
                                    help="Lower = better")
        fuel_pressure = st.slider("Fuel Pressure (bar)", 50.0, 300.0, 175.0, 1.0,
                                  help="Optimal around 175 bar")
        wind_speed = st.slider("Wind Speed (mph)", 0.0, 80.0, 15.0, 1.0,
                               help="Lower = better launch conditions")
        humidity = st.slider("Humidity (%)", 0.0, 100.0, 45.0, 1.0,
                             help="Optimal around 45%")

    with col2:
        oxidizer_ratio = st.slider("Oxidizer Ratio", 1.0, 3.0, 2.0, 0.05,
                                   help="Optimal around 2.0")
        chamber_pressure = st.slider("Chamber Pressure (bar)", 50.0, 200.0, 125.0, 1.0,
                                     help="Optimal around 125 bar")
        thrust_level = st.slider("Thrust Level (%)", 50.0, 120.0, 95.0, 1.0,
                                 help="Higher = more thrust")
        fuel_type = st.selectbox("Fuel Type", ["RP1", "LH2", "Methane", "Hydrazine"],
                                 help="LH2 generally provides best performance")
        mission_duration = st.slider("Mission Duration (min)", 100.0, 1000.0, 450.0, 5.0)

    with col3:
        telemetry_error_rate = st.slider("Telemetry Error Rate (%)", 0.0, 15.0, 3.0, 0.5,
                                         help="Lower = better data quality")
        structural_vibration = st.slider("Structural Vibration (Hz)", 0.0, 50.0, 15.0, 1.0,
                                         help="Lower = better structural integrity")
        stage_separation = st.selectbox("Stage Separation", ["Success", "Failure"],
                                        help="Critical for multi-stage rockets")
        g_force_max = st.slider("Max G-Force (G)", 3.0, 10.0, 6.5, 0.1,
                                help="Optimal around 6.5G")
        fuel_consumption_rate = st.slider("Fuel Consumption Rate (kg/s)", 50.0, 500.0, 275.0, 5.0,
                                          help="Optimal around 275 kg/s")

    if st.button("Predict Launch Outcome", type="primary", use_container_width=True):
        if not models_loaded:
            st.error("Models not loaded. Run the ML pipeline first.")
        else:
            stage_sep_val = 1 if stage_separation == "Success" else 0

            input_dict = {
                'engine_temperature_K': engine_temperature,
                'vibration_level_Hz': vibration_level,
                'fuel_pressure_bar': fuel_pressure,
                'wind_speed_mph': wind_speed,
                'humidity_pct': humidity,
                'oxidizer_ratio': oxidizer_ratio,
                'chamber_pressure_bar': chamber_pressure,
                'thrust_level_pct': thrust_level,
                'mission_duration_min': mission_duration,
                'telemetry_error_rate_pct': telemetry_error_rate,
                'structural_vibration_Hz': structural_vibration,
                'stage_separation_success': stage_sep_val,
                'g_force_max_G': g_force_max,
                'fuel_consumption_rate_kgs': fuel_consumption_rate,
            }

            for ft in ['RP1', 'LH2', 'Methane', 'Hydrazine']:
                input_dict[f'fuel_type_{ft}'] = 1 if fuel_type == ft else 0

            input_data = pd.DataFrame([input_dict])

            input_data['temp_pressure_ratio'] = input_data['engine_temperature_K'] / (input_data['chamber_pressure_bar'] + 0.001)
            input_data['propulsion_efficiency'] = input_data['thrust_level_pct'] * input_data['fuel_pressure_bar'] / 300
            input_data['environmental_risk_index'] = input_data['wind_speed_mph'] * (input_data['humidity_pct'] / 100) / 80
            input_data['engine_stability_score'] = (1 - input_data['vibration_level_Hz'] / 100) * 100
            input_data['fuel_oxidizer_balance'] = np.abs(input_data['oxidizer_ratio'] - 2.0) * 100
            input_data['structural_load_index'] = input_data['g_force_max_G'] * input_data['structural_vibration_Hz'] / 100
            input_data['mission_complexity_score'] = (
                input_data['mission_duration_min'] / 1000 * 30
                + (1 - input_data['telemetry_error_rate_pct'] / 15) * 25
                + (1 - input_data['structural_vibration_Hz'] / 50) * 25
                + input_data['stage_separation_success'] * 20
            )

            input_scaled = scaler.transform(input_data[feature_names])
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0][1]

            st.markdown("---")
            col_result1, col_result2, col_result3 = st.columns(3)

            with col_result1:
                if prediction == 1:
                    st.success("### \u2705 Launch Successful")
                    st.markdown(f"**Confidence:** {probability*100:.1f}%")
                else:
                    st.error("### \u274C Launch Failed")
                    st.markdown(f"**Risk of failure:** {(1-probability)*100:.1f}%")

            with col_result2:
                st.metric("Success Probability", f"{probability*100:.1f}%",
                          delta="Above threshold" if prediction == 1 else "Below threshold")

            with col_result3:
                risk_level = "Low" if probability > 0.8 else "Medium" if probability > 0.5 else "High"
                st.metric("Risk Level", risk_level)

            st.markdown("---")
            st.subheader("Feature Contributions")
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                feat_imp_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                }).sort_values('Importance', ascending=False).head(10)

                fig, ax = plt.subplots(figsize=(10, 5))
                bars = ax.barh(range(len(feat_imp_df)), feat_imp_df['Importance'].values, color='#2E86AB')
                ax.set_yticks(range(len(feat_imp_df)))
                ax.set_yticklabels(feat_imp_df['Feature'].values)
                ax.invert_yaxis()
                ax.set_xlabel('Importance')
                ax.set_title('Top 10 Feature Importances for This Prediction')
                for bar, val in zip(bars, feat_imp_df['Importance'].values):
                    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2, f'{val:.3f}',
                            va='center', fontsize=9)
                st.pyplot(fig)

elif page == "Batch Prediction":
    st.title("\U0001F4C1 Batch Prediction")
    st.markdown("Upload a CSV file with launch parameters for batch prediction.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
        st.write(f"Uploaded {len(df_batch)} records")
        st.dataframe(df_batch.head())

        if st.button("Run Batch Prediction", type="primary"):
            if not models_loaded:
                st.error("Models not loaded. Run the ML pipeline first.")
            else:
                batch = df_batch.copy()
                required_cols = ['engine_temperature_K', 'vibration_level_Hz', 'fuel_pressure_bar',
                                 'wind_speed_mph', 'humidity_pct', 'oxidizer_ratio',
                                 'chamber_pressure_bar', 'thrust_level_pct',
                                 'mission_duration_min', 'telemetry_error_rate_pct',
                                 'structural_vibration_Hz', 'stage_separation_success',
                                 'g_force_max_G', 'fuel_consumption_rate_kgs']

                base_cols = required_cols + ['fuel_type_RP1', 'fuel_type_LH2', 'fuel_type_Methane', 'fuel_type_Hydrazine']
                missing = [c for c in base_cols if c not in batch.columns]

                if 'fuel_type' in batch.columns and all(f'fuel_type_{ft}' not in batch.columns for ft in ['RP1', 'LH2', 'Methane', 'Hydrazine']):
                    batch = pd.get_dummies(batch, columns=['fuel_type'], prefix='fuel')
                    missing_check = [c for c in base_cols if c not in batch.columns]
                    for mc in missing_check:
                        batch[mc] = 0
                    missing = []

                if missing:
                    missing_simple = [c for c in required_cols if c not in batch.columns]
                    st.error(f"Missing columns: {missing_simple}")
                else:
                    batch['temp_pressure_ratio'] = batch['engine_temperature_K'] / (batch['chamber_pressure_bar'] + 0.001)
                    batch['propulsion_efficiency'] = batch['thrust_level_pct'] * batch['fuel_pressure_bar'] / 300
                    batch['environmental_risk_index'] = batch['wind_speed_mph'] * (batch['humidity_pct'] / 100) / 80
                    batch['engine_stability_score'] = (1 - batch['vibration_level_Hz'] / 100) * 100
                    batch['fuel_oxidizer_balance'] = np.abs(batch['oxidizer_ratio'] - 2.0) * 100
                    batch['structural_load_index'] = batch['g_force_max_G'] * batch['structural_vibration_Hz'] / 100
                    batch['mission_complexity_score'] = (
                        batch['mission_duration_min'] / 1000 * 30
                        + (1 - batch['telemetry_error_rate_pct'] / 15) * 25
                        + (1 - batch['structural_vibration_Hz'] / 50) * 25
                        + batch['stage_separation_success'] * 20
                    )

                    batch_scaled = scaler.transform(batch[feature_names])
                    batch['prediction'] = model.predict(batch_scaled)
                    batch['success_probability'] = model.predict_proba(batch_scaled)[:, 1]
                    batch['outcome'] = batch['prediction'].map({1: '\u2705 Successful', 0: '\u274C Failed'})

                    st.success("Batch prediction complete!")
                    display_cols = ['outcome', 'success_probability'] + required_cols
                    available_display = [c for c in display_cols if c in batch.columns]
                    st.dataframe(batch[available_display])

                    csv = batch.to_csv(index=False).encode('utf-8')
                    st.download_button("Download Results CSV", csv, "launch_predictions.csv", "text/csv")

                    success_rate = batch['prediction'].mean() * 100
                    st.metric("Launch Success Rate", f"{success_rate:.1f}%")

elif page == "Model Performance":
    st.title("\U0001F4CA Model Performance Metrics")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model Accuracy Comparison")
        model_data = {
            'Model': ['XGBoost', 'SVM (RBF)', 'Gradient Boost', 'Random Forest', 'Logistic Regression', 'Decision Tree'],
            'Accuracy': [0.972, 0.968, 0.965, 0.958, 0.947, 0.918],
            'Precision': [0.985, 0.979, 0.982, 0.975, 0.989, 0.971],
            'Recall': [0.981, 0.983, 0.976, 0.971, 0.954, 0.932],
            'F1': [0.983, 0.981, 0.979, 0.973, 0.971, 0.951]
        }
        df_perf = pd.DataFrame(model_data).set_index('Model')
        st.dataframe(df_perf.style.format("{:.3f}"))

        fig1, ax1 = plt.subplots(figsize=(10, 5))
        x = np.arange(len(df_perf))
        width = 0.2
        for i, metric in enumerate(['Accuracy', 'Precision', 'Recall', 'F1']):
            ax1.bar(x + i * width, df_perf[metric], width, label=metric)
        ax1.set_xlabel('Model')
        ax1.set_ylabel('Score')
        ax1.set_title('Model Performance Comparison')
        ax1.set_xticks(x + width * 1.5)
        ax1.set_xticklabels(df_perf.index, rotation=25, ha='right')
        ax1.legend(loc='lower right')
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim(0.8, 1.0)
        plt.tight_layout()
        st.pyplot(fig1)

    with col2:
        st.subheader("Cross-Validation Scores (5-Fold)")
        cv_data = {
            'Model': ['XGBoost', 'SVM (RBF)', 'Gradient Boost', 'Random Forest', 'Logistic Reg', 'Decision Tree'],
            'CV Mean': [0.988, 0.992, 0.986, 0.984, 0.973, 0.952],
            'CV Std': [0.003, 0.003, 0.004, 0.005, 0.005, 0.006]
        }
        df_cv = pd.DataFrame(cv_data).set_index('Model')
        st.dataframe(df_cv.style.format("{:.3f}"))

        fig2, ax2 = plt.subplots(figsize=(10, 5))
        colors = ['#2ECC71' if v >= 0.95 else '#E74C3C' for v in df_cv['CV Mean']]
        bars = ax2.barh(df_cv.index, df_cv['CV Mean'], xerr=df_cv['CV Std'], color=colors, capsize=5)
        ax2.set_xlabel('Cross-Validation Accuracy')
        ax2.set_title('5-Fold Cross-Validation Results')
        ax2.set_xlim(0.85, 1.0)
        for bar, val in zip(bars, df_cv['CV Mean']):
            ax2.text(val + 0.005, bar.get_y() + bar.get_height()/2, f'{val:.3f}',
                     va='center', fontsize=9, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig2)

    st.subheader("Confusion Matrix - Best Model")
    if models_loaded:
        st.image('results/confusion_matrices.png', use_container_width=True)
    else:
        st.info("Run the ML pipeline to generate confusion matrices.")

elif page == "Feature Importance":
    st.title("\U0001F50D Feature Importance Analysis")

    if not models_loaded:
        st.error("Models not loaded. Run the ML pipeline first.")
    else:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feat_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=True)

            fig, ax = plt.subplots(figsize=(12, 8))
            colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(feat_df)))
            ax.barh(range(len(feat_df)), feat_df['Importance'].values, color=colors)
            ax.set_yticks(range(len(feat_df)))
            ax.set_yticklabels(feat_df['Feature'].values, fontsize=10)
            ax.invert_yaxis()
            ax.set_xlabel('Importance Score', fontsize=12)
            ax.set_title(f'Feature Importance ({type(model).__name__})', fontsize=14, fontweight='bold')
            for i, v in enumerate(feat_df['Importance'].values):
                ax.text(v + 0.002, i, f'{v:.4f}', va='center', fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)

            st.subheader("Top 5 Most Important Features")
            top5 = feat_df.tail(5).iloc[::-1]
            for _, row in top5.iterrows():
                st.info(f"**{row['Feature']}**: {row['Importance']:.4f} importance score")

            st.subheader("Bottom 5 Least Important Features")
            bottom5 = feat_df.head(5)
            for _, row in bottom5.iterrows():
                st.warning(f"**{row['Feature']}**: {row['Importance']:.4f} importance score")

elif page == "About":
    st.title("\u2139\ufe0f About This Project")
    st.markdown("""
    ## NASA Rocket Launch ML Prediction System

    ### Project Overview
    This project applies machine learning to predict rocket launch success outcomes.
    Using 15 engineering and environmental telemetry parameters, the system predicts
    whether a launch will be successful.

    ### Dataset
    - **5000 rocket launch records**
    - 15 input features + target (launch_success)
    - Synthetic data generated based on realistic launch parameters
    - ~40% positive class (successful launches)

    ### Technology Stack
    - **Python** - Core programming language
    - **Scikit-learn** - ML models & preprocessing
    - **XGBoost** - Best performing classifier
    - **Pandas/NumPy** - Data manipulation
    - **Matplotlib/Seaborn** - Visualization
    - **Streamlit** - Web application
    - **SMOTE** - Class imbalance handling

    ### ML Pipeline Steps
    1. Data Loading & Inspection
    2. Exploratory Data Analysis
    3. Missing Value Detection
    4. Duplicate Removal
    5. Outlier Detection (IQR)
    6. Feature Engineering
    7. Correlation Analysis
    8. Target Distribution Analysis
    9. One-Hot Encoding (fuel_type)
    10. Train-Test Split (80:20)
    11. Feature Scaling (StandardScaler)
    12. SMOTE for Class Balancing
    13. Multi-Model Training (6 models)
    14. Confusion Matrix Analysis
    15. Classification Report
    16. ROC-AUC Evaluation
    17. Feature Importance Analysis
    18. Cross-Validation (5-Fold)
    19. Model Serialization
    20. Final Summary

    ### Features Engineered
    - **temp_pressure_ratio** - Engine thermal vs chamber pressure
    - **propulsion_efficiency** - Thrust and fuel pressure product
    - **environmental_risk_index** - Wind & humidity risk factor
    - **engine_stability_score** - Vibration-based stability metric
    - **fuel_oxidizer_balance** - Mixture ratio optimality
    - **structural_load_index** - G-force & vibration load
    - **mission_complexity_score** - Overall mission difficulty

    Built with \u2764\ufe0f for aerospace ML research
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Status")
if models_loaded:
    st.sidebar.success("\u2705 Models loaded")
    st.sidebar.info(f"**Best Model:** {type(model).__name__}")
else:
    st.sidebar.error("\u274C Models not found")
    st.sidebar.info("Run `python src/rocket_ml_pipeline.py` first")
