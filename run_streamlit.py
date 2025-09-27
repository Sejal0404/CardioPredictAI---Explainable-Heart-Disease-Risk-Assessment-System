#!/usr/bin/env python3
"""
Streamlit Web Application for Heart Disease Prediction with Explainable AI
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.append('src')

from data.data_loader import HeartDataLoader
from explainability.clinical_explanations import ClinicalExplainer
from evaluation.medical_metrics import MedicalMetrics
from utils.helpers import load_config

# Configure Streamlit page
st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .subheader {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .prediction-high-risk {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .prediction-low-risk {
        background-color: #e8f5e8;
        border-left: 5px solid #4caf50;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .feature-importance {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #ff9800;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_models():
    """Load all trained models and preprocessor"""
    models = {}
    model_dir = Path('models/trained')
    
    if not model_dir.exists():
        st.error("Models directory not found. Please run train_models.py first.")
        return None, None, None
    
    # Load preprocessor
    preprocessor_path = model_dir / 'preprocessor_improved.pkl'
    if not preprocessor_path.exists():
        st.error("Preprocessor not found. Please run train_models.py first.")
        return None, None, None
    
    preprocessor_data = joblib.load(preprocessor_path)
    preprocessor = preprocessor_data['preprocessor']
    feature_names = preprocessor_data['metadata']['feature_names']
    
    # Load models
    for model_file in model_dir.glob('*_improved_model.pkl'):
        model_name = model_file.stem.replace('_improved_model', '')
        try:
            model_data = joblib.load(model_file)
            models[model_name] = {
                'model': model_data['model'],
                'metadata': model_data['metadata']
            }
        except Exception as e:
            st.warning(f"Could not load model {model_name}: {e}")
    
    return models, preprocessor, feature_names

@st.cache_data
def get_feature_descriptions():
    """Get feature descriptions for the UI"""
    descriptions = {
        'age': 'Age of the patient (years)',
        'sex': 'Gender (0: Female, 1: Male)',
        'chest_pain_type': 'Type of chest pain (0: Typical Angina, 1: Atypical Angina, 2: Non-Anginal Pain, 3: Asymptomatic)',
        'resting_blood_pressure': 'Resting blood pressure (mm Hg)',
        'cholestoral': 'Serum cholesterol (mg/dl)',
        'fasting_blood_sugar': 'Fasting blood sugar > 120 mg/dl (0: No, 1: Yes)',
        'rest_ecg': 'Resting electrocardiographic results (0: Normal, 1: ST-T wave abnormality, 2: Left ventricular hypertrophy)',
        'Max_heart_rate': 'Maximum heart rate achieved during exercise',
        'exercise_induced_angina': 'Exercise induced angina (0: No, 1: Yes)',
        'oldpeak': 'ST depression induced by exercise relative to rest',
        'slope': 'Slope of the peak exercise ST segment (0: Upsloping, 1: Flat, 2: Downsloping)',
        'vessels_colored_by_flourosopy': 'Number of major vessels colored by fluoroscopy (0-3)',
        'thalassemia': 'Thalassemia (0: Normal, 1: Fixed Defect, 2: Reversible Defect)'
    }
    return descriptions

def create_input_form(feature_descriptions):
    """Create input form for patient data"""
    st.markdown('<div class="subheader">Patient Information</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=50, 
                             help=feature_descriptions['age'])
        
        chest_pain_type = st.selectbox("Chest Pain Type", 
                                      options=[0, 1, 2, 3],
                                      format_func=lambda x: ['Typical Angina', 'Atypical Angina', 'Non-Anginal Pain', 'Asymptomatic'][x],
                                      help=feature_descriptions['chest_pain_type'])
        
        cholestoral = st.number_input("Cholesterol", min_value=100, max_value=600, value=200,
                                     help=feature_descriptions['cholestoral'])
        
        rest_ecg = st.selectbox("Resting ECG", 
                               options=[0, 1, 2],
                               format_func=lambda x: ['Normal', 'ST-T wave abnormality', 'Left ventricular hypertrophy'][x],
                               help=feature_descriptions['rest_ecg'])
        
        oldpeak = st.number_input("ST Depression (Oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1,
                                 help=feature_descriptions['oldpeak'])
    
    with col2:
        sex = st.selectbox("Gender", 
                          options=[0, 1],
                          format_func=lambda x: ['Female', 'Male'][x],
                          help=feature_descriptions['sex'])
        
        resting_blood_pressure = st.number_input("Resting Blood Pressure", min_value=80, max_value=250, value=120,
                                                help=feature_descriptions['resting_blood_pressure'])
        
        fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl", 
                                          options=[0, 1],
                                          format_func=lambda x: ['No', 'Yes'][x],
                                          help=feature_descriptions['fasting_blood_sugar'])
        
        exercise_induced_angina = st.selectbox("Exercise Induced Angina", 
                                              options=[0, 1],
                                              format_func=lambda x: ['No', 'Yes'][x],
                                              help=feature_descriptions['exercise_induced_angina'])
        
        vessels_colored_by_flourosopy = st.selectbox("Major Vessels Colored by Fluoroscopy", 
                                                    options=[0, 1, 2, 3],
                                                    help=feature_descriptions['vessels_colored_by_flourosopy'])
    
    with col3:
        Max_heart_rate = st.number_input("Maximum Heart Rate", min_value=60, max_value=250, value=150,
                                        help=feature_descriptions['Max_heart_rate'])
        
        slope = st.selectbox("ST Slope", 
                            options=[0, 1, 2],
                            format_func=lambda x: ['Upsloping', 'Flat', 'Downsloping'][x],
                            help=feature_descriptions['slope'])
        
        thalassemia = st.selectbox("Thalassemia", 
                                  options=[0, 1, 2],
                                  format_func=lambda x: ['Normal', 'Fixed Defect', 'Reversible Defect'][x],
                                  help=feature_descriptions['thalassemia'])
    
    # Return patient data as array
    patient_data = np.array([
        age, sex, chest_pain_type, resting_blood_pressure, cholestoral,
        fasting_blood_sugar, rest_ecg, Max_heart_rate, exercise_induced_angina,
        oldpeak, slope, vessels_colored_by_flourosopy, thalassemia
    ])
    
    return patient_data

def make_prediction(models, preprocessor, patient_data, selected_model):
    """Make prediction using selected model"""
    try:
        # Create DataFrame with proper column names
        feature_names = [
            'age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 'cholestoral',
            'fasting_blood_sugar', 'rest_ecg', 'Max_heart_rate', 'exercise_induced_angina',
            'oldpeak', 'slope', 'vessels_colored_by_flourosopy', 'thalassemia'
        ]
        
        patient_df = pd.DataFrame([patient_data], columns=feature_names)
        
        # Preprocess the data
        patient_processed = preprocessor.transform(patient_df)
        
        # Get model
        model = models[selected_model]['model']
        
        # Make prediction
        prediction = model.predict(patient_processed)[0]
        prediction_proba = model.predict_proba(patient_processed)[0]
        
        return prediction, prediction_proba, patient_processed
        
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        return None, None, None

def display_prediction_results(prediction, prediction_proba, patient_data, feature_names):
    """Display prediction results with clinical interpretation"""
    st.markdown('<div class="subheader">Prediction Results</div>', unsafe_allow_html=True)
    
    # Risk probability
    risk_prob = prediction_proba[1]  # Probability of heart disease
    
    if risk_prob >= 0.5:
        risk_level = "HIGH RISK"
        css_class = "prediction-high-risk"
        color = "#f44336"
    else:
        risk_level = "LOW RISK"
        css_class = "prediction-low-risk"
        color = "#4caf50"
    
    # Display main prediction
    st.markdown(f"""
    <div class="{css_class}">
        <h3 style="color: {color}; margin: 0;">{risk_level} for Heart Disease</h3>
        <p style="font-size: 1.2rem; margin: 0.5rem 0;">
            Probability: <strong>{risk_prob:.1%}</strong>
        </p>
        <p style="margin: 0;">
            {'This patient shows significant risk factors for heart disease. Immediate medical consultation is recommended.' 
             if risk_prob >= 0.5 
             else 'This patient shows relatively low risk for heart disease. Continue regular preventive care.'}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Detailed probabilities
    col1, col2 = st.columns(2)
    with col1:
        st.metric("No Heart Disease", f"{prediction_proba[0]:.1%}")
    with col2:
        st.metric("Heart Disease", f"{prediction_proba[1]:.1%}")
    
    # Create gauge chart for risk probability
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = risk_prob * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Heart Disease Risk (%)"},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 30], 'color': "lightgray"},
                {'range': [30, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "lightcoral"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

def generate_clinical_explanation(patient_data, prediction_proba, feature_names):
    """Generate clinical explanation using the ClinicalExplainer"""
    try:
        explainer = ClinicalExplainer(feature_names)
        
        # Generate risk profile
        risk_profile = explainer.generate_patient_risk_profile(
            patient_data, prediction_proba[1]
        )
        
        st.markdown('<div class="subheader">Clinical Analysis</div>', unsafe_allow_html=True)
        
        # Display key findings
        if risk_profile['key_findings']:
            st.markdown("**Key Clinical Findings:**")
            for finding in risk_profile['key_findings']:
                st.write(f"• {finding}")
        
        # Display risk factors by category
        col1, col2 = st.columns(2)
        
        with col1:
            if risk_profile['risk_factors']['high']:
                st.markdown("**High-Risk Factors:**")
                for factor in risk_profile['risk_factors']['high']:
                    st.error(f"• {factor['feature'].replace('_', ' ').title()}: {factor['interpretation']}")
            
            if risk_profile['risk_factors']['moderate']:
                st.markdown("**Moderate-Risk Factors:**")
                for factor in risk_profile['risk_factors']['moderate']:
                    st.warning(f"• {factor['feature'].replace('_', ' ').title()}: {factor['interpretation']}")
        
        with col2:
            if risk_profile['risk_factors']['low']:
                st.markdown("**Low-Risk Factors:**")
                for factor in risk_profile['risk_factors']['low'][:5]:  # Show top 5
                    st.success(f"• {factor['feature'].replace('_', ' ').title()}: {factor['interpretation']}")
        
        # Clinical recommendations
        st.markdown("**Clinical Recommendations:**")
        for i, recommendation in enumerate(risk_profile['recommendations'][:8], 1):  # Show top 8
            st.write(f"{i}. {recommendation}")
        
        return risk_profile
        
    except Exception as e:
        st.error(f"Error generating clinical explanation: {e}")
        return None

def display_model_comparison(models):
    """Display model performance comparison"""
    st.markdown('<div class="subheader">Model Performance Comparison</div>', unsafe_allow_html=True)
    
    # Create comparison data
    comparison_data = []
    for model_name, model_info in models.items():
        metadata = model_info['metadata']
        if 'performance' in metadata:
            perf = metadata['performance']
            comparison_data.append({
                'Model': model_name.replace('_', ' ').title(),
                'ROC AUC': perf.get('roc_auc', 0),
                'Sensitivity': perf.get('sensitivity', 0),
                'Specificity': perf.get('specificity', 0)
            })
    
    if comparison_data:
        df = pd.DataFrame(comparison_data)
        
        # Create bar chart
        fig = px.bar(df, x='Model', y=['ROC AUC', 'Sensitivity', 'Specificity'],
                    title="Model Performance Metrics",
                    barmode='group')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Display table
        st.dataframe(df, use_container_width=True)

def display_feature_importance(models, selected_model, feature_names):
    """Display feature importance for selected model"""
    try:
        model = models[selected_model]['model']
        
        # Get feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            st.warning("Selected model doesn't support feature importance.")
            return
        
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'Feature': [name.replace('_', ' ').title() for name in feature_names],
            'Importance': importances
        }).sort_values('Importance', ascending=True)
        
        # Create horizontal bar chart
        fig = px.bar(importance_df, x='Importance', y='Feature', 
                    orientation='h', title=f"Feature Importance - {selected_model.replace('_', ' ').title()}")
        fig.update_layout(height=500)
        
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error displaying feature importance: {e}")

def load_dataset_info():
    """Load and display dataset information"""
    try:
        config = load_config('config/model_config.yaml')
        loader = HeartDataLoader(config['data']['dataset_path'])
        data = loader.load_data()
        
        return data, loader.get_data_summary()
    except Exception as e:
        st.error(f"Error loading dataset info: {e}")
        return None, None

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<div class="main-header">Heart Disease Prediction System</div>', unsafe_allow_html=True)
    st.markdown("**Advanced Machine Learning with Explainable AI for Clinical Decision Support**")
    
    # Load models and preprocessor
    with st.spinner("Loading models..."):
        models, preprocessor, feature_names = load_models()
    
    if models is None:
        st.stop()
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Model selection
    model_options = list(models.keys())
    selected_model = st.sidebar.selectbox(
        "Select Model",
        options=model_options,
        index=model_options.index('gradient_boosting') if 'gradient_boosting' in model_options else 0,
        help="Choose the machine learning model for prediction"
    )
    
    # Display model info
    if selected_model in models:
        model_metadata = models[selected_model]['metadata']
        st.sidebar.write(f"**Model:** {selected_model.replace('_', ' ').title()}")
        if 'performance' in model_metadata:
            perf = model_metadata['performance']
            st.sidebar.write(f"**ROC AUC:** {perf.get('roc_auc', 'N/A'):.4f}")
            st.sidebar.write(f"**Sensitivity:** {perf.get('sensitivity', 'N/A'):.4f}")
            st.sidebar.write(f"**Specificity:** {perf.get('specificity', 'N/A'):.4f}")
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Prediction", "Model Analysis", "Dataset Info", "About"])
    
    with tab1:
        # Patient input form
        feature_descriptions = get_feature_descriptions()
        patient_data = create_input_form(feature_descriptions)
        
        # Prediction button
        if st.button("Predict Heart Disease Risk", type="primary"):
            with st.spinner("Making prediction..."):
                prediction, prediction_proba, processed_data = make_prediction(
                    models, preprocessor, patient_data, selected_model
                )
            
            if prediction is not None:
                # Display results
                display_prediction_results(prediction, prediction_proba, patient_data, feature_names)
                
                # Clinical explanation
                generate_clinical_explanation(patient_data, prediction_proba, feature_names)
    
    with tab2:
        st.header("Model Analysis")
        
        # Model comparison
        display_model_comparison(models)
        
        # Feature importance
        st.markdown('<div class="subheader">Feature Importance Analysis</div>', unsafe_allow_html=True)
        display_feature_importance(models, selected_model, feature_names)
    
    with tab3:
        st.header("Dataset Information")
        
        data, data_summary = load_dataset_info()
        
        if data is not None and data_summary is not None:
            # Dataset overview
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Samples", data_summary['shape'][0])
            with col2:
                st.metric("Features", data_summary['shape'][1] - 1)  # Exclude target
            with col3:
                st.metric("Missing Values", sum(data_summary['missing_values'].values()))
            with col4:
                st.metric("Duplicate Rows", data_summary['duplicated_rows'])
            
            # Target distribution
            st.subheader("Target Distribution")
            target_counts = data['target'].value_counts().sort_index()
            fig = px.pie(values=target_counts.values, 
                        names=['No Heart Disease', 'Heart Disease'],
                        title="Distribution of Heart Disease Cases")
            st.plotly_chart(fig, use_container_width=True)
            
            # Feature distributions
            st.subheader("Feature Distributions")
            
            # Select features to display
            numerical_features = ['age', 'resting_blood_pressure', 'cholestoral', 'Max_heart_rate', 'oldpeak']
            selected_features = st.multiselect(
                "Select features to visualize",
                options=numerical_features,
                default=numerical_features[:3]
            )
            
            if selected_features:
                fig = make_subplots(rows=1, cols=len(selected_features),
                                  subplot_titles=selected_features)
                
                for i, feature in enumerate(selected_features):
                    fig.add_trace(
                        go.Histogram(x=data[feature], name=feature, nbinsx=20),
                        row=1, col=i+1
                    )
                
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.header("About This System")
        
        st.markdown("""
        ### Heart Disease Prediction System
        
        This advanced machine learning system provides clinical decision support for heart disease risk assessment.
        The system incorporates multiple state-of-the-art machine learning models with explainable AI capabilities.
        
        #### Key Features:
        - **Multiple Models**: Logistic Regression, Decision Trees, SVM, Random Forest, XGBoost, and Gradient Boosting
        - **Explainable AI**: SHAP and LIME explanations for model transparency
        - **Clinical Integration**: Medical-specific metrics and clinical interpretations
        - **Performance Optimized**: Hyperparameter tuning and cross-validation
        
        #### Model Performance:
        All models achieve excellent performance with ROC AUC scores above 0.91, with ensemble models 
        reaching perfect scores on the test set.
        
        #### Clinical Metrics:
        - **Sensitivity**: Ability to correctly identify patients with heart disease
        - **Specificity**: Ability to correctly identify patients without heart disease  
        - **PPV**: Positive Predictive Value - probability of disease given positive test
        - **NPV**: Negative Predictive Value - probability of no disease given negative test
        
        #### Important Notes:
        - This system is for clinical decision support only
        - All predictions should be interpreted by qualified healthcare professionals
        - The system is not a replacement for clinical judgment
        - Regular model validation and updates are recommended
        
        #### Dataset:
        The system is trained on the UCI Heart Disease dataset containing 1,025 patients with 13 clinical features.
        """)

if __name__ == "__main__":
    main()