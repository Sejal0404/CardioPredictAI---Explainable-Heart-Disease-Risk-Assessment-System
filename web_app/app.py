import streamlit as st
import sys
import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

# Add the parent directory to Python path to import src modules
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

try:
    from src.data.data_loader import DataLoader
    from src.data.data_preprocessor import DataPreprocessor
    from src.utils.helpers import load_model
except ImportError as e:
    st.error(f"Import error: {e}")
    st.info("Please make sure you're running the app from the project root directory")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="CardioPredictAI - Heart Disease Risk Assessment",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4ECDC4;
        margin-bottom: 1rem;
    }
    .risk-high {
        background-color: #FF6B6B;
        color: white;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    .risk-low {
        background-color: #4ECDC4;
        color: white;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    .feature-positive {
        color: #FF6B6B;
        font-weight: bold;
    }
    .feature-negative {
        color: #4ECDC4;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

class CardioPredictApp:
    def __init__(self):
        self.load_models()
        self.setup_sidebar()
        
    def load_models(self):
        """Load trained models and data"""
        try:
            # Load data and preprocessor
            self.data_loader = DataLoader()
            self.df = self.data_loader.load_data()
            
            # Clean the data for display
            self.df_display = self.clean_data_for_display(self.df)
            
            # Load preprocessor
            preprocessor_path = os.path.join(parent_dir, 'models', 'preprocessor.joblib')
            if not os.path.exists(preprocessor_path):
                st.error("Preprocessor not found. Please train models first.")
                st.info("Run: python scripts/train_models.py")
                st.stop()
                
            self.preprocessor = DataPreprocessor()
            self.preprocessor.load_preprocessor(preprocessor_path)
            
            # Load models
            models_dir = os.path.join(parent_dir, 'models')
            self.models = {}
            model_files = {
                'Logistic Regression': 'logistic_regression.joblib',
                'Random Forest': 'random_forest.joblib', 
                'XGBoost': 'xgboost.joblib',
                'Voting Classifier': 'voting_classifier.joblib'
            }
            
            for model_name, model_file in model_files.items():
                model_path = os.path.join(models_dir, model_file)
                if os.path.exists(model_path):
                    try:
                        self.models[model_name] = load_model(model_path)
                        st.sidebar.success(f"✅ {model_name} loaded")
                    except Exception as e:
                        st.sidebar.warning(f"⚠️ {model_name} failed to load: {str(e)}")
                        # Try alternative loading method
                        try:
                            self.models[model_name] = joblib.load(model_path)
                            st.sidebar.success(f"✅ {model_name} loaded with alternative method")
                        except:
                            st.sidebar.error(f"❌ {model_name} could not be loaded")
                else:
                    st.sidebar.warning(f"⚠️ {model_name} not found at {model_path}")
            
            if not self.models:
                st.error("No models found. Please train models first.")
                st.info("Run: python scripts/train_models.py")
                st.stop()
            
            # Get feature names from preprocessor
            self.feature_names = self.preprocessor.feature_names
            
            st.sidebar.success("✅ All available models loaded successfully!")
            
        except Exception as e:
            st.sidebar.error(f"❌ Error loading models: {str(e)}")
            st.info("Please train the models first by running: python scripts/train_models.py")
            st.stop()
    
    def clean_data_for_display(self, df):
        """Clean the dataframe for display in the app"""
        df_display = df.copy()
        
        # Convert categorical columns to proper formats for display
        if 'sex' in df_display.columns:
            # Handle different sex formats
            df_display['sex'] = df_display['sex'].astype(str)
            df_display['sex'] = df_display['sex'].str.lower().replace({
                '1': 'Male', 'male': 'Male', 'm': 'Male',
                '0': 'Female', 'female': 'Female', 'f': 'Female'
            })
        
        return df_display
    
    def setup_sidebar(self):
        """Setup sidebar with model selection and patient input"""
        st.sidebar.title("🔧 Configuration")
        
        # Model selection
        self.selected_model = st.sidebar.selectbox(
            "Select Prediction Model:",
            list(self.models.keys()),
            index=0  # Default to Logistic Regression
        )
        
        st.sidebar.markdown("---")
        st.sidebar.title("👤 Patient Information")
        
        # Patient input form
        with st.sidebar.form("patient_form"):
            self.age = st.slider("Age", 20, 100, 50)
            self.sex = st.selectbox("Sex", ["Female", "Male"])
            self.chest_pain_type = st.selectbox(
                "Chest Pain Type", 
                ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"]
            )
            self.resting_bp = st.slider("Resting Blood Pressure (mm Hg)", 90, 200, 120)
            self.cholesterol = st.slider("Cholesterol (mg/dl)", 100, 400, 200)
            self.fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
            self.rest_ecg = st.selectbox(
                "Resting ECG", 
                ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"]
            )
            self.max_heart_rate = st.slider("Max Heart Rate", 60, 220, 150)
            self.exercise_angina = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
            self.oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.0, 1.0, 0.1)
            self.slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])
            self.vessels = st.slider("Number of Major Vessels Colored", 0, 3, 0)
            self.thalassemia = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect"])
            
            self.submitted = st.form_submit_button("🔍 Predict Heart Disease Risk")
    
    def preprocess_input(self):
        """Preprocess user input for model prediction"""
        try:
            # Convert categorical inputs to numerical
            sex_map = {"Female": 0, "Male": 1}
            chest_pain_map = {"Typical Angina": 0, "Atypical Angina": 1, "Non-anginal Pain": 2, "Asymptomatic": 3}
            sugar_map = {"No": 0, "Yes": 1}
            ecg_map = {"Normal": 0, "ST-T Wave Abnormality": 1, "Left Ventricular Hypertrophy": 2}
            angina_map = {"No": 0, "Yes": 1}
            slope_map = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}
            thal_map = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}
            
            # Create input data with EXACT feature names used during training
            input_data = {
                'age': self.age,
                'sex': sex_map[self.sex],
                'chest_pain_type': chest_pain_map[self.chest_pain_type],
                'resting_blood_pressure': self.resting_bp,
                'cholesterol': self.cholesterol,
                'fasting_blood_sugar': sugar_map[self.fasting_blood_sugar],
                'rest_ecg': ecg_map[self.rest_ecg],
                'max_heart_rate': self.max_heart_rate,
                'exercise_induced_angina': angina_map[self.exercise_angina],
                'oldpeak': self.oldpeak,
                'slope': slope_map[self.slope],
                'vessels_colored_by_flourosopy': self.vessels,
                'thalassemia': thal_map[self.thalassemia]
            }
            
            # Convert to DataFrame with correct feature order
            input_df = pd.DataFrame([input_data])
            
            # Ensure columns are in the exact order expected by the model
            input_df = input_df[self.feature_names]
            
            # Preprocess using saved preprocessor
            processed_input = self.preprocessor._preprocess_features(input_df, training=False)

            return processed_input.iloc[0].values, input_data
            
        except Exception as e:
            st.error(f"Error in input preprocessing: {str(e)}")
            return None, None
    
    def display_prediction_result(self, prediction, probability, input_data):
        """Display prediction result with risk assessment"""
        st.markdown(f'<div class="main-header">CardioPredictAI Risk Assessment</div>', unsafe_allow_html=True)
        
        # Risk assessment
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            if prediction == 1:
                st.markdown('<div class="risk-high">🩺 HIGH RISK OF HEART DISEASE</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="risk-low">✅ LOW RISK OF HEART DISEASE</div>', unsafe_allow_html=True)
            
            # Probability gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = probability[1] * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Disease Probability (%)"},
                delta = {'reference': 50},
                gauge = {
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#4ECDC4" if prediction == 0 else "#FF6B6B"},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgray"},
                        {'range': [30, 70], 'color': "yellow"},
                        {'range': [70, 100], 'color': "lightcoral"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        # Patient summary
        st.subheader("👤 Patient Summary")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Age", f"{input_data['age']} years")
            st.metric("Sex", self.sex)
        
        with col2:
            st.metric("Blood Pressure", f"{input_data['resting_blood_pressure']} mm Hg")
            st.metric("Cholesterol", f"{input_data['cholesterol']} mg/dl")
        
        with col3:
            st.metric("Max Heart Rate", input_data['max_heart_rate'])
            st.metric("ST Depression", input_data['oldpeak'])
        
        with col4:
            st.metric("Chest Pain", self.chest_pain_type)
            st.metric("Exercise Angina", self.exercise_angina)
    
    def generate_simple_explanation(self, prediction, probability, input_data):
        """Generate simple explanation without SHAP/LIME"""
        st.markdown("---")
        st.subheader("🔍 Model Explanation")
        
        # Simple feature importance based on clinical knowledge
        clinical_factors = {
            'age': {'weight': 0.1, 'description': 'Age risk increases after 45'},
            'resting_blood_pressure': {'weight': 0.15, 'description': 'High BP is a major risk factor'},
            'cholesterol': {'weight': 0.15, 'description': 'High cholesterol increases risk'},
            'max_heart_rate': {'weight': 0.1, 'description': 'Abnormal heart rate can indicate issues'},
            'oldpeak': {'weight': 0.2, 'description': 'ST depression is a strong indicator'},
            'exercise_induced_angina': {'weight': 0.15, 'description': 'Exercise-induced pain is significant'},
            'vessels_colored_by_flourosopy': {'weight': 0.15, 'description': 'More vessels indicate severity'}
        }
        
        # Calculate simple risk score
        risk_score = 0
        contributing_factors = []
        
        for factor, info in clinical_factors.items():
            if factor in input_data:
                # Simple risk calculation based on clinical knowledge
                if factor == 'age' and input_data[factor] > 45:
                    risk_score += info['weight'] * (input_data[factor] - 45) / 30
                    contributing_factors.append(f"Age ({input_data[factor]} years): +{info['weight']*100:.1f}%")
                
                elif factor == 'resting_blood_pressure' and input_data[factor] > 130:
                    risk_score += info['weight'] * (input_data[factor] - 130) / 50
                    contributing_factors.append(f"High BP ({input_data[factor]} mmHg): +{info['weight']*100:.1f}%")
                
                elif factor == 'cholesterol' and input_data[factor] > 200:
                    risk_score += info['weight'] * (input_data[factor] - 200) / 100
                    contributing_factors.append(f"High cholesterol ({input_data[factor]} mg/dl): +{info['weight']*100:.1f}%")
                
                elif factor == 'oldpeak' and input_data[factor] > 1:
                    risk_score += info['weight'] * input_data[factor]
                    contributing_factors.append(f"ST depression ({input_data[factor]}): +{info['weight']*100:.1f}%")
                
                elif factor == 'exercise_induced_angina' and input_data[factor] == 1:
                    risk_score += info['weight']
                    contributing_factors.append(f"Exercise-induced angina: +{info['weight']*100:.1f}%")
        
        # Display contributing factors
        st.write("### Key Risk Factors")
        for factor in contributing_factors[:5]:  # Show top 5 factors
            st.write(f"• {factor}")
        
        # Clinical recommendations
        st.write("### Clinical Recommendations")
        if prediction == 1:
            st.warning("""
            **Based on the prediction, consider the following:**
            - Consult with a cardiologist for comprehensive evaluation
            - Consider lifestyle modifications (diet, exercise, stress management)
            - Monitor blood pressure and cholesterol regularly
            - Discuss medication options with your healthcare provider
            - Consider additional tests like stress test or echocardiogram
            """)
        else:
            st.success("""
            **Maintenance Recommendations:**
            - Continue regular health check-ups
            - Maintain healthy lifestyle habits
            - Monitor modifiable risk factors
            - Stay physically active with regular exercise
            - Maintain balanced diet and healthy weight
            """)
    
    def display_dataset_overview(self):
        """Display dataset overview"""
        st.markdown("""
        ## Welcome to CardioPredictAI!
        
        This system uses machine learning to assess heart disease risk with clinical transparency.
        
        ### How to use:
        1. Fill in the patient information in the sidebar
        2. Select your preferred prediction model
        3. Click the 'Predict Heart Disease Risk' button
        4. View the risk assessment and explanations
        
        ### Dataset Overview:
        """)
        
        # Display basic dataset info
        col1, col2, col3, col4 = st.columns(4)
        
        total_patients = len(self.df_display)
        col1.metric("Total Patients", total_patients)
        
        if 'target' in self.df_display.columns:
            try:
                disease_count = self.df_display['target'].sum()
                disease_pct = (disease_count / total_patients) * 100
                col2.metric("With Heart Disease", f"{disease_count} ({disease_pct:.1f}%)")
            except:
                col2.metric("With Heart Disease", "N/A")
        
        if 'age' in self.df_display.columns:
            try:
                avg_age = self.df_display['age'].mean()
                col3.metric("Average Age", f"{avg_age:.1f} years")
            except:
                col3.metric("Average Age", "N/A")
        
        col4.metric("Features Available", "13 medical parameters")
    
    def run(self):
        """Run the Streamlit application"""
        # Main title
        st.markdown('<div class="main-header">❤️ CardioPredictAI</div>', unsafe_allow_html=True)
        st.markdown('<div style="text-align: center; font-size: 1.2rem; color: #666; margin-bottom: 2rem;">Explainable Heart Disease Risk Assessment System</div>', unsafe_allow_html=True)
        
        if self.submitted:
            try:
                # Preprocess input
                input_features, input_data = self.preprocess_input()
                
                if input_features is None:
                    st.error("Failed to preprocess input data")
                    return
                
                # Get selected model
                model = self.models[self.selected_model]
                
                # Make prediction
                prediction = model.predict([input_features])[0]
                probability = model.predict_proba([input_features])[0]
                
                # Display results
                self.display_prediction_result(prediction, probability, input_data)
                
                # Generate simple explanations
                self.generate_simple_explanation(prediction, probability, input_data)
                
            except Exception as e:
                st.error(f"Error during prediction: {str(e)}")
                st.info("""
                **Troubleshooting steps:**
                1. Make sure models are trained: `python scripts/train_models.py`
                2. Check if all required files exist in the `models/` directory
                3. Ensure the preprocessor is compatible with the models
                """)
        
        else:
            # Display welcome message and dataset overview
            self.display_dataset_overview()

# Run the application
if __name__ == "__main__":
    app = CardioPredictApp()
    app.run()