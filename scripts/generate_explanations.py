import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
from src.data.data_loader import DataLoader
from src.data.data_preprocessor import DataPreprocessor
from src.explainability.shap_explainer import SHAPExplainer
from src.explainability.lime_explainer import LIMEExplainer
from src.explainability.clinical_explanations import ClinicalInterpreter
from src.utils.helpers import load_model, ensure_directory, save_results
import joblib

def main():
    print("=== CardioPredictAI Explanation Generation ===")
    
    # Create directories
    ensure_directory('explanations')
    ensure_directory('explanations/shap')
    ensure_directory('explanations/lime')
    ensure_directory('explanations/clinical')
    
    # Load data
    print("Loading data...")
    data_loader = DataLoader()
    df = data_loader.load_data()
    
    # Load preprocessor and models
    print("Loading preprocessor and models...")
    preprocessor = DataPreprocessor()
    preprocessor.load_preprocessor('models/preprocessor.joblib')
    
    models = {
        'logistic_regression': load_model('models/logistic_regression.joblib'),
        'random_forest': load_model('models/random_forest.joblib'),
        'xgboost': load_model('models/xgboost.joblib')
    }
    
    # Preprocess data
    X_train, X_test, y_train, y_test, feature_names = preprocessor.preprocess_data(df)
    
    # Initialize explainers and interpreter
    clinical_interpreter = ClinicalInterpreter(
        data_loader.get_feature_descriptions(),
        data_loader.get_clinical_ranges()
    )
    
    # Generate explanations for each model
    for model_name, model in models.items():
        print(f"\nGenerating explanations for {model_name}...")
        
        # SHAP explanations
        print("  Generating SHAP explanations...")
        shap_explainer = SHAPExplainer(model, feature_names)
        
        # Global feature importance
        shap_global_fig, shap_importance = shap_explainer.global_feature_importance(X_test)
        shap_importance.to_csv(f'explanations/shap/{model_name}_global_importance.csv', index=False)
        
        # Local explanations for a few instances
        sample_indices = [0, 10, 20]  # Sample instances to explain
        local_explanations = {}
        
        for idx in sample_indices:
            instance = X_test.iloc[idx]
            shap_values = shap_explainer.explain_instance(instance)
            local_explanations[idx] = {
                'shap_values': shap_values,
                'actual_label': y_test.iloc[idx],
                'prediction': model.predict_proba(instance.values.reshape(1, -1))[0]
            }
        
        # Save SHAP explanations
        joblib.dump(local_explanations, f'explanations/shap/{model_name}_local_explanations.joblib')
        
        # LIME explanations
        print("  Generating LIME explanations...")
        lime_explainer = LIMEExplainer(model, X_train.values, feature_names)
        
        lime_explanations = {}
        for idx in sample_indices:
            instance = X_test.iloc[idx]
            explanation = lime_explainer.explain_instance(instance.values)
            lime_df = lime_explainer.get_explanation_dataframe(explanation)
            lime_explanations[idx] = {
                'explanation': explanation,
                'explanation_df': lime_df.to_dict('records'),
                'actual_label': y_test.iloc[idx]
            }
        
        # Save LIME explanations
        save_results(lime_explanations, f'explanations/lime/{model_name}_explanations.json')
        
        # Clinical interpretations
        print("  Generating clinical interpretations...")
        clinical_interpretations = {}
        
        for idx in sample_indices:
            instance = X_test.iloc[idx]
            prediction = model.predict(instance.values.reshape(1, -1))[0]
            probability = model.predict_proba(instance.values.reshape(1, -1))[0]
            
            # Get feature contributions (using SHAP values)
            shap_values = shap_explainer.explain_instance(instance)
            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

            feature_contributions = []
            for i, (feature, value) in enumerate(zip(feature_names, instance)):
                contribution = shap_values[i] if len(shap_values.shape) == 1 else shap_values[0][i]
                # Ensure contribution is a scalar
                if hasattr(contribution, '__len__') and len(contribution) > 1:
                    contribution = contribution[0]  # Take first element if array
                contribution = float(contribution)
                interpretation = clinical_interpreter.interpret_feature_contribution(
                    feature, value, contribution, prediction
                )
                feature_contributions.append(interpretation)
            
            # Sort by absolute contribution
            feature_contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)
            
            # Generate clinical summary
            clinical_summary = clinical_interpreter.generate_clinical_summary(
                prediction, probability, feature_contributions
            )
            
            clinical_interpretations[idx] = {
                'feature_contributions': feature_contributions,
                'clinical_summary': clinical_summary,
                'prediction': int(prediction),
                'probability': float(probability[1])
            }
        
        # Save clinical interpretations
        save_results(clinical_interpretations, f'explanations/clinical/{model_name}_interpretations.json')
    
    print("\n=== Explanation Generation Complete ===")
    print("Explanations saved to: explanations/")

if __name__ == "__main__":
    main()