import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
from src.data.data_loader import DataLoader
from src.data.data_preprocessor import DataPreprocessor
from src.models.interpretable_models import InterpretableModels
from src.models.ensemble_models import EnsembleModels
from src.evaluation.medical_metrics import MedicalMetrics
from src.utils.helpers import load_config, save_model, ensure_directory
import joblib
import yaml

def main():
    print("=== CardioPredictAI Model Training ===")
    
    # Load configuration
    config = load_config('config/model_config.yaml')
    
    # Create directories
    ensure_directory('models')
    ensure_directory('results')
    
    # Load data
    print("Loading data...")
    data_loader = DataLoader()
    df = data_loader.load_data()
    
    # Preprocess data
    print("Preprocessing data...")
    preprocessor = DataPreprocessor(random_state=config['data']['random_state'])
    X_train, X_test, y_train, y_test, feature_names = preprocessor.preprocess_data(
        df, test_size=config['data']['test_size']
    )
    
    # Save preprocessor
    preprocessor.save_preprocessor('models/preprocessor.joblib')
    print("Preprocessor saved.")
    
    # Initialize models
    interpretable_models = InterpretableModels(random_state=config['data']['random_state'])
    ensemble_models = EnsembleModels(random_state=config['data']['random_state'])
    
    # Train interpretable models
    print("\nTraining interpretable models...")
    
    # Logistic Regression
    print("Training Logistic Regression...")
    lr_model = interpretable_models.train_logistic_regression(X_train, y_train)
    print(f"Logistic Regression trained with best params: {interpretable_models.best_params['logistic_regression']}")
    
    # Decision Tree
    print("Training Decision Tree...")
    dt_model = interpretable_models.train_decision_tree(X_train, y_train)
    print(f"Decision Tree trained with best params: {interpretable_models.best_params['decision_tree']}")
    
    # Train ensemble models
    print("\nTraining ensemble models...")
    
    # Random Forest
    print("Training Random Forest...")
    rf_model = ensemble_models.train_random_forest(X_train, y_train)
    print(f"Random Forest trained with best params: {ensemble_models.best_params['random_forest']}")
    
    # XGBoost
    print("Training XGBoost...")
    xgb_model = ensemble_models.train_xgboost(X_train, y_train)
    print(f"XGBoost trained with best params: {ensemble_models.best_params['xgboost']}")
    
    # Voting Classifier
    print("Training Voting Classifier...")
    estimators = [
        ('lr', lr_model),
        ('rf', rf_model),
        ('xgb', xgb_model)
    ]
    voting_model = ensemble_models.train_voting_classifier(X_train, y_train, estimators)
    print("Voting Classifier trained.")
    
    # Save models
    print("\nSaving models...")
    interpretable_models.save_model('logistic_regression', 'models/logistic_regression.joblib')
    interpretable_models.save_model('decision_tree', 'models/decision_tree.joblib')
    ensemble_models.save_model('random_forest', 'models/random_forest.joblib')
    ensemble_models.save_model('xgboost', 'models/xgboost.joblib')
    ensemble_models.save_model('voting_classifier', 'models/voting_classifier.joblib')
    
    # Evaluate models
    print("\nEvaluating models...")
    medical_metrics = MedicalMetrics(prevalence=y_test.mean())
    
    models_to_evaluate = {
        'Logistic Regression': (interpretable_models.models['logistic_regression'], X_test, y_test),
        'Decision Tree': (interpretable_models.models['decision_tree'], X_test, y_test),
        'Random Forest': (ensemble_models.models['random_forest'], X_test, y_test),
        'XGBoost': (ensemble_models.models['xgboost'], X_test, y_test),
        'Voting Classifier': (ensemble_models.models['voting_classifier'], X_test, y_test)
    }
    
    evaluation_results = {}
    
    for model_name, (model, X, y) in models_to_evaluate.items():
        print(f"Evaluating {model_name}...")
        
        # Predictions
        y_pred = model.predict(X)
        y_prob = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X)
        
        # Calculate metrics
        report = medical_metrics.create_clinical_performance_report(y, y_pred, y_prob, model_name)
        evaluation_results[model_name] = report
    
    # Save evaluation results
    from src.utils.helpers import save_results
    save_results(evaluation_results, 'results/model_evaluation.json')
    
    print("\n=== Training Complete ===")
    print(f"Models saved to: models/")
    print(f"Evaluation results saved to: results/model_evaluation.json")
    
    # Print best model
    best_model = max(evaluation_results.items(), 
                    key=lambda x: x[1]['diagnostic_metrics']['accuracy'])
    print(f"\nBest model: {best_model[0]} (Accuracy: {best_model[1]['diagnostic_metrics']['accuracy']:.3f})")

if __name__ == "__main__":
    main()