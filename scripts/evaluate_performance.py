import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
from src.data.data_loader import DataLoader
from src.data.data_preprocessor import DataPreprocessor
from src.evaluation.medical_metrics import MedicalMetrics
from src.evaluation.visualizations import MedicalVisualizations
from src.utils.helpers import load_model, ensure_directory, save_results
import plotly.io as pio

def main():
    print("=== CardioPredictAI Performance Evaluation ===")
    
    # Create directories
    ensure_directory('results')
    ensure_directory('results/plots')
    
    # Load data
    print("Loading data...")
    data_loader = DataLoader()
    df = data_loader.load_data()
    
    # Load preprocessor and models
    print("Loading models...")
    preprocessor = DataPreprocessor()
    preprocessor.load_preprocessor('models/preprocessor.joblib')
    
    models = {
        'Logistic Regression': load_model('models/logistic_regression.joblib'),
        'Decision Tree': load_model('models/decision_tree.joblib'),
        'Random Forest': load_model('models/random_forest.joblib'),
        'XGBoost': load_model('models/xgboost.joblib'),
        'Voting Classifier': load_model('models/voting_classifier.joblib')
    }
    
    # Preprocess data
    X_train, X_test, y_train, y_test, feature_names = preprocessor.preprocess_data(df)
    
    # Initialize metrics and visualizations
    medical_metrics = MedicalMetrics(prevalence=y_test.mean())
    visualizations = MedicalVisualizations()
    
    # Evaluate each model
    print("Evaluating models...")
    results = {}
    plots = {}
    
    for model_name, model in models.items():
        print(f"Evaluating {model_name}...")
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_test)
        
        # Calculate metrics
        metrics = medical_metrics.calculate_diagnostic_metrics(y_test, y_pred, y_prob)
        auc_metrics = medical_metrics.calculate_auc_metrics(y_test, y_prob)
        brier_score = medical_metrics.calculate_brier_score(y_test, y_prob)
        
        # Bootstrap confidence intervals
        ci_results = medical_metrics.bootstrap_confidence_intervals(y_test, y_pred, y_prob)
        
        results[model_name] = {
            'metrics': metrics,
            'auc_metrics': auc_metrics,
            'brier_score': brier_score,
            'confidence_intervals': ci_results
        }
        
        # Create visualizations
        # Confusion Matrix
        cm_fig = visualizations.create_confusion_matrix_plot(y_test, y_pred)
        pio.write_image(cm_fig, f'results/plots/{model_name}_confusion_matrix.png')
        
        # ROC Curve
        roc_fig = visualizations.create_roc_curve(y_test, y_prob, model_name)
        pio.write_image(roc_fig, f'results/plots/{model_name}_roc_curve.png')
        
        # Precision-Recall Curve
        pr_fig = visualizations.create_precision_recall_curve(y_test, y_prob, model_name, y_test.mean())
        pio.write_image(pr_fig, f'results/plots/{model_name}_pr_curve.png')
        
        plots[model_name] = {
            'confusion_matrix': cm_fig,
            'roc_curve': roc_fig,
            'pr_curve': pr_fig
        }
    
    # Create comparison plots
    print("Creating comparison plots...")
    
    # Multiple ROC curves
    y_prob_list = []
    model_names = []
    for model_name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_test)
        y_prob_list.append(y_prob)
        model_names.append(model_name)
    
    roc_comparison_fig = visualizations.create_multiple_roc_curves(
        [y_test] * len(y_prob_list), y_prob_list, model_names
    )
    pio.write_image(roc_comparison_fig, 'results/plots/model_comparison_roc.png')
    
    # Save results
    print("Saving results...")
    save_results(results, 'results/performance_metrics.json')
    
    # Create summary table
    summary_data = []
    for model_name, result in results.items():
        summary_data.append({
            'Model': model_name,
            'Accuracy': f"{result['metrics']['accuracy']:.3f}",
            'Sensitivity': f"{result['metrics']['sensitivity']:.3f}",
            'Specificity': f"{result['metrics']['specificity']:.3f}",
            'Precision': f"{result['metrics']['precision']:.3f}",
            'F1-Score': f"{result['metrics']['f1_score']:.3f}",
            'ROC AUC': f"{result['auc_metrics']['roc_auc']:.3f}",
            'PR AUC': f"{result['auc_metrics']['pr_auc']:.3f}",
            'Brier Score': f"{result['brier_score']:.3f}"
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('results/performance_summary.csv', index=False)
    
    # Print best performing model
    best_model = max(results.items(), key=lambda x: x[1]['metrics']['accuracy'])
    print(f"\nBest performing model: {best_model[0]}")
    print(f"Accuracy: {best_model[1]['metrics']['accuracy']:.3f}")
    print(f"ROC AUC: {best_model[1]['auc_metrics']['roc_auc']:.3f}")
    
    print("\n=== Evaluation Complete ===")
    print("Results saved to: results/")
    print("Plots saved to: results/plots/")

if __name__ == "__main__":
    main()