import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

class SHAPExplainer:
    def __init__(self, model, feature_names, class_names=None):
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names if class_names else ['No Disease', 'Disease']
        
        # Initialize explainer based on model type
        if hasattr(model, 'predict_proba'):
            self.explainer = shap.TreeExplainer(model) if hasattr(model, 'estimators_') else shap.Explainer(model, masker=shap.maskers.Independent(np.zeros((1, len(feature_names)))))
        else:
            self.explainer = shap.Explainer(model, masker=shap.maskers.Independent(np.zeros((1, len(feature_names)))))
    
    def explain_instance(self, instance, expected_value=None):
        """Generate SHAP explanation for a single instance"""
        if isinstance(instance, pd.Series):
            instance = instance.values.reshape(1, -1)
        elif isinstance(instance, list):
            instance = np.array(instance).reshape(1, -1)
        
        # Calculate SHAP values
        if hasattr(self.explainer, 'shap_values'):
            shap_values = self.explainer.shap_values(instance)
        else:
            shap_values = self.explainer(instance)
        
        return shap_values
    
    def global_feature_importance(self, X, plot_type='bar'):
        """Generate global feature importance plot"""
        if hasattr(self.explainer, 'shap_values'):
            shap_values = self.explainer.shap_values(X)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use class 1 (disease) values
        else:
            shap_values = self.explainer(X).values
        
        # Calculate mean absolute SHAP values
        if len(shap_values.shape) == 3:
            shap_values = shap_values[:, :, 1]  # For multi-class, use class 1
        
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        # Create feature importance dataframe
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': mean_abs_shap
        }).sort_values('importance', ascending=True)
        
        # Create plot
        if plot_type == 'bar':
            fig = go.Figure()
            fig.add_trace(go.Bar(
                y=importance_df['feature'],
                x=importance_df['importance'],
                orientation='h',
                marker_color='steelblue'
            ))
            fig.update_layout(
                title='Global Feature Importance (SHAP)',
                xaxis_title='Mean |SHAP Value|',
                yaxis_title='Features',
                height=400
            )
        else:
            # Summary plot
            fig = self._create_shap_summary_plot(shap_values, X)
        
        return fig, importance_df
    
    def _create_shap_summary_plot(self, shap_values, X):
        """Create SHAP summary plot"""
        # For simplicity, using bar chart as summary plot in Streamlit
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': mean_abs_shap
        }).sort_values('importance', ascending=True)
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=importance_df['feature'],
            x=importance_df['importance'],
            orientation='h',
            marker_color='steelblue'
        ))
        fig.update_layout(
            title='SHAP Feature Importance Summary',
            xaxis_title='Mean |SHAP Value|',
            yaxis_title='Features',
            height=400
        )
        return fig
    
    def local_explanation_plot(self, instance, shap_values):
        """Create local explanation plot for a single instance"""
        if isinstance(instance, pd.Series):
            instance = instance.values
        elif isinstance(instance, list):
            instance = np.array(instance)
        
        # Flatten shap values if needed
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        
        if len(shap_values.shape) > 1:
            shap_values = shap_values.flatten()
        
        # Create waterfall plot data
        base_value = self.explainer.expected_value
        if isinstance(base_value, np.ndarray):
            base_value = base_value[1] if len(base_value) > 1 else base_value[0]
        
        # Sort features by absolute SHAP value
        feature_order = np.argsort(np.abs(shap_values))[::-1]
        sorted_features = [self.feature_names[i] for i in feature_order]
        sorted_shap = shap_values[feature_order]
        sorted_values = instance[feature_order]
        
        # Create waterfall plot
        fig = go.Figure(go.Waterfall(
            name="Prediction",
            orientation="h",
            measure=["absolute"] + ["relative"] * len(sorted_features) + ["total"],
            x=[base_value] + list(sorted_shap) + [base_value + sum(sorted_shap)],
            y=["Base Value"] + sorted_features + ["Prediction"],
            connector={"line":{"color":"rgb(63, 63, 63)"}},
        ))
        
        fig.update_layout(
            title="SHAP Local Explanation",
            showlegend=False,
            height=500
        )
        
        return fig
    
    def dependence_plot(self, X, feature_name, interaction_index=None):
        """Create SHAP dependence plot"""
        feature_idx = self.feature_names.index(feature_name)
        
        if hasattr(self.explainer, 'shap_values'):
            shap_values = self.explainer.shap_values(X)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        else:
            shap_values = self.explainer(X).values
        
        if len(shap_values.shape) == 3:
            shap_values = shap_values[:, :, 1]
        
        # Create scatter plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=X.iloc[:, feature_idx],
            y=shap_values[:, feature_idx],
            mode='markers',
            marker=dict(size=6, opacity=0.6),
            name=feature_name
        ))
        
        fig.update_layout(
            title=f'SHAP Dependence Plot for {feature_name}',
            xaxis_title=feature_name,
            yaxis_title='SHAP Value',
            height=400
        )
        
        return fig