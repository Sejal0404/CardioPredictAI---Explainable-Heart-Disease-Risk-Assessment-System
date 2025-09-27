import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc

class MedicalVisualizations:
    def __init__(self):
        self.color_scheme = {
            'disease': '#FF6B6B',
            'no_disease': '#4ECDC4',
            'neutral': '#45B7D1',
            'highlight': '#FFA07A'
        }
    
    def create_confusion_matrix_plot(self, y_true, y_pred, class_names=None):
        """Create interactive confusion matrix plot"""
        if class_names is None:
            class_names = ['No Disease', 'Disease']
        
        cm = confusion_matrix(y_true, y_pred)
        cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            hoverinfo='z',
            text=[[f'{count}<br>({perc:.1f}%)' for count, perc in zip(row, perc_row)] 
                  for row, perc_row in zip(cm, cm_percentage)],
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale='Blues',
            showscale=True
        ))
        
        fig.update_layout(
            title='Confusion Matrix',
            xaxis_title='Predicted Label',
            yaxis_title='True Label',
            width=500,
            height=500
        )
        
        return fig
    
    def create_roc_curve(self, y_true, y_prob, model_name=None):
        """Create ROC curve with AUC"""
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        fig = go.Figure()
        
        # ROC curve
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'ROC curve (AUC = {roc_auc:.3f})',
            line=dict(color=self.color_scheme['disease'], width=3)
        ))
        
        # Diagonal reference line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random classifier',
            line=dict(color='gray', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f'ROC Curve{"" if model_name is None else " - " + model_name}',
            xaxis_title='False Positive Rate (1 - Specificity)',
            yaxis_title='True Positive Rate (Sensitivity)',
            width=600,
            height=500,
            showlegend=True
        )
        
        return fig
    
    def create_precision_recall_curve(self, y_true, y_prob, model_name=None, prevalence=None):
        """Create Precision-Recall curve"""
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(recall, precision)
        
        fig = go.Figure()
        
        # PR curve
        fig.add_trace(go.Scatter(
            x=recall, y=precision,
            mode='lines',
            name=f'PR curve (AUC = {pr_auc:.3f})',
            line=dict(color=self.color_scheme['neutral'], width=3)
        ))
        
        # Prevalence line
        if prevalence is not None:
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[prevalence, prevalence],
                mode='lines',
                name=f'Prevalence ({prevalence:.3f})',
                line=dict(color='gray', width=2, dash='dash')
            ))
        
        fig.update_layout(
            title=f'Precision-Recall Curve{"" if model_name is None else " - " + model_name}',
            xaxis_title='Recall (Sensitivity)',
            yaxis_title='Precision',
            width=600,
            height=500,
            showlegend=True
        )
        
        return fig
    
    def create_feature_importance_plot(self, importance_df, top_n=15):
        """Create feature importance bar plot"""
        # Sort and select top features
        importance_df = importance_df.sort_values('importance', ascending=True).tail(top_n)
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            y=importance_df['feature'],
            x=importance_df['importance'],
            orientation='h',
            marker_color=self.color_scheme['neutral'],
            hovertemplate='<b>%{y}</b><br>Importance: %{x:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title='Feature Importance',
            xaxis_title='Importance Score',
            yaxis_title='Features',
            height=400 + (top_n * 20),
            showlegend=False
        )
        
        return fig
    
    def create_calibration_plot(self, y_true, y_prob, n_bins=10):
        """Create probability calibration plot"""
        # Bin probabilities
        bins = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_true_prop = []
        bin_pred_mean = []
        bin_counts = []
        
        for i in range(len(bins) - 1):
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
            if mask.sum() > 0:
                bin_true_prop.append(y_true[mask].mean())
                bin_pred_mean.append(y_prob[mask].mean())
                bin_counts.append(mask.sum())
        
        fig = go.Figure()
        
        # Calibration curve
        fig.add_trace(go.Scatter(
            x=bin_pred_mean, y=bin_true_prop,
            mode='markers+lines',
            name='Calibration',
            marker=dict(size=8, color=self.color_scheme['disease']),
            line=dict(width=3)
        ))
        
        # Perfect calibration line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Perfect calibration',
            line=dict(color='gray', width=2, dash='dash')
        ))
        
        # Add bin counts as text
        for i, (x, y, count) in enumerate(zip(bin_pred_mean, bin_true_prop, bin_counts)):
            fig.add_annotation(
                x=x, y=y,
                text=str(count),
                showarrow=False,
                yshift=10,
                font=dict(size=10)
            )
        
        fig.update_layout(
            title='Probability Calibration Plot',
            xaxis_title='Mean Predicted Probability',
            yaxis_title='Actual Proportion Positive',
            width=600,
            height=500,
            showlegend=True
        )
        
        return fig
    
    def create_shap_summary_plot(self, shap_values, features, feature_names=None, max_display=20):
        """Create SHAP summary plot"""
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(features.shape[1])]
        
        # Calculate mean absolute SHAP values
        if len(shap_values.shape) == 3:
            shap_values = shap_values[:, :, 1]  # For binary classification, use class 1
        
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        # Create dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': mean_abs_shap
        }).sort_values('importance', ascending=True).tail(max_display)
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            y=importance_df['feature'],
            x=importance_df['importance'],
            orientation='h',
            marker_color=self.color_scheme['highlight']
        ))
        
        fig.update_layout(
            title='SHAP Feature Importance Summary',
            xaxis_title='Mean |SHAP Value|',
            yaxis_title='Features',
            height=400 + (max_display * 15),
            showlegend=False
        )
        
        return fig
    
    def create_multiple_roc_curves(self, y_true_list, y_prob_list, model_names):
        """Create ROC curves for multiple models"""
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set3
        
        for i, (y_true, y_prob, name) in enumerate(zip(y_true_list, y_prob_list, model_names)):
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'{name} (AUC = {roc_auc:.3f})',
                line=dict(color=colors[i % len(colors)], width=3)
            ))
        
        # Diagonal reference line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random classifier',
            line=dict(color='gray', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title='ROC Curves - Model Comparison',
            xaxis_title='False Positive Rate (1 - Specificity)',
            yaxis_title='True Positive Rate (Sensitivity)',
            width=700,
            height=500,
            showlegend=True
        )
        
        return fig