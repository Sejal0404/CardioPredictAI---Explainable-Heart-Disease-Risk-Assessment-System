import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler

class LIMEExplainer:
    def __init__(self, model, training_data, feature_names, class_names=None, mode='classification'):
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names if class_names else ['No Disease', 'Disease']
        self.mode = mode
        
        # Create LIME explainer
        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=training_data,
            feature_names=feature_names,
            class_names=self.class_names,
            mode=mode,
            discretize_continuous=True,
            random_state=42
        )
    
    def explain_instance(self, instance, num_features=10, labels=(1,)):
        """Generate LIME explanation for a single instance"""
        if isinstance(instance, pd.Series):
            instance = instance.values
        elif isinstance(instance, list):
            instance = np.array(instance)
        
        # Generate explanation
        explanation = self.explainer.explain_instance(
            data_row=instance,
            predict_fn=self.model.predict_proba,
            num_features=num_features,
            top_labels=len(labels),
            labels=labels
        )
        
        return explanation
    
    def create_explanation_plot(self, explanation, label=1):
        """Create LIME explanation visualization"""
        # Get explanation details
        try:
            exp_list = explanation.as_list(label=label)
        except KeyError:
            # If label not available, try the other label (for binary classification)
            other_label = 0 if label == 1 else 1
            exp_list = explanation.as_list(label=other_label)
            label = other_label  # Update label for title

        # Separate features and scores
        features = [item[0] for item in exp_list]
        scores = [item[1] for item in exp_list]

        # Color based on positive/negative contribution
        colors = ['green' if score > 0 else 'red' for score in scores]

        # Create horizontal bar chart
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=features,
            x=scores,
            orientation='h',
            marker_color=colors,
            hovertemplate='<b>%{y}</b><br>Contribution: %{x:.3f}<extra></extra>'
        ))

        fig.update_layout(
            title=f'LIME Explanation (Class: {self.class_names[label]})',
            xaxis_title='Feature Contribution',
            yaxis_title='Features',
            showlegend=False,
            height=400
        )

        return fig
    
    def get_explanation_dataframe(self, explanation, label=1):
        """Convert LIME explanation to dataframe"""
        try:
            exp_list = explanation.as_list(label=label)
        except KeyError:
            # If label not available, try the other label (for binary classification)
            other_label = 0 if label == 1 else 1
            exp_list = explanation.as_list(label=other_label)

        df = pd.DataFrame(exp_list, columns=['Feature', 'Contribution'])
        df['Absolute_Contribution'] = df['Contribution'].abs()
        df = df.sort_values('Absolute_Contribution', ascending=False)
        df = df.drop('Absolute_Contribution', axis=1)

        return df
    
    def create_combined_explanation(self, instance, num_features=10):
        """Create explanation for all classes"""
        explanation = self.explain_instance(instance, num_features=num_features, labels=[0, 1])
        
        # Create subplots for both classes
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=[f'LIME Explanation: {self.class_names[0]}', 
                          f'LIME Explanation: {self.class_names[1]}']
        )
        
        for i, label in enumerate([0, 1]):
            exp_list = explanation.as_list(label=label)
            features = [item[0] for item in exp_list]
            scores = [item[1] for item in exp_list]
            colors = ['green' if score > 0 else 'red' for score in scores]
            
            fig.add_trace(
                go.Bar(
                    y=features,
                    x=scores,
                    orientation='h',
                    marker_color=colors,
                    name=self.class_names[label]
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            height=400,
            showlegend=False,
            title_text="LIME Explanations for Both Classes"
        )
        
        return fig