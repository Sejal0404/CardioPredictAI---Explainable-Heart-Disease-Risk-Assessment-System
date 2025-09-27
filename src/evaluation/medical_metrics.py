import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve, auc
from scipy import stats

class MedicalMetrics:
    def __init__(self, prevalence=0.5):
        self.prevalence = prevalence  # Disease prevalence in population
    
    def calculate_diagnostic_metrics(self, y_true, y_pred, y_prob):
        """Calculate medical diagnostic metrics"""
        from sklearn.metrics import confusion_matrix
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        metrics = {
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'negative_predictive_value': tn / (tn + fn) if (tn + fn) > 0 else 0,
            'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
            'false_negative_rate': fn / (fn + tp) if (fn + tp) > 0 else 0,
            'accuracy': (tp + tn) / (tp + tn + fp + fn),
            'f1_score': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        }
        
        # Calculate likelihood ratios
        metrics['positive_likelihood_ratio'] = (
            metrics['sensitivity'] / (1 - metrics['specificity']) 
            if (1 - metrics['specificity']) > 0 else float('inf')
        )
        metrics['negative_likelihood_ratio'] = (
            (1 - metrics['sensitivity']) / metrics['specificity'] 
            if metrics['specificity'] > 0 else float('inf')
        )
        
        # Calculate diagnostic odds ratio
        metrics['diagnostic_odds_ratio'] = (
            (tp * tn) / (fp * fn) if (fp * fn) > 0 else float('inf')
        )
        
        return metrics
    
    def calculate_auc_metrics(self, y_true, y_prob):
        """Calculate AUC and related metrics"""
        # ROC AUC
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        # Precision-Recall AUC
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(recall, precision)
        
        # Calculate Youden's J statistic
        youdens_j = tpr - fpr
        optimal_idx = np.argmax(youdens_j)
        optimal_threshold = _[optimal_idx] if len(_) > optimal_idx else 0.5
        
        return {
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'optimal_threshold': optimal_threshold,
            'sensitivity_at_optimal': tpr[optimal_idx],
            'specificity_at_optimal': 1 - fpr[optimal_idx]
        }
    
    def calculate_brier_score(self, y_true, y_prob):
        """Calculate Brier score for probability calibration"""
        return np.mean((y_prob - y_true) ** 2)
    
    def calculate_net_benefit(self, y_true, y_prob, threshold):
        """Calculate net benefit for decision curve analysis"""
        # Simplified net benefit calculation
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        n = len(y_true)
        net_benefit = (tp / n) - (fp / n) * (threshold / (1 - threshold))
        
        return net_benefit
    
    def bootstrap_confidence_intervals(self, y_true, y_pred, y_prob, n_bootstrap=1000, alpha=0.95):
        """Calculate bootstrap confidence intervals for metrics"""
        metrics_list = []
        n_samples = len(y_true)
        
        for _ in range(n_bootstrap):
            # Bootstrap sample
            indices = np.random.choice(n_samples, n_samples, replace=True)
            y_true_boot = y_true.iloc[indices] if hasattr(y_true, 'iloc') else y_true[indices]
            y_pred_boot = y_pred[indices]
            y_prob_boot = y_prob[indices]
            
            metrics = self.calculate_diagnostic_metrics(y_true_boot, y_pred_boot, y_prob_boot)
            metrics_list.append(metrics)
        
        # Calculate confidence intervals
        metrics_df = pd.DataFrame(metrics_list)
        ci_lower = (1 - alpha) / 2
        ci_upper = 1 - ci_lower
        
        confidence_intervals = {}
        for metric in metrics_df.columns:
            confidence_intervals[metric] = {
                'mean': metrics_df[metric].mean(),
                'lower': np.percentile(metrics_df[metric], ci_lower * 100),
                'upper': np.percentile(metrics_df[metric], ci_upper * 100)
            }
        
        return confidence_intervals
    
    def create_clinical_performance_report(self, y_true, y_pred, y_prob, model_name):
        """Create comprehensive clinical performance report"""
        diagnostic_metrics = self.calculate_diagnostic_metrics(y_true, y_pred, y_prob)
        auc_metrics = self.calculate_auc_metrics(y_true, y_prob)
        brier_score = self.calculate_brier_score(y_true, y_prob)
        
        report = {
            'model_name': model_name,
            'sample_size': len(y_true),
            'prevalence': y_true.mean(),
            'diagnostic_metrics': diagnostic_metrics,
            'auc_metrics': auc_metrics,
            'brier_score': brier_score,
            'clinical_interpretation': self._interpret_clinical_performance(diagnostic_metrics)
        }
        
        return report
    
    def _interpret_clinical_performance(self, metrics):
        """Provide clinical interpretation of model performance"""
        sensitivity = metrics['sensitivity']
        specificity = metrics['specificity']
        accuracy = metrics['accuracy']
        
        interpretations = []
        
        # Sensitivity interpretation
        if sensitivity >= 0.9:
            interpretations.append("Excellent sensitivity - effectively identifies true cases")
        elif sensitivity >= 0.8:
            interpretations.append("Good sensitivity - identifies most true cases")
        elif sensitivity >= 0.7:
            interpretations.append("Moderate sensitivity - some cases may be missed")
        else:
            interpretations.append("Low sensitivity - many true cases may be missed")
        
        # Specificity interpretation
        if specificity >= 0.9:
            interpretations.append("Excellent specificity - minimal false positives")
        elif specificity >= 0.8:
            interpretations.append("Good specificity - few false positives")
        elif specificity >= 0.7:
            interpretations.append("Moderate specificity - some false positives expected")
        else:
            interpretations.append("Low specificity - many false positives expected")
        
        # Overall accuracy
        if accuracy >= 0.9:
            interpretations.append("High overall accuracy - reliable for clinical use")
        elif accuracy >= 0.8:
            interpretations.append("Good overall accuracy - suitable for screening")
        elif accuracy >= 0.7:
            interpretations.append("Moderate accuracy - use with clinical correlation")
        else:
            interpretations.append("Limited accuracy - requires careful interpretation")
        
        return interpretations