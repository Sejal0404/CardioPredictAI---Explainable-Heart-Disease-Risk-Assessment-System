import pandas as pd
import numpy as np

class ClinicalInterpreter:
    def __init__(self, feature_descriptions=None, clinical_ranges=None):
        self.feature_descriptions = feature_descriptions or self._get_default_descriptions()
        self.clinical_ranges = clinical_ranges or self._get_default_ranges()
        
    def _get_default_descriptions(self):
        """Get default feature descriptions"""
        return {
            'age': 'Patient age in years',
            'sex': 'Biological sex (1: Male, 0: Female)',
            'chest_pain_type': 'Type of chest pain (0-3)',
            'resting_blood_pressure': 'Resting blood pressure in mm Hg',
            'cholesterol': 'Serum cholesterol in mg/dl',
            'fasting_blood_sugar': 'Fasting blood sugar > 120 mg/dl',
            'rest_ecg': 'Resting electrocardiographic results',
            'max_heart_rate': 'Maximum heart rate achieved',
            'exercise_induced_angina': 'Exercise-induced chest pain',
            'oldpeak': 'ST depression induced by exercise',
            'slope': 'Slope of peak exercise ST segment',
            'vessels_colored_by_flourosopy': 'Number of major vessels colored by fluoroscopy',
            'thalassemia': 'Thalassemia type'
        }
    
    def _get_default_ranges(self):
        """Get default clinical ranges"""
        return {
            'age': {'normal': (18, 65), 'high_risk': (65, 100)},
            'resting_blood_pressure': {'normal': (90, 120), 'elevated': (120, 130), 'high': (130, 180)},
            'cholesterol': {'optimal': (0, 200), 'borderline': (200, 240), 'high': (240, 300)},
            'max_heart_rate': {'normal_resting': (60, 100), 'target_exercise': (120, 170)},
            'oldpeak': {'normal': (0, 1), 'mild': (1, 2), 'significant': (2, 4)}
        }
    
    def interpret_feature_contribution(self, feature_name, feature_value, contribution, prediction):
        """Provide clinical interpretation for a feature's contribution"""
        description = self.feature_descriptions.get(feature_name, feature_name)
        
        # Determine if feature value is clinically significant
        clinical_significance = self._assess_clinical_significance(feature_name, feature_value)
        
        # Interpret contribution direction
        if contribution > 0:
            direction = "increases"
            risk_effect = "higher"
        else:
            direction = "decreases"
            risk_effect = "lower"
        
        # Create interpretation
        interpretation = {
            'feature': feature_name,
            'description': description,
            'value': feature_value,
            'contribution': contribution,
            'clinical_significance': clinical_significance,
            'interpretation': f"This value {direction} the risk of heart disease.",
            'clinical_context': self._get_clinical_context(feature_name, feature_value)
        }
        
        return interpretation
    
    def _assess_clinical_significance(self, feature_name, feature_value):
        """Assess if a feature value is clinically significant"""
        if feature_name not in self.clinical_ranges:
            return "Unknown clinical significance"
        
        ranges = self.clinical_ranges[feature_name]
        
        if feature_name == 'age':
            if feature_value > ranges['high_risk'][0]:
                return "High risk (advanced age)"
            elif feature_value > ranges['normal'][1]:
                return "Moderate risk"
            else:
                return "Normal range"
        
        elif feature_name == 'resting_blood_pressure':
            if feature_value >= ranges['high'][0]:
                return "High risk (hypertension)"
            elif feature_value >= ranges['elevated'][0]:
                return "Elevated risk"
            else:
                return "Normal range"
        
        elif feature_name == 'cholesterol':
            if feature_value >= ranges['high'][0]:
                return "High risk (hypercholesterolemia)"
            elif feature_value >= ranges['borderline'][0]:
                return "Borderline high"
            else:
                return "Optimal range"
        
        elif feature_name == 'max_heart_rate':
            if feature_value < ranges['normal_resting'][0]:
                return "Abnormally low"
            elif feature_value > ranges['target_exercise'][1]:
                return "Abnormally high"
            else:
                return "Within expected range"
        
        elif feature_name == 'oldpeak':
            if feature_value >= ranges['significant'][0]:
                return "Significant ST depression"
            elif feature_value >= ranges['mild'][0]:
                return "Mild ST depression"
            else:
                return "Normal"
        
        return "Standard clinical range"
    
    def _get_clinical_context(self, feature_name, feature_value):
        """Provide clinical context for feature values"""
        contexts = {
            'age': "Advanced age is a non-modifiable risk factor for cardiovascular disease.",
            'sex': "Males generally have higher risk of heart disease at younger ages.",
            'resting_blood_pressure': "Hypertension is a major modifiable risk factor for CVD.",
            'cholesterol': "High cholesterol contributes to atherosclerosis development.",
            'max_heart_rate': "Abnormal heart rate responses can indicate cardiovascular issues.",
            'exercise_induced_angina': "Exercise-induced chest pain is a classic angina symptom.",
            'oldpeak': "ST segment depression can indicate myocardial ischemia.",
            'vessels_colored_by_flourosopy': "More vessels affected indicates more severe CAD.",
            'thalassemia': "Certain thalassemia types can affect cardiovascular health."
        }
        
        return contexts.get(feature_name, "Standard cardiovascular risk factor.")
    
    def generate_clinical_summary(self, prediction, probability, top_features):
        """Generate overall clinical summary"""
        risk_level = "high" if prediction == 1 else "low"
        confidence = "high" if max(probability) > 0.8 else "moderate" if max(probability) > 0.6 else "low"
        
        summary = {
            'risk_assessment': f"{risk_level.capitalize()} risk of heart disease",
            'confidence': f"{confidence.capitalize()} confidence",
            'probability': f"{probability[1]*100:.1f}% probability of disease",
            'key_factors': [],
            'recommendations': []
        }
        
        # Analyze key factors
        for feature in top_features[:3]:  # Top 3 contributing features
            if feature['contribution'] > 0:
                summary['key_factors'].append(
                    f"• {feature['feature']}: Increased risk (contribution: {feature['contribution']:.3f})"
                )
            else:
                summary['key_factors'].append(
                    f"• {feature['feature']}: Decreased risk (contribution: {feature['contribution']:.3f})"
                )
        
        # Generate recommendations
        if prediction == 1:
            summary['recommendations'] = [
                "Consult with a cardiologist for further evaluation",
                "Consider lifestyle modifications (diet, exercise)",
                "Monitor blood pressure and cholesterol regularly",
                "Discuss medication options with healthcare provider"
            ]
        else:
            summary['recommendations'] = [
                "Maintain current healthy lifestyle",
                "Continue regular health check-ups",
                "Monitor modifiable risk factors",
                "Stay physically active and maintain healthy diet"
            ]
        
        return summary