import pandas as pd
import numpy as np
from pathlib import Path
import yaml
import os

class DataLoader:
    def __init__(self, data_path=None):
        # Try multiple possible paths
        possible_paths = [
            data_path,
            Path("R:/CardioPredictAI - Explainable Heart Disease Risk Assessment System/data/heart.csv"),
            Path("data/heart.csv"),
            Path("../data/heart.csv"),
            Path("./heart.csv")
        ]
        
        self.data_path = None
        for path in possible_paths:
            if path and Path(path).exists():
                self.data_path = Path(path)
                break
        
        if self.data_path is None:
            # If no path exists, use the project relative path
            self.data_path = Path("data/heart.csv")
        
        # Standard feature names we'll use internally
        self.standard_feature_names = [
            'age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 
            'cholesterol', 'fasting_blood_sugar', 'rest_ecg', 
            'max_heart_rate', 'exercise_induced_angina', 'oldpeak', 
            'slope', 'vessels_colored_by_flourosopy', 'thalassemia'
        ]
        self.target_name = 'target'
        
    def load_data(self):
        """Load the heart disease dataset"""
        try:
            if self.data_path.exists():
                df = pd.read_csv(self.data_path)
                print(f"Dataset loaded successfully from {self.data_path}. Shape: {df.shape}")
                print("Columns in dataset:", df.columns.tolist())
                return df
            else:
                # Try to find the file in parent directories
                current_dir = Path.cwd()
                for parent in [current_dir] + list(current_dir.parents):
                    potential_path = parent / "data" / "heart.csv"
                    if potential_path.exists():
                        df = pd.read_csv(potential_path)
                        print(f"Dataset loaded from {potential_path}. Shape: {df.shape}")
                        print("Columns in dataset:", df.columns.tolist())
                        return df
                
                # If file not found, create a demo dataset
                return self._create_sample_data()
                
        except Exception as e:
            print(f"Error loading dataset: {e}")
            # Create a sample dataset for demonstration
            return self._create_sample_data()
    
    def _create_sample_data(self):
        """Create sample data if real dataset is not available"""
        print("Creating sample dataset for demonstration...")
        np.random.seed(42)
        n_samples = 200
        
        # Use YOUR specific column names
        data = {
            'age': np.random.randint(20, 80, n_samples),
            'sex': np.random.randint(0, 2, n_samples),
            'chest_pain_type': np.random.randint(0, 4, n_samples),
            'resting_blood_pressure': np.random.randint(90, 200, n_samples),
            'cholestoral': np.random.randint(100, 400, n_samples),  # Your column name
            'fasting_blood_sugar': np.random.randint(0, 2, n_samples),
            'rest_ecg': np.random.randint(0, 3, n_samples),
            'Max_heart_rate': np.random.randint(60, 220, n_samples),  # Your column name
            'exercise_induced_angina': np.random.randint(0, 2, n_samples),
            'oldpeak': np.round(np.random.uniform(0, 6, n_samples), 1),
            'slope': np.random.randint(0, 3, n_samples),
            'vessels_colored_by_flourosopy': np.random.randint(0, 4, n_samples),
            'thalassemia': np.random.randint(1, 4, n_samples),
            'target': np.random.randint(0, 2, n_samples)
        }
        
        df = pd.DataFrame(data)
        print(f"Sample dataset created with shape: {df.shape}")
        print("Columns in sample dataset:", df.columns.tolist())
        return df
    
    def get_feature_descriptions(self):
        """Return descriptions for each feature"""
        descriptions = {
            'age': 'Age in years',
            'sex': 'Sex (1 = male; 0 = female)',
            'chest_pain_type': 'Chest pain type (0-3)',
            'resting_blood_pressure': 'Resting blood pressure (mm Hg)',
            'cholesterol': 'Serum cholesterol (mg/dl)',
            'fasting_blood_sugar': 'Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)',
            'rest_ecg': 'Resting electrocardiographic results (0-2)',
            'max_heart_rate': 'Maximum heart rate achieved',
            'exercise_induced_angina': 'Exercise induced angina (1 = yes; 0 = no)',
            'oldpeak': 'ST depression induced by exercise relative to rest',
            'slope': 'Slope of the peak exercise ST segment (0-2)',
            'vessels_colored_by_flourosopy': 'Number of major vessels colored by fluoroscopy (0-3)',
            'thalassemia': 'Thalassemia type (1-3)',
            'target': 'Heart disease diagnosis (1 = disease; 0 = no disease)'
        }
        return descriptions
    
    def get_clinical_ranges(self):
        """Return normal clinical ranges for numerical features"""
        ranges = {
            'age': {'normal': (18, 65), 'high_risk': (65, 100)},
            'resting_blood_pressure': {'normal': (90, 120), 'elevated': (120, 130), 'high': (130, 180)},
            'cholesterol': {'optimal': (0, 200), 'borderline': (200, 240), 'high': (240, 300)},
            'max_heart_rate': {'normal_resting': (60, 100), 'target_exercise': (120, 170)},
            'oldpeak': {'normal': (0, 1), 'mild': (1, 2), 'significant': (2, 4)}
        }
        return ranges
