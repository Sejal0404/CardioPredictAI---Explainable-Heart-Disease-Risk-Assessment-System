import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

class DataPreprocessor:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.column_mapping = {}
        
    def detect_and_clean_columns(self, df):
        """Detect column names and clean categorical data - SPECIFIC TO YOUR DATASET"""
        # Based on your column names: age,sex,chest_pain_type,resting_blood_pressure,cholestoral,fasting_blood_sugar,rest_ecg,Max_heart_rate,exercise_induced_angina,oldpeak,slope,vessels_colored_by_flourosopy,thalassemia,target
        
        # Map your actual column names to standard names
        detected_mapping = {
            'age': 'age',
            'sex': 'sex', 
            'chest_pain_type': 'chest_pain_type',
            'resting_blood_pressure': 'resting_blood_pressure',
            'cholesterol': 'cholestoral',  # Your dataset uses 'cholestoral'
            'fasting_blood_sugar': 'fasting_blood_sugar',
            'rest_ecg': 'rest_ecg',
            'max_heart_rate': 'Max_heart_rate',  # Your dataset uses 'Max_heart_rate'
            'exercise_induced_angina': 'exercise_induced_angina',
            'oldpeak': 'oldpeak',
            'slope': 'slope',
            'vessels_colored_by_flourosopy': 'vessels_colored_by_flourosopy',
            'thalassemia': 'thalassemia',
            'target': 'target'
        }
        
        # Rename columns to standard names
        reverse_mapping = {v: k for k, v in detected_mapping.items() if v in df.columns}
        df_clean = df.rename(columns=reverse_mapping)
        
        # Clean categorical data
        df_clean = self._clean_categorical_data(df_clean)
        
        return df_clean, detected_mapping
    
    def _clean_categorical_data(self, df):
        """Convert categorical columns to appropriate data types"""
        df_clean = df.copy()
        
        # Common categorical columns that might contain strings
        categorical_columns = [
            'sex', 'chest_pain_type', 'fasting_blood_sugar', 'rest_ecg',
            'exercise_induced_angina', 'slope', 'vessels_colored_by_flourosopy', 'thalassemia'
        ]
        
        for col in categorical_columns:
            if col in df_clean.columns:
                # Convert to string first to handle mixed types
                df_clean[col] = df_clean[col].astype(str)
                
                # Common categorical value mappings
                if col == 'sex':
                    df_clean[col] = df_clean[col].str.lower().replace({
                        'male': '1', 'm': '1', '1': '1',
                        'female': '0', 'f': '0', '0': '0'
                    })
                elif col == 'fasting_blood_sugar':
                    df_clean[col] = df_clean[col].str.lower().replace({
                        'true': '1', 't': '1', '1': '1', 'yes': '1', 'y': '1',
                        'false': '0', 'f': '0', '0': '0', 'no': '0', 'n': '0'
                    })
                elif col == 'exercise_induced_angina':
                    df_clean[col] = df_clean[col].str.lower().replace({
                        'yes': '1', 'y': '1', '1': '1', 'true': '1',
                        'no': '0', 'n': '0', '0': '0', 'false': '0'
                    })
                
                # Convert to numeric where possible
                try:
                    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
                    # Fill NaN values with mode
                    if df_clean[col].isna().any():
                        mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else 0
                        df_clean[col].fillna(mode_val, inplace=True)
                    df_clean[col] = df_clean[col].astype(int)
                except:
                    # If conversion fails, use label encoding later
                    pass
        
        return df_clean
    
    def preprocess_data(self, df, target_col='target', test_size=0.2):
        """Preprocess the heart disease dataset"""
        # Clean and detect columns
        data, self.column_mapping = self.detect_and_clean_columns(df)
        print("Detected column mapping:", self.column_mapping)
        
        # Handle missing values
        data = self._handle_missing_values(data)
        
        # Separate features and target
        if target_col not in data.columns:
            raise ValueError(f"Target column '{target_col}' not found. Available columns: {data.columns.tolist()}")
        
        X = data.drop(columns=[target_col])
        y = data[target_col]
        
        # Store feature names (using standard names)
        self.feature_names = [
            'age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 
            'cholesterol', 'fasting_blood_sugar', 'rest_ecg', 
            'max_heart_rate', 'exercise_induced_angina', 'oldpeak', 
            'slope', 'vessels_colored_by_flourosopy', 'thalassemia'
        ]
        
        # Make sure we have all expected columns, add missing ones with default values
        for feature in self.feature_names:
            if feature not in X.columns:
                print(f"Warning: Feature '{feature}' not found in dataset. Adding with default value 0.")
                X[feature] = 0
        
        # Reorder columns to match expected feature names
        X = X[self.feature_names]
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Preprocess features
        X_train_processed = self._preprocess_features(X_train, training=True)
        X_test_processed = self._preprocess_features(X_test, training=False)
        
        return X_train_processed, X_test_processed, y_train, y_test, self.feature_names
    
    def _handle_missing_values(self, data):
        """Handle missing values in the dataset"""
        if data.isnull().sum().sum() > 0:
            print("Handling missing values...")
            # For numerical columns, use median
            num_cols = data.select_dtypes(include=[np.number]).columns
            for col in num_cols:
                if data[col].isnull().sum() > 0:
                    data[col].fillna(data[col].median(), inplace=True)
            
            # For categorical columns, use mode
            cat_cols = data.select_dtypes(include=['object']).columns
            for col in cat_cols:
                if data[col].isnull().sum() > 0:
                    data[col].fillna(data[col].mode()[0], inplace=True)
        
        return data
    
    def _preprocess_features(self, X, training=True):
        """Preprocess features (scaling and encoding)"""
        X_processed = X.copy()
        
        # Identify numerical and categorical columns
        numerical_cols = ['age', 'resting_blood_pressure', 'cholesterol', 'max_heart_rate', 'oldpeak']
        categorical_cols = [col for col in X.columns if col not in numerical_cols]
        
        print(f"Numerical columns: {numerical_cols}")
        print(f"Categorical columns: {categorical_cols}")
        
        # Scale numerical features
        if len(numerical_cols) > 0:
            if training:
                X_processed[numerical_cols] = self.scaler.fit_transform(X_processed[numerical_cols])
            else:
                X_processed[numerical_cols] = self.scaler.transform(X_processed[numerical_cols])
        
        # Encode categorical features
        for col in categorical_cols:
            if col in X_processed.columns:
                if training:
                    self.label_encoders[col] = LabelEncoder()
                    X_processed[col] = self.label_encoders[col].fit_transform(X_processed[col].astype(str))
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories
                        try:
                            X_processed[col] = self.label_encoders[col].transform(X_processed[col].astype(str))
                        except ValueError:
                            # Map unseen values to most common class
                            unique_vals = X_processed[col].unique()
                            for val in unique_vals:
                                if val not in self.label_encoders[col].classes_:
                                    most_common = self.label_encoders[col].classes_[0]
                                    X_processed[col] = X_processed[col].replace(val, most_common)
                            X_processed[col] = self.label_encoders[col].transform(X_processed[col].astype(str))
        
        return X_processed
    
    def save_preprocessor(self, filepath):
        """Save the preprocessor objects"""
        preprocessor_dict = {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'column_mapping': self.column_mapping
        }
        joblib.dump(preprocessor_dict, filepath)
        print(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath):
        """Load the preprocessor objects"""
        preprocessor_dict = joblib.load(filepath)
        self.scaler = preprocessor_dict['scaler']
        self.label_encoders = preprocessor_dict['label_encoders']
        self.feature_names = preprocessor_dict['feature_names']
        self.column_mapping = preprocessor_dict.get('column_mapping', {})
        print(f"Preprocessor loaded from {filepath}")