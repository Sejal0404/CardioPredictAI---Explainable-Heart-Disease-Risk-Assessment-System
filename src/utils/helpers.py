import numpy as np
import pandas as pd
import yaml
import joblib
from pathlib import Path
import json
import warnings

def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def save_model(model, filepath):
    """Save trained model to file"""
    joblib.dump(model, filepath)

def load_model(filepath):
    """Load trained model from file"""
    return joblib.load(filepath)

def ensure_directory(path):
    """Ensure directory exists, create if it doesn't"""
    Path(path).mkdir(parents=True, exist_ok=True)

def calculate_confidence_interval(data, confidence=0.95):
    """Calculate confidence interval for data"""
    if len(data) == 0:
        return 0, 0, 0
    
    mean = np.mean(data)
    std_err = np.std(data) / np.sqrt(len(data))
    margin = std_err * 1.96  # For 95% CI
    
    return mean, mean - margin, mean + margin

def format_percentage(value, decimals=1):
    """Format value as percentage"""
    return f"{value * 100:.{decimals}f}%"

def safe_divide(numerator, denominator, default=0.0):
    """Safely divide two numbers, return default if denominator is zero"""
    if denominator == 0:
        return default
    return numerator / denominator

def check_data_quality(df):
    """Perform basic data quality checks"""
    issues = []
    
    # Check for missing values
    missing_values = df.isnull().sum()
    if missing_values.sum() > 0:
        issues.append(f"Missing values found: {missing_values[missing_values > 0].to_dict()}")
    
    # Check for infinite values
    if np.any(np.isinf(df.select_dtypes(include=[np.number]))):
        issues.append("Infinite values found in numerical columns")
    
    # Check for constant columns
    constant_cols = df.columns[df.nunique() <= 1]
    if len(constant_cols) > 0:
        issues.append(f"Constant columns: {list(constant_cols)}")
    
    # Check for duplicate rows
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        issues.append(f"Duplicate rows found: {duplicates}")
    
    return issues

def create_summary_statistics(df):
    """Create comprehensive summary statistics"""
    summary = {}
    
    # Numerical columns
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        summary[col] = {
            'count': len(df[col]),
            'mean': df[col].mean(),
            'std': df[col].std(),
            'min': df[col].min(),
            '25%': df[col].quantile(0.25),
            '50%': df[col].quantile(0.50),
            '75%': df[col].quantile(0.75),
            'max': df[col].max(),
            'missing': df[col].isnull().sum()
        }
    
    # Categorical columns
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        summary[col] = {
            'count': len(df[col]),
            'unique': df[col].nunique(),
            'top': df[col].mode().iloc[0] if len(df[col].mode()) > 0 else None,
            'freq': df[col].value_counts().iloc[0] if len(df[col].value_counts()) > 0 else 0,
            'missing': df[col].isnull().sum()
        }
    
    return summary

def convert_to_serializable(obj):
    """Convert object to JSON serializable format"""
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict('records')
    elif isinstance(obj, pd.Series):
        return obj.to_dict()
    elif isinstance(obj, (pd.Timestamp, pd.DatetimeIndex)):
        return obj.isoformat()
    else:
        return str(obj)

def save_results(results, filepath):
    """Save results dictionary to JSON file"""
    # Convert to serializable format
    serializable_results = {}
    for key, value in results.items():
        serializable_results[key] = convert_to_serializable(value)
    
    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=2)

def load_results(filepath):
    """Load results from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)

class Logger:
    """Simple logging utility"""
    def __init__(self, verbose=True):
        self.verbose = verbose
    
    def log(self, message, level='INFO'):
        """Log message with timestamp"""
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {level}: {message}"
        
        if self.verbose:
            print(log_message)
        
        return log_message

def suppress_warnings():
    """Suppress common warnings"""
    warnings.filterwarnings('ignore', category=UserWarning)
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=DeprecationWarning)