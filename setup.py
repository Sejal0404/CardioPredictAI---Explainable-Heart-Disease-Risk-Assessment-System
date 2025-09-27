from setuptools import setup, find_packages

setup(
    name="cardiopredictai",
    version="1.0.0",
    description="CardioPredictAI - Explainable Heart Disease Risk Assessment System",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "streamlit>=1.28.0",
        "pandas>=2.0.3",
        "numpy>=1.24.3",
        "scikit-learn>=1.3.0",
        "xgboost>=1.7.5",
        "shap>=0.42.1",
        "lime>=0.2.0.1",
        "matplotlib>=3.7.1",
        "seaborn>=0.12.2",
        "plotly>=5.14.1",
        "pyyaml>=6.0",
        "scipy>=1.10.1",
        "joblib>=1.2.0",
    ],
    python_requires=">=3.8",
)