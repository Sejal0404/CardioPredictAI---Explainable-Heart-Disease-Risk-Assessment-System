import sys
import os
import shutil
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def main():
    print("=== CardioPredictAI Cleanup and Retrain ===")
    
    # Remove old models and preprocessor
    models_dir = 'models'
    if os.path.exists(models_dir):
        shutil.rmtree(models_dir)
        print("Removed old models directory")
    
    # Create fresh directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    os.makedirs('explanations', exist_ok=True)
    
    print("Created fresh directories")
    
    # Now train the models
    print("\n=== Training New Models ===")
    try:
        from train_models import main as train_main
        train_main()
        print("✅ Models trained successfully!")
    except ImportError:
        # Fallback: run the script directly
        import subprocess
        result = subprocess.run([sys.executable, 'scripts/train_models.py'], 
                              cwd=os.path.dirname(os.path.dirname(__file__)))
        if result.returncode == 0:
            print("✅ Models trained successfully!")
        else:
            print("❌ Model training failed")

if __name__ == "__main__":
    main()