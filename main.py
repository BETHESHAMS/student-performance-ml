import os

# Install deps if needed
os.system("pip install flask pandas numpy scikit-learn plotly joblib -q")

os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

if not os.path.exists('models/scaler.pkl'):
    print("Training ML models for first time...")
    from generate_data import generate_sample_data
    from train_models import train_all_models
    df = generate_sample_data(300)
    df.to_csv('data/students.csv', index=False)
    train_all_models(df)
    print("Models ready!")

from app import app
app.run(host='0.0.0.0', port=8080, debug=False)
