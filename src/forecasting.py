import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# -----------------------------
# Create required folders
# -----------------------------
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("data/processed/final_features.csv", parse_dates=['date'])

print("✅ Data Loaded for Modeling")
print("Columns:", df.columns)

# -----------------------------
# Sort data by date
# -----------------------------
df = df.sort_values('date')

# -----------------------------
# Train-Test Split
# -----------------------------
split_date = df['date'].max() - pd.Timedelta(days=30)

train = df[df['date'] < split_date]
test = df[df['date'] >= split_date]

print("Train size:", train.shape)
print("Test size:", test.shape)

# -----------------------------
# Features and Target
# -----------------------------
features = [
    'onpromotion',
    'lag_1', 'lag_7', 'lag_14',
    'rolling_mean_7', 'rolling_mean_14',
    'rolling_std_7',
    'day', 'month', 'year', 'day_of_week'
]

target = 'sales'

# -----------------------------
# ⚡ FAST TRAINING (IMPORTANT FIX)
# -----------------------------
print("\n🚀 Training Model (Fast Mode)...")

# Take sample for faster training
train_sample = train.sample(n=200000, random_state=42)

X_train = train_sample[features]
y_train = train_sample[target]

X_test = test[features]
y_test = test[target]

# Smaller model (fast + efficient)
model = RandomForestRegressor(
    n_estimators=20,
    max_depth=8,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("✅ Model Training Completed")

# -----------------------------
# Predictions
# -----------------------------
print("\n🔮 Making Predictions...")

predictions = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
mae = mean_absolute_error(y_test, predictions)

print(f"📊 Mean Absolute Error (MAE): {mae:.2f}")

# -----------------------------
# Save Model
# -----------------------------
model_path = "models/forecast_model.pkl"
joblib.dump(model, model_path)

print(f"📁 Model saved at: {model_path}")

# -----------------------------
# Save Predictions
# -----------------------------
test = test.copy()
test['predicted_sales'] = predictions

output_path = "outputs/predictions.csv"
test.to_csv(output_path, index=False)

print(f"📁 Predictions saved at: {output_path}")

# -----------------------------
# Done
# -----------------------------
print("\n🎉 Forecasting Step Completed Successfully!")