import pandas as pd
import matplotlib.pyplot as plt
import os

# Create images folder
os.makedirs("images", exist_ok=True)

# -----------------------------
# Load predictions
# -----------------------------
df = pd.read_csv("outputs/predictions.csv", parse_dates=['date'])

print("✅ Data Loaded for Visualization")

# -----------------------------
# Sort by date
# -----------------------------
df = df.sort_values('date')

# -----------------------------
# Take smaller sample for plotting
# -----------------------------
df_sample = df.head(500)

# -----------------------------
# Plot Actual vs Predicted
# -----------------------------
plt.figure(figsize=(10,5))

plt.plot(df_sample['date'], df_sample['sales'], label='Actual Sales')
plt.plot(df_sample['date'], df_sample['predicted_sales'], label='Predicted Sales')

plt.title("Actual vs Predicted Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()

# Save image
plt.savefig("images/actual_vs_predicted.png")
plt.close()

print("📸 Saved: images/actual_vs_predicted.png")

# -----------------------------
# Plot Prediction Distribution
# -----------------------------
plt.figure()

df_sample['predicted_sales'].hist(bins=30)

plt.title("Predicted Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")

plt.savefig("images/prediction_distribution.png")
plt.close()

print("📸 Saved: images/prediction_distribution.png")

print("\n✅ Visualization Completed Successfully!")