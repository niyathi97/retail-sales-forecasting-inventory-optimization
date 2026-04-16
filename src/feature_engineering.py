import pandas as pd
import os

# Create processed folder if not exists
os.makedirs("data/processed", exist_ok=True)

# Load cleaned data
df = pd.read_csv("data/processed/cleaned_data.csv", parse_dates=['date'])

print("✅ Data Loaded for Feature Engineering")

# Sort data
df = df.sort_values(['store_nbr', 'family', 'date'])

# -----------------------------
# Feature Engineering Function
# -----------------------------
def create_features(group):
    group = group.sort_values('date')

    # Lag features
    group['lag_1'] = group['sales'].shift(1)
    group['lag_7'] = group['sales'].shift(7)
    group['lag_14'] = group['sales'].shift(14)

    # Rolling mean
    group['rolling_mean_7'] = group['sales'].shift(1).rolling(7).mean()
    group['rolling_mean_14'] = group['sales'].shift(1).rolling(14).mean()

    # Rolling std
    group['rolling_std_7'] = group['sales'].shift(1).rolling(7).std()

    return group


# Apply per store + product
df = df.groupby(['store_nbr', 'family'], group_keys=False).apply(create_features)

# -----------------------------
# Date Features
# -----------------------------
df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year
df['day_of_week'] = df['date'].dt.dayofweek

# Drop NA values created due to lagging
df = df.dropna()

# Save final dataset
df.to_csv("data/processed/final_features.csv", index=False)

print("✅ Feature Engineering Completed!")
print("📁 Saved: data/processed/final_features.csv")