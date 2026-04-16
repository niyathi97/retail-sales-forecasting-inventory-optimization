import pandas as pd
import numpy as np
import os
from scipy.stats import norm

# Create output folder
os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Load predictions
# -----------------------------
df = pd.read_csv("outputs/predictions.csv")

print("✅ Predictions Loaded")

# -----------------------------
# Assumptions (can change later)
# -----------------------------
lead_time = 7              # days
service_level = 0.95       # 95% service level
ordering_cost = 500        # fixed cost per order
holding_cost_rate = 0.2    # 20% yearly holding cost
unit_cost = 100            # cost per unit

# -----------------------------
# Calculate Z-score
# -----------------------------
z = norm.ppf(service_level)

# -----------------------------
# Calculate Demand Statistics
# -----------------------------
mean_demand = df['predicted_sales'].mean()
std_demand = df['predicted_sales'].std()

# -----------------------------
# Safety Stock
# -----------------------------
safety_stock = z * std_demand * np.sqrt(lead_time)

# -----------------------------
# Reorder Point
# -----------------------------
reorder_point = (mean_demand * lead_time) + safety_stock

# -----------------------------
# EOQ Calculation
# -----------------------------
annual_demand = mean_demand * 365
holding_cost = unit_cost * holding_cost_rate

EOQ = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost)

# -----------------------------
# Current Stock Simulation
# -----------------------------
current_stock = 500  # assume current stock

# -----------------------------
# Order Quantity Decision
# -----------------------------
if current_stock < reorder_point:
    order_quantity = EOQ
else:
    order_quantity = 0

# -----------------------------
# Save Results
# -----------------------------
result = pd.DataFrame({
    "Mean_Demand": [mean_demand],
    "Std_Demand": [std_demand],
    "Safety_Stock": [safety_stock],
    "Reorder_Point": [reorder_point],
    "EOQ": [EOQ],
    "Current_Stock": [current_stock],
    "Order_Quantity": [order_quantity]
})

result.to_csv("outputs/inventory_results.csv", index=False)

# -----------------------------
# Print Results
# -----------------------------
print("\n📦 INVENTORY OPTIMIZATION RESULTS")
print(result)

print("\n📁 Saved: outputs/inventory_results.csv")