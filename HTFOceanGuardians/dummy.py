# ============================================================
# Ocean Health Index — Interactive Variable Impact Forecast
# ============================================================

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ------------------------------
# 1. Load model and training info
# ------------------------------
model = joblib.load("ohi_model.joblib")
feature_columns = joblib.load("feature_columns.joblib")

print("==============================================")
print(" Ocean Health Index — Variable Change Forecast ")
print("==============================================")
print("Type the name of the variable you want to change (e.g., CW, AO, TR).")
print("Press ENTER to see available variable options.\n")

# ------------------------------
# 2. Define available baseline data (current conditions)
# ------------------------------
dummy_data = pd.DataFrame([{
    "AO": 70, "BD": 70, "CP": 70, "CS": 70, "CW": 70,
    "ECO": 70, "FIS": 70, "FP": 70, "HAB": 70, "ICO": 70,
    "LE": 70, "LIV": 70, "LSP": 70, "MAR": 70, "NP": 70,
    "SP": 70, "SPP": 70, "TR": 70,
    "trnd_sc": 1.2, "Shape__Area": 2.5e11,
    "Shape__Length": 6.0e6, "are_km2": 600000
}])

# Align features and fill any missing columns
for col in feature_columns:
    if col not in dummy_data.columns:
        dummy_data[col] = np.nan
dummy_data = dummy_data[feature_columns]
dummy_data = dummy_data.fillna(dummy_data.mean(numeric_only=True))

# ------------------------------
# 3. Prompt for user inputs
# ------------------------------
while True:
    variable = input("Enter variable to change (or press ENTER to list options): ").strip()
    if variable == "":
        print("\nAvailable variables:")
        print(", ".join(feature_columns))
        print()
        continue
    if variable not in feature_columns:
        print(f"⚠️ '{variable}' not found. Try again or press ENTER for options.")
    else:
        break

try:
    change_per_year = float(input("How much should it change per year? (e.g., 1.5 or -2): "))
except ValueError:
    change_per_year = 0.0
    print("Invalid input — using 0.0 as default change per year.")

try:
    years = int(input("How many years to forecast? (e.g., 10): "))
except ValueError:
    years = 10
    print("Invalid input — using 10 years as default.")

print("\nSimulating the effect of changing", variable,
      f"by {change_per_year:+.2f} points per year for {years} years...\n")

# ------------------------------
# 4. Generate the simulation
# ------------------------------
future_years = np.arange(0, years + 1)
start_value = dummy_data[variable].iloc[0]

# Calculate yearly new variable values
simulated_values = start_value + (future_years * change_per_year)
simulated_values = np.clip(simulated_values, 0, 100)

# Predict Ocean Health Index for each simulated value
predicted_indices = []
for val in simulated_values:
    modified = dummy_data.copy()
    modified[variable] = val
    predicted_indices.append(model.predict(modified)[0])

# ------------------------------
# 5. Plot the impact
# ------------------------------
fig, ax1 = plt.subplots(figsize=(8, 6))

# Variable trajectory on left axis
color_var = "tab:green"
ax1.set_xlabel("Years into the Future")
ax1.set_ylabel(f"{variable} Value", color=color_var)
ax1.plot(future_years, simulated_values, marker="o", color=color_var)
ax1.tick_params(axis="y", labelcolor=color_var)

# OHI on right axis
color_ohi = "tab:blue"
ax2 = ax1.twinx()
ax2.set_ylabel("Predicted OHI", color=color_ohi)
ax2.plot(future_years, predicted_indices, marker="s", linestyle="--", color=color_ohi)
ax2.tick_params(axis="y", labelcolor=color_ohi)

plt.title(f"Impact of Changing {variable} on Ocean Health Index")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# ------------------------------
# 6. Display summary in terminal
# ------------------------------
print("========================================")
print(f" Variable-Change Simulation for {variable} ")
print("========================================")
print(f"Starting {variable}: {start_value:.2f}")
print(f"Change per year:     {change_per_year:+.2f}")
print(f"Years simulated:     {years}")
print("----------------------------------------")
print(f"Final {variable}:    {simulated_values[-1]:.2f}")
print(f"Predicted OHI after {years} yrs: {predicted_indices[-1]:.2f}")
print("========================================")
# ------------------------------
# 7. Bar chart: Current vs Final Forecast Comparison
# ------------------------------
current_ohi = predicted_indices[0]
final_ohi = predicted_indices[-1]

plt.figure(figsize=(6, 5))
bars = plt.bar(["Current OHI", f"After {years} yrs"], [current_ohi, final_ohi], color=["#2ca02c", "#1f77b4"])
plt.title(f"Current vs Future Predicted OHI ({variable} changes {change_per_year:+.2f}/yr)")
plt.ylabel("Predicted Ocean Health Index")
plt.ylim(0, 105)

# Annotate bars with values
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.2f}", ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()
# =============================================================
# Actual vs Predicted Scatter Plot (Model Accuracy)
# =============================================================
import seaborn as sns

# Load the saved test split
X_test, y_test = joblib.load("test_split.joblib")

# Predict on the real test set
y_pred = model.predict(X_test)

# Create the scatter plot
plt.figure(figsize=(7, 6))
sns.scatterplot(x=y_test, y=y_pred, color="orange", s=60, edgecolor="k")
plt.xlabel("Actual Index_")
plt.ylabel("Predicted Index_")
plt.title("Model Predictions vs Actual Ocean Health Scores")

# Perfect‑prediction diagonal
lim_min = min(y_test.min(), y_pred.min())
lim_max = max(y_test.max(), y_pred.max())
plt.plot([lim_min, lim_max], [lim_min, lim_max], "--k", lw=1)
plt.tight_layout()
plt.show()


# =============================================================
# Forecast Chart – OHI Growth Over Time
# =============================================================
plt.figure(figsize=(8, 6))
plt.plot(future_years, predicted_indices, marker="s", linestyle="--", color="#1f77b4", label="Predicted OHI")
plt.fill_between(future_years,
                 np.array(predicted_indices) - 1.0,  # ±1 buffer to illustrate uncertainty
                 np.array(predicted_indices) + 1.0,
                 color="#1f77b4", alpha=0.15)

plt.title("Forecasted Ocean Health Index Growth Over Time")
plt.xlabel("Years into the Future")
plt.ylabel("Predicted Ocean Health Index")
plt.ylim(0, 105)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()