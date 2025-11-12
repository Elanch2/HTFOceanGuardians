import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------------
# 1. Load CSV
# -------------------------------
df = pd.read_csv("Ocean_Health_Index_2018_global_scores.csv")

# -------------------------------
# 2. Drop non-numeric text columns
# -------------------------------
text_columns = ["rgn_typ", "rgn_nam", "rgn_key"]
df_numeric = df.drop(columns=text_columns, errors="ignore")

# Ensure all remaining columns are numeric
df_numeric = df_numeric.apply(pd.to_numeric, errors="coerce")

# -------------------------------
# 3. Summary and sanity check
# -------------------------------
print("Numeric column types:\n", df_numeric.dtypes)
print("\nSummary statistics:\n", df_numeric.describe())

# -------------------------------
# 4. Compute correlation matrix
# -------------------------------
corr = df_numeric.corr()

# -------------------------------
# 5. Find moderate/strong correlations
# -------------------------------
threshold = 0.3  # Adjust to 0.4 or 0.2 if you want fewer/more pairs
corr_pairs = (
    corr.abs()
    .unstack()
    .sort_values(ascending=False)
    .drop_duplicates()
)

filtered = corr_pairs[corr_pairs > threshold]
filtered_df = filtered.reset_index()
filtered_df.columns = ["Feature_1", "Feature_2", "Correlation"]

print("\nTop correlated feature pairs (>|{:.2f}|):".format(threshold))
print(filtered_df)

# -------------------------------
# 6. Visualize correlation heatmap
# -------------------------------
plt.figure(figsize=(16, 12))
sns.heatmap(
    corr,
    cmap="coolwarm",
    annot=True,
    fmt=".2f",
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    cbar_kws={"label": "Correlation Coefficient"},
)
plt.title("Correlation Between Numeric Features — Ocean Health Index 2018")
plt.tight_layout()
plt.show()
