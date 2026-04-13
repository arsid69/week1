# ============================================================
# STEP 4 — EXPLORATORY DATA ANALYSIS (EDA)
# Customer Personality Analysis
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set plot style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (10, 6)

# Load cleaned data
df = pd.read_csv("cleaned_data.csv")

# Quick check
print("Shape:", df.shape)
print(df.head(3))

# ============================================================
# UNIVARIATE ANALYSIS — Histograms
# ============================================================

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Univariate Analysis — Distribution of Key Variables", fontsize=16, fontweight="bold")

cols = ["Income", "Year_Birth", "MntWines", "MntMeatProducts", "NumWebPurchases", "NumStorePurchases"]
titles = ["Income", "Year of Birth", "Wine Spending", "Meat Spending", "Web Purchases", "Store Purchases"]

for ax, col, title in zip(axes.flatten(), cols, titles):
    ax.hist(df[col].dropna(), bins=30, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("univariate_analysis.png", dpi=150)
plt.show()
print("✅ univariate_analysis.png saved")

# ============================================================
# BIVARIATE ANALYSIS — Scatter Plots
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Bivariate Analysis", fontsize=15, fontweight="bold")

# Income vs Wine Spending
axes[0].scatter(df["Income"], df["MntWines"], alpha=0.4, color="#DD8452", s=15)
axes[0].set_xlabel("Income")
axes[0].set_ylabel("Wine Spending")
axes[0].set_title("Income vs Wine Spending")

# Income vs Total Purchases
df["TotalPurchases"] = (
    df["NumWebPurchases"] + df["NumStorePurchases"] +
    df["NumCatalogPurchases"] + df["NumDealsPurchases"]
)
axes[1].scatter(df["Income"], df["TotalPurchases"], alpha=0.4, color="#55A868", s=15)
axes[1].set_xlabel("Income")
axes[1].set_ylabel("Total Purchases")
axes[1].set_title("Income vs Total Purchases")

plt.tight_layout()
plt.savefig("bivariate_analysis.png", dpi=150)
plt.show()
print("✅ bivariate_analysis.png saved")

# ============================================================
# CORRELATION HEATMAP
# ============================================================

numeric_cols = [
    "Income", "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
    "NumWebPurchases", "NumStorePurchases", "NumCatalogPurchases",
    "NumDealsPurchases", "NumWebVisitsMonth"
]

corr = df[numeric_cols].corr()

plt.figure(figsize=(13, 9))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="coolwarm",
    linewidths=0.5, square=True, annot_kws={"size": 8}
)
plt.title("Correlation Heatmap", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()
print("✅ correlation_heatmap.png saved")

# ============================================================
# PRINT KEY STATISTICS
# ============================================================
print("\n--- Summary Statistics ---")
print(df[numeric_cols].describe().round(2))
