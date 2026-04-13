# ============================================================
# STEP 5 — FEATURE ENGINEERING
# Customer Personality Analysis
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load cleaned data
df = pd.read_csv("cleaned_data.csv")

print("Original shape:", df.shape)

# ============================================================
# NEW FEATURE 1: Age
# ============================================================
CURRENT_YEAR = 2024
df["Age"] = CURRENT_YEAR - df["Year_Birth"]

print("\nAge — sample values:")
print(df["Age"].describe())

# ============================================================
# NEW FEATURE 2: Total_Spending
# All money spent across product categories
# ============================================================
spending_cols = [
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds"
]
df["Total_Spending"] = df[spending_cols].sum(axis=1)

print("\nTotal_Spending — sample values:")
print(df["Total_Spending"].describe())

# ============================================================
# NEW FEATURE 3: Family_Size
# ============================================================
df["Family_Size"] = df["Kidhome"] + df["Teenhome"]

print("\nFamily_Size — value counts:")
print(df["Family_Size"].value_counts())

# ============================================================
# NEW FEATURE 4 (Bonus): Customer_Tenure (days as customer)
# ============================================================
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"])
reference_date = pd.Timestamp("2024-01-01")
df["Customer_Tenure_Days"] = (reference_date - df["Dt_Customer"]).dt.days

print("\nCustomer_Tenure_Days — sample values:")
print(df["Customer_Tenure_Days"].describe())

# ============================================================
# ONE-HOT ENCODING for Categorical Columns
# ============================================================
cat_cols = ["Education", "Marital_Status"]

df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False)

print(f"\nShape after one-hot encoding: {df_encoded.shape}")
new_cols = [c for c in df_encoded.columns if any(cat in c for cat in cat_cols)]
print("New encoded columns:", new_cols)

# ============================================================
# STANDARD SCALING for Numerical Columns
# ============================================================
scale_cols = [
    "Income", "Age", "Total_Spending", "Family_Size",
    "Customer_Tenure_Days", "NumWebPurchases",
    "NumStorePurchases", "NumCatalogPurchases"
]

scaler = StandardScaler()
df_encoded[scale_cols] = scaler.fit_transform(df_encoded[scale_cols])

print("\nScaled columns (first 3 rows):")
print(df_encoded[scale_cols].head(3).round(3))

# ============================================================
# Save Final Engineered Dataset
# ============================================================
df_encoded.to_csv("engineered_data.csv", index=False)
print("\n✅ engineered_data.csv saved successfully!")
print("Final shape:", df_encoded.shape)
