# ============================================================
# STEP 3 — DATA CLEANING
# Customer Personality Analysis
# ============================================================

import pandas as pd
import numpy as np

# ----------------------------------------------------------
# 1. Load Dataset
# ----------------------------------------------------------
# Download from: https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis
# Save as 'marketing_campaign.csv' in your working folder

df = pd.read_csv("marketing_campaign.csv", sep="\t")  # Note: file uses tab separator

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

# ----------------------------------------------------------
# 2. Handle Missing Values
# ----------------------------------------------------------
# 'Income' has ~24 missing values — fill with median
df["Income"].fillna(df["Income"].median(), inplace=True)

print("\nMissing values after fix:")
print(df.isnull().sum().sum(), "remaining")

# ----------------------------------------------------------
# 3. Remove Duplicates
# ----------------------------------------------------------
before = len(df)
df.drop_duplicates(inplace=True)
after = len(df)
print(f"\nDuplicates removed: {before - after}")

# ----------------------------------------------------------
# 4. Fix Data Types
# ----------------------------------------------------------
# Convert Dt_Customer to datetime
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)

# Convert Education and Marital_Status to category type
df["Education"] = df["Education"].astype("category")
df["Marital_Status"] = df["Marital_Status"].astype("category")

print("\nFixed Data Types:")
print(df[["Dt_Customer", "Education", "Marital_Status"]].dtypes)

# ----------------------------------------------------------
# 5. Remove Outliers Using IQR Method
# ----------------------------------------------------------
def remove_outliers_iqr(dataframe, column):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return dataframe[(dataframe[column] >= lower) & (dataframe[column] <= upper)]

outlier_columns = ["Income", "Year_Birth", "MntWines", "MntMeatProducts"]

for col in outlier_columns:
    before = len(df)
    df = remove_outliers_iqr(df, col)
    print(f"Outliers removed in '{col}': {before - len(df)} rows")

print(f"\nFinal dataset shape after cleaning: {df.shape}")

# ----------------------------------------------------------
# 6. Save Cleaned Data
# ----------------------------------------------------------
df.to_csv("cleaned_data.csv", index=False)
print("\n✅ cleaned_data.csv saved successfully!")
