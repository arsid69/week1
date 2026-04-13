# Customer Personality Analysis — Week 1 Data Analysis Project

---

## STEP 2 — Dataset Understanding

### Dataset Description

The **Customer Personality Analysis** dataset is a real-world marketing dataset that contains
detailed information about a company's customers, including their demographics, spending habits,
purchase channels, and responses to marketing campaigns.

- **Source**: Kaggle — Customer Personality Analysis
- **URL**: https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis
- **Rows**: ~2,240 customers (real-world data, compact but rich)
- **Columns**: 29 features covering demographics, product spending, and campaign responses

### Important Columns with Meanings

| Column | Meaning |
|---|---|
| `ID` | Unique customer identifier |
| `Year_Birth` | Customer's year of birth |
| `Education` | Education level (e.g., Graduation, PhD, Master) |
| `Marital_Status` | Marital status (Single, Married, Divorced, etc.) |
| `Income` | Annual household income (in local currency) |
| `Kidhome` | Number of children at home |
| `Teenhome` | Number of teenagers at home |
| `Dt_Customer` | Date the customer joined the company |
| `MntWines` | Amount spent on wine in last 2 years |
| `MntFruits` | Amount spent on fruits in last 2 years |
| `MntMeatProducts` | Amount spent on meat in last 2 years |
| `MntFishProducts` | Amount spent on fish in last 2 years |
| `MntSweetProducts` | Amount spent on sweets in last 2 years |
| `MntGoldProds` | Amount spent on gold products in last 2 years |
| `NumDealsPurchases` | Purchases made with a discount |
| `NumWebPurchases` | Purchases via website |
| `NumCatalogPurchases` | Purchases via catalogue |
| `NumStorePurchases` | Purchases in physical store |
| `NumWebVisitsMonth` | Website visits in the last month |
| `AcceptedCmp1–5` | Whether customer accepted campaigns 1 through 5 (1 = yes) |
| `Response` | Whether customer accepted the last campaign (target variable) |
| `Complain` | Whether customer complained in last 2 years |

### Problem Type

- **Type**: Customer Segmentation + Binary Classification
- This dataset is suitable for:
  - **EDA**: Understand customer demographics and spending behavior
  - **Segmentation**: Group customers using clustering (e.g., K-Means)
  - **Classification**: Predict who will respond to a marketing campaign

### Target Variable

- **`Response`** — Binary (0 or 1)
  - `1` = Customer accepted the last marketing campaign
  - `0` = Customer did not respond
- This makes it a **binary classification** problem

---

## STEP 6 — Mini Project Report

### Problem Statement

A retail company wants to understand its customers better so it can run smarter, more targeted
marketing campaigns. Instead of sending the same message to everyone, the marketing team wants to
know:

- **Who are their highest-value customers?**
- **What do different customer segments spend on?**
- **Which customers are most likely to accept a campaign offer?**

This project uses Python to clean, explore, and engineer features from the Customer Personality
Analysis dataset to answer these business questions.

---

### Data Cleaning Steps

1. **Loaded the dataset** using `pd.read_csv()` with tab separator (the file uses `\t` delimiter).

2. **Handled missing values**: The `Income` column had ~24 missing entries. These were filled with
   the **median income** to avoid distorting the distribution (median is more robust than mean
   when outliers may be present).

3. **Removed duplicates**: Checked and removed any duplicate rows to ensure each customer is
   counted only once.

4. **Fixed data types**:
   - `Dt_Customer` was converted from string to `datetime` for time-based analysis.
   - `Education` and `Marital_Status` were converted to `category` type for memory efficiency.

5. **Removed outliers using IQR method**:
   - Applied to `Income`, `Year_Birth`, `MntWines`, and `MntMeatProducts`.
   - The IQR method removes values below Q1 − 1.5×IQR and above Q3 + 1.5×IQR.
   - This prevents extreme values from skewing our analysis.

6. **Saved the cleaned dataset** as `cleaned_data.csv` for use in subsequent steps.

---

### Visualizations Explanation

#### Univariate Analysis (Histograms)
- **Income**: Right-skewed — most customers earn moderate income, with a long tail of high earners.
- **Year of Birth**: Bell-shaped — most customers were born between 1960–1980 (ages ~44–64).
- **Wine Spending**: Heavily right-skewed — most customers spend little, but some spend a lot.
- **Meat Spending**: Similar skew — a small group of high-spenders pulls the average up.
- **Web & Store Purchases**: Roughly normal, with most customers making 3–7 purchases per channel.

#### Bivariate Analysis (Scatter Plots)
- **Income vs Wine Spending**: Clear positive trend — higher-income customers spend significantly
  more on wine. This suggests income is a strong predictor of premium product spending.
- **Income vs Total Purchases**: Also positive — wealthier customers shop more across all channels.

#### Correlation Heatmap
- **Income** is strongly correlated with `MntWines`, `MntMeatProducts`, and `NumCatalogPurchases`.
- **Product categories** (wines, meat, gold) are positively correlated with each other — customers
  who spend on one premium category tend to spend on others too.
- **NumWebVisitsMonth** is negatively correlated with purchases — customers who visit the website
  a lot but don't buy may be price-sensitive window shoppers.

---

### 8–10 Key Insights from EDA

1. **High-income customers dominate spending.** Customers with incomes above the median account
   for a disproportionate share of wine and meat spending.

2. **Older customers (born before 1970) spend more.** Age correlates with income and spending,
   suggesting the core high-value segment is 45–65 years old.

3. **Wine is the top spending category.** On average, customers spend more on wine than on any
   other product category.

4. **Catalog purchases signal premium customers.** Catalog buyers also have higher incomes and
   higher total spending — a strong indicator of high-value customers.

5. **Families with kids spend less on premium products.** Customers with children or teens at home
   tend to spend less on wine and meat, possibly due to budget constraints.

6. **Most customers have not responded to any campaign.** The `Response` variable is imbalanced —
   very few customers accept campaign offers. This needs to be handled in any predictive model.

7. **Frequent website visitors are not necessarily buyers.** High `NumWebVisitsMonth` negatively
   correlates with purchases — these may be deal-seekers or undecided browsers.

8. **Discount purchases don't predict overall loyalty.** Customers who buy via deals
   (`NumDealsPurchases`) do not necessarily have higher total spending.

9. **Education level clusters spending behavior.** PhD and Master graduates tend to have higher
   incomes and spend more, especially on wine and premium goods.

10. **Single customers have higher per-person spending.** Without dependents, single customers
    allocate more disposable income to lifestyle products.

---

### Feature Engineering Summary

| New Feature | Derived From | Purpose |
|---|---|---|
| `Age` | `2024 - Year_Birth` | More interpretable than birth year |
| `Total_Spending` | Sum of all `Mnt*` columns | Captures overall customer value |
| `Family_Size` | `Kidhome + Teenhome` | Proxy for household budget constraints |
| `Customer_Tenure_Days` | `Dt_Customer` vs reference date | Loyalty / engagement proxy |

- **One-hot encoding** was applied to `Education` and `Marital_Status` to convert text categories
  into numerical columns that machine learning models can use.
- **Standard scaling** was applied to numerical columns so that features with large value ranges
  (like Income) don't dominate features with small ranges (like Family_Size).

---

### Business Recommendations

1. **Target high-income, older customers for premium campaigns.** They drive the majority of wine
   and meat spending. Personalized offers for these segments will yield higher ROI.

2. **Use catalog channel for upselling.** Catalog buyers are already high-value — this channel
   should feature premium and bundled products.

3. **Re-engage frequent website visitors.** Since they browse but don't buy, A/B test discount
   triggers or free-shipping thresholds to convert them.

4. **Design family-friendly offers separately.** Customers with kids have different budgets and
   needs — target them with value packs rather than premium categories.

5. **Fix campaign acceptance rate.** With very low campaign response rates, consider testing
   shorter, more personalized campaigns rather than broad blasts.

6. **Build a predictive model on `Response`.** The clean, engineered dataset is now ready for
   logistic regression or a decision tree to predict which customers will accept future campaigns.

---

## Project File Structure

```
week1_project/
│
├── marketing_campaign.csv        ← Raw dataset (download from Kaggle)
├── cleaned_data.csv              ← Output of Step 3
├── engineered_data.csv           ← Output of Step 5
│
├── step3_data_cleaning.py        ← Step 3 code
├── step4_eda.py                  ← Step 4 code
├── step5_feature_engineering.py  ← Step 5 code
│
├── univariate_analysis.png       ← Output chart
├── bivariate_analysis.png        ← Output chart
├── correlation_heatmap.png       ← Output chart
│
└── README.md                     ← This file
```

## How to Run

```bash
# 1. Install required libraries
pip install pandas numpy matplotlib seaborn scikit-learn

# 2. Download dataset from Kaggle and place marketing_campaign.csv in your folder

# 3. Run scripts in order
python step3_data_cleaning.py
python step4_eda.py
python step5_feature_engineering.py
```

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```
