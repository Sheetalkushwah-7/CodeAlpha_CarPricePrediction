import pandas as pd

# 1. Load the CSV
df = pd.read_csv("car data.csv")

# 2. Print shape, column names, data types, missing values per column
print("--- Shape ---")
print(df.shape)
print("\n--- Column Names ---")
print(df.columns.tolist())
print("\n--- Data Types ---")
print(df.dtypes)
print("\n--- Missing Values Per Column ---")
print(df.isnull().sum())

# 3. Show first 5 rows
print("\n--- First 5 Rows ---")
print(df.head())

# 4. Print summary statistics
print("\n--- Summary Statistics (Numeric) ---")
print(df.describe())

# 5. Print unique values for categorical columns
print("\n--- Unique Values (Categorical) ---")
for col in df.select_dtypes(include=['object', 'category']).columns:
    print(f"\nUnique values in '{col}':")
    print(df[col].unique())
