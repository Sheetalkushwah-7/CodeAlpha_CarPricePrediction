import pandas as pd
import numpy as np

# 1. Load the CSV
df = pd.read_csv("car data.csv")
initial_shape = df.shape
print(f"Initial dataset shape: {initial_shape}")

# 2. Handle missing values
# Checking missing values
missing_sum = df.isnull().sum().sum()
print(f"Total missing values found: {missing_sum}")
# Although there are 0 missing values, we'll run a dropna just in case of any future changes.
df.dropna(inplace=True)

# 3. Remove duplicate rows
duplicate_count = df.duplicated().sum()
df.drop_duplicates(inplace=True)
print(f"Removed {duplicate_count} duplicate rows. New shape: {df.shape}")

# 4. Handle outliers in numeric columns
# We will use winsorization (capping outliers at the 1st and 99th percentiles) 
# for 'Driven_kms', 'Selling_Price', and 'Present_Price'.
# This retains all data points but prevents extreme values (like 500,000 km for a scooter 
# or the 92.6 Present_Price for Land Cruiser) from skewing the machine learning model.
numeric_cols = ['Driven_kms', 'Selling_Price', 'Present_Price']
print("\nCapping outliers at 1st and 99th percentiles:")
for col in numeric_cols:
    lower_limit = df[col].quantile(0.01)
    upper_limit = df[col].quantile(0.99)
    print(f"  {col}: Capping values below {lower_limit:.2f} and above {upper_limit:.2f}")
    df[col] = np.clip(df[col], lower_limit, upper_limit)

# 5. Encode categorical columns
# - 'Car_Name': has 98 categories. One-hot encoding would create 97 new columns, 
#   so we use label/integer encoding to keep the feature space small.
# - 'Fuel_Type', 'Selling_type', 'Transmission': low cardinality. One-hot encoding with drop_first=True
#   is used to prevent collinearity.

print("\nEncoding categorical columns...")
# Label Encode 'Car_Name'
df['Car_Name'] = df['Car_Name'].astype('category').cat.codes

# One-hot encode the other categorical columns
df = pd.get_dummies(df, columns=['Fuel_Type', 'Selling_type', 'Transmission'], drop_first=True, dtype=int)

# 6. Save cleaned data
cleaned_file_path = "cleaned_car_data.csv"
df.to_csv(cleaned_file_path, index=False)
print(f"\nCleaned dataset saved to {cleaned_file_path}")
print(f"Final shape of cleaned data: {df.shape}")
print("\nFirst 5 rows of cleaned data:")
print(df.head())
