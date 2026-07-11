import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# Load the cleaned dataset
df = pd.read_csv("cleaned_car_data.csv")

# Separate features and target
X = df.drop(columns=['Selling_Price'])
y = df['Selling_Price']

# Split into train and test sets (80/20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Helper function to evaluate models
def evaluate_model(model, X_train, X_test, y_train, y_test):
    # Predict
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate R2
    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)
    
    # Calculate RMSE
    rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    return r2_train, r2_test, rmse_train, rmse_test

# 1. Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_r2_train, lr_r2_test, lr_rmse_train, lr_rmse_test = evaluate_model(lr, X_train, X_test, y_train, y_test)

# 2. Random Forest Regressor
rf = RandomForestRegressor(random_state=42, n_estimators=100)
rf.fit(X_train, y_train)
rf_r2_train, rf_r2_test, rf_rmse_train, rf_rmse_test = evaluate_model(rf, X_train, X_test, y_train, y_test)

# Print Results
print("="*50)
print("Linear Regression Results:")
print(f"  Train R²: {lr_r2_train:.4f} | Test R²: {lr_r2_test:.4f}")
print(f"  Train RMSE: {lr_rmse_train:.4f} | Test RMSE: {lr_rmse_test:.4f}")
print("="*50)
print("Random Forest Regressor Results:")
print(f"  Train R²: {rf_r2_train:.4f} | Test R²: {rf_r2_test:.4f}")
print(f"  Train RMSE: {rf_rmse_train:.4f} | Test RMSE: {rf_rmse_test:.4f}")
print("="*50)

# Save the better performing model based on Test R²
if rf_r2_test > lr_r2_test:
    best_model = rf
    best_name = "Random Forest Regressor"
else:
    best_model = lr
    best_name = "Linear Regression"

joblib.dump(best_model, "car_price_model.pkl")
print(f"Saved the best model ({best_name}) as 'car_price_model.pkl'")
