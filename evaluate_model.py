import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split

# Load data and replicate the split
df = pd.read_csv("cleaned_car_data.csv")
X = df.drop(columns=['Selling_Price'])
y = df['Selling_Price']
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Load the saved model
model = joblib.load("car_price_model.pkl")

# Predict on test data
y_pred = model.predict(X_test)
residuals = y_test - y_pred

# 1. Plot Actual vs Predicted Prices
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.7, color='blue', edgecolors='k')
# Plot a 45-degree reference line
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
plt.title("Actual vs Predicted Car Prices")
plt.xlabel("Actual Selling Price (Lakhs)")
plt.ylabel("Predicted Selling Price (Lakhs)")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("plots/actual_vs_predicted.png")
plt.close()

# 2. Residuals Plot
plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals, alpha=0.7, color='purple', edgecolors='k')
plt.axhline(y=0, color='r', linestyle='--', lw=2)
plt.title("Residual Plot (Errors vs Predictions)")
plt.xlabel("Predicted Selling Price (Lakhs)")
plt.ylabel("Residuals / Error (Lakhs)")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("plots/residual_plot.png")
plt.close()

# 3. Print Coefficients
if hasattr(model, 'coef_'):
    print("="*50)
    print("Linear Regression Coefficients:")
    coef_df = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    }).sort_values(by='Coefficient', ascending=False)
    print(coef_df.to_string(index=False))
    print(f"Intercept: {model.intercept_:.4f}")
    print("="*50)
elif hasattr(model, 'feature_importances_'):
    print("="*50)
    print("Random Forest Feature Importances:")
    importances = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    print(importances.to_string(index=False))
    print("="*50)

print("\nEvaluation Completed. Plots saved in '/plots' directory.")
