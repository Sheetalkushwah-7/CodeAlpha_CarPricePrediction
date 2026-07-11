import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create plots directory
os.makedirs("plots", exist_ok=True)

# Load cleaned data
df = pd.read_csv("cleaned_car_data.csv")

# Create 'Age' feature
df['Age'] = 2026 - df['Year']

# 1. Correlation with Selling_Price
correlation_matrix = df.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png")
plt.close()

# 2. Price Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['Selling_Price'], kde=True, color="skyblue")
plt.title("Distribution of Selling Price")
plt.xlabel("Selling Price (in Lakhs)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("plots/selling_price_distribution.png")
plt.close()

# 3. How price varies with key features
# Plot Present_Price vs Selling_Price
plt.figure(figsize=(8, 5))
sns.scatterplot(x=df['Present_Price'], y=df['Selling_Price'], color="darkblue", alpha=0.7)
plt.title("Selling Price vs Present Price")
plt.xlabel("Present Price (in Lakhs)")
plt.ylabel("Selling Price (in Lakhs)")
plt.tight_layout()
plt.savefig("plots/price_vs_present_price.png")
plt.close()

# Plot Age vs Selling_Price
plt.figure(figsize=(8, 5))
sns.lineplot(x=df['Age'], y=df['Selling_Price'], marker="o", color="red")
plt.title("Average Selling Price vs Car Age")
plt.xlabel("Age (Years)")
plt.ylabel("Selling Price (in Lakhs)")
plt.tight_layout()
plt.savefig("plots/price_vs_age.png")
plt.close()

# Plot Driven_kms vs Selling_Price
plt.figure(figsize=(8, 5))
sns.scatterplot(x=df['Driven_kms'], y=df['Selling_Price'], color="green", alpha=0.7)
plt.title("Selling Price vs Driven Kilometers")
plt.xlabel("Driven Kilometers")
plt.ylabel("Selling Price (in Lakhs)")
plt.tight_layout()
plt.savefig("plots/price_vs_driven_kms.png")
plt.close()

# 4. Identify most strongly correlated features
corr_with_price = correlation_matrix['Selling_Price'].drop('Selling_Price').sort_values(ascending=False)
print("Correlation of features with Selling Price:")
print(corr_with_price)

print("\nEDA Completed. All plots saved in '/plots' directory.")
