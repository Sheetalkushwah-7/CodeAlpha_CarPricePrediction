# Car Price Prediction Model

This repository contains a complete end-to-end Machine Learning pipeline to analyze, clean, and predict the resale prices of used cars based on historical data.

## 1. Project Overview
The goal of this project is to build a regression model that accurately estimates the selling price of used cars using characteristics like the vehicle's age, mileage, transmission type, fuel type, dealer/individual sale status, and original showroom price.

---

## 2. Dataset Description
The model uses the dataset `car data.csv`, which consists of 301 records and 9 features:
* **Car_Name**: Brand/model name of the car.
* **Year**: The manufacturing year of the car.
* **Selling_Price**: The resale price (target variable in Lakhs).
* **Present_Price**: The original showroom price of the car (in Lakhs).
* **Driven_kms**: Total kilometers driven by the car.
* **Fuel_Type**: Fuel type of the car (Petrol, Diesel, or CNG).
* **Selling_type**: Sales channel (Dealer or Individual).
* **Transmission**: Transmission mode (Manual or Automatic).
* **Owner**: Number of previous owners.

---

## 3. Data Preprocessing
The raw data was preprocessed and saved as `cleaned_car_data.csv` using [clean_data.py](clean_data.py):
* **Missing Values**: Programmatically verified that no missing values were present in the dataset.
* **Duplicates**: Identified and removed **2 duplicate rows** to prevent overfitting.
* **Outliers**: Applied **Winsorization** (capping numerical values at the 1st and 99th percentiles) on `Driven_kms`, `Selling_Price`, and `Present_Price`. This protects the model from extreme values (like a scooter with 500,000 km or a luxury car with a present price of 92.6 Lakhs) without losing rows.
* **Categorical Encoding**:
  * **Label Encoding**: Used on `Car_Name` (98 unique classes) to keep feature space small.
  * **One-Hot Encoding**: Used on `Fuel_Type`, `Selling_type`, and `Transmission` (with `drop_first=True`) to avoid multicollinearity.

---

## 4. Model Training & Comparison
Two regression algorithms were evaluated using an 80/20 train/test split:
1. **Linear Regression**
2. **Random Forest Regressor** (100 estimators)

### Evaluation Metrics
| Model | Train $R^2$ | Test $R^2$ | Train RMSE | Test RMSE |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Regression** | **0.9135** | **0.7292** | **1.3789** | **2.2049** |
| Random Forest Regressor | 0.9915 | 0.6436 | 0.4309 | 2.5292 |

### Model Selection
**Linear Regression** was chosen as the final model and saved as `car_price_model.pkl`. 
* *Why?* The Random Forest Regressor exhibited severe overfitting (nearly perfect training score but poor test metrics). Linear Regression generalized significantly better to unseen test data, indicating that the core underlying relationships in this dataset are highly linear.

---

## 5. Key Insights
According to our Exploratory Data Analysis (EDA) and Model Coefficients, the most influential factors driving car resale prices are:
1. **Present Price (+0.57)**: A car's original showroom price has the strongest positive correlation ($r = 0.89$) with its resale price.
2. **Fuel Type (Diesel) (+1.85)**: Diesel cars command much higher resale values than Petrol or CNG counterparts.
3. **Transmission Mode (Manual) (-0.55)**: Manual cars depreciate faster and sell for less than automatic vehicles.
4. **Selling Type (Individual) (-0.36)**: Selling directly as an individual yields lower prices on average than selling through a dealer.
5. **Age (-0.27 per year)**: Cars depreciate at a rate of roughly 0.27 Lakhs per year.

All visual insights (including the correlation heatmap and residual analysis plots) are saved in the [/plots](/plots) directory.

---

## 6. How to Run the Code

### Prerequisites
Make sure you have Python installed, along with the required libraries:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### Execution Steps
Run the pipeline scripts in order:

1. **Explore the raw dataset**:
   ```bash
   python explore.py
   ```
2. **Clean & preprocess the data**:
   ```bash
   python clean_data.py
   ```
3. **Run Exploratory Data Analysis**:
   ```bash
   python eda.py
   ```
4. **Train & evaluate the models**:
   ```bash
   python train_model.py
   ```
5. **Inspect predictions & residual performance**:
   ```bash
   python evaluate_model.py
   ```
