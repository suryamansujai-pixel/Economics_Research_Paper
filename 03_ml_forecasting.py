import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
from pathlib import Path
import sys

# ==========================================
# 0. Bulletproof File Loading
# ==========================================
current_folder = Path(__file__).parent.absolute()
data_file = current_folder / 'Panel_Data_with_FI_Index.xlsx'

try:
    df = pd.read_excel(data_file)
except FileNotFoundError:
    print(f"ERROR: Cannot find {data_file.name}.")
    sys.exit()

# ==========================================
# 1. Global Visualization Settings
# ==========================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# ==========================================
# 2. Prepare Data for Machine Learning
# ==========================================
# Fill pre-launch digital volume with 0
df['Digital_Payment_Volume_millions'] = df['Digital_Payment_Volume_millions'].fillna(0)
df['Log_Digital_Volume'] = np.log(df['Digital_Payment_Volume_millions'] + 1)

# Features (Inputs) and Target (What we are predicting)
features = ['Log_Digital_Volume', 'Internet_Users_pct_Population', 
            'Bank_Branches_per_100k_Adults', 'ATMs_per_100k_Adults']
target = 'FI_Index_PCA'

# TIME-SERIES SPLIT (Crucial to avoid data leakage)
# Train on past data (2010-2019), Test on future data (2020-2023)
train_data = df[df['Year'] <= 2019]
test_data = df[df['Year'] >= 2020]

X_train, y_train = train_data[features], train_data[target]
X_test, y_test = test_data[features], test_data[target]

print(f"Training on {len(X_train)} past records, Testing on {len(X_test)} future records...\n")

# ==========================================
# 3. Train Models
# ==========================================
# 1. Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

# 2. XGBoost (The Industry Standard)
xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
xgb_model.fit(X_train, y_train)
xgb_preds = xgb_model.predict(X_test)

# Print Metrics
print("=== MODEL PERFORMANCE (TEST DATA: 2020-2023) ===")
print(f"Random Forest R-Squared: {r2_score(y_test, rf_preds):.3f}")
print(f"XGBoost R-Squared:       {r2_score(y_test, xgb_preds):.3f}")

# ==========================================
# 4. Visual Data Interpretation
# ==========================================
print("\nGenerating ML Visuals...")

# Plot A: Feature Importance (What drives the XGBoost Model?)
plt.figure(figsize=(8, 5))
importances = pd.Series(xgb_model.feature_importances_, index=features).sort_values(ascending=True)
# Clean up labels for presentation
clean_features = [f.replace('_', ' ').replace('pct', '%') for f in importances.index]

sns.barplot(x=importances.values, y=clean_features, palette='mako')
plt.title('XGBoost Feature Importance for Forecasting Financial Inclusion')
plt.xlabel('Relative Importance Score')
plt.savefig(current_folder / '06_XGBoost_Feature_Importance.png')
plt.close()

# Plot B: Actual vs Predicted (How good is the forecast?)
plt.figure(figsize=(8, 6))
plt.scatter(y_test, xgb_preds, alpha=0.7, color='#2980b9', edgecolor='k', s=60, label='XGBoost Predictions')
# Draw the perfect prediction diagonal line
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Forecast')

plt.title('Forecasting Accuracy: Actual vs. Predicted FI Index (2020-2023)')
plt.xlabel('Actual Financial Inclusion Index')
plt.ylabel('Predicted Financial Inclusion Index')
plt.legend()
plt.savefig(current_folder / '07_Forecast_Accuracy.png')
plt.close()

print("DONE! Check your folder for Plots 6 and 7.")