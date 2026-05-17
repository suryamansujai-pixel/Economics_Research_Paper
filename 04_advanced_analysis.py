import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import shap
from sklearn.inspection import PartialDependenceDisplay
from pathlib import Path
import sys

# ==========================================
# 0. Setup and Data Loading
# ==========================================
current_folder = Path(__file__).parent.absolute()
data_file = current_folder / 'Panel_Data_with_FI_Index.xlsx'

try:
    df = pd.read_excel(data_file)
except FileNotFoundError:
    print(f"ERROR: Could not find your data. Run Script 01 first!")
    sys.exit()

# Visualization Settings
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'figure.dpi': 300})

# Prep Data
df['Digital_Payment_Volume_millions'] = df['Digital_Payment_Volume_millions'].fillna(0)
df['Log_Digital_Volume'] = np.log(df['Digital_Payment_Volume_millions'] + 1)

features = ['Log_Digital_Volume', 'Internet_Users_pct_Population', 
            'Bank_Branches_per_100k_Adults', 'ATMs_per_100k_Adults']
target = 'FI_Index_PCA'

# Split: Train (Pre-2020), Test (2020-2023)
train = df[df['Year'] <= 2019]
test = df[df['Year'] >= 2020]
X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]

# ==========================================
# 1. Baseline Comparison (ML vs. OLS)
# ==========================================
print("Module 1: Running Baseline Comparison...")
# Train Linear Model
lr = LinearRegression().fit(X_train, y_train)
lr_r2 = r2_score(y_test, lr.predict(X_test))

# Re-train RF for SHAP/PDP
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
rf_r2 = r2_score(y_test, rf.predict(X_test))

print(f"--- RESULTS ---")
print(f"Traditional Linear OLS R2: {lr_r2:.3f}")
print(f"Advanced Random Forest R2: {rf_r2:.3f}")
print("---------------")

# ==========================================
# 2. Event Study (Causal Evidence)
# ==========================================
print("Module 2: Generating Event Study...")
# Mapping launch years from your dataset 
launches = {
    'India': 2016, 'Brazil': 2020, 'Mexico': 2019, 
    'Thailand': 2017, 'Philippines': 2018
}

df_ev = df[df['Country'].isin(launches.keys())].copy()
df_ev['Relative_Year'] = df_ev.apply(lambda x: x['Year'] - launches[x['Country']], axis=1)

# Filter for a tight 4-year window around launch
df_plot = df_ev[(df_ev['Relative_Year'] >= -4) & (df_ev['Relative_Year'] <= 4)]

plt.figure(figsize=(10, 5))
sns.lineplot(data=df_plot, x='Relative_Year', y='FI_Index_PCA', marker='o', color='#2c3e50', errorbar='sd')
plt.axvline(x=0, color='#e74c3c', linestyle='--', label='System Launch')
plt.title('Event Study: FI Index Growth Around Digital Payment Launch')
plt.xlabel('Years Since Launch (0 = Launch Year)')
plt.ylabel('Financial Inclusion Index')
plt.savefig(current_folder / '08_Event_Study_Causality.png')
plt.close()

# ==========================================
# 3. SHAP Analysis (Explainable AI)
# ==========================================
print("Module 3: Calculating SHAP values for policy insight...")
explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test)

plt.figure(figsize=(10, 6))
# We clean the labels for the plot
clean_feats = [f.replace('_', '  ').replace('pct', '%') for f in features]
shap.summary_plot(shap_values, X_test, feature_names=clean_feats, plot_type="bar", show=False)
plt.title("Policy Drivers: SHAP Attribution of Financial Inclusion")
plt.savefig(current_folder / '09_SHAP_Policy_Analysis.png')
plt.close()

# ==========================================
# 4. Tipping Point (Partial Dependence)
# ==========================================
print("Module 4: Identifying Infrastructure Tipping Points...")
fig, ax = plt.subplots(figsize=(10, 5))
PartialDependenceDisplay.from_estimator(rf, X_train, features=['Internet_Users_pct'], ax=ax)
plt.xlabel('Internet Users (% of Population)') 
plt.ylabel('Partial Dependence (FII Score)')
plt.title('Threshold Analysis: Impact of Connectivity on Inclusion')
plt.title('Threshold Analysis: Impact of Internet Penetration on Inclusion')
plt.savefig(current_folder / '10_Tipping_Point_Analysis.png')
plt.close()

print("\nMISSION COMPLETE! Plots 08, 09, and 10 are ready for your paper.")

# =====================================================================
# 5. DISSERTATION METRICS EXTRACTION (CHAPTER 4 RESULTS)
# =====================================================================
from sklearn.metrics import mean_squared_error

print("\n" + "="*50)
print("FINAL DISSERTATION METRICS FOR CHAPTER 4")
print("="*50)

# 1. R-Squared and RMSE
rf_rmse = np.sqrt(mean_squared_error(y_test, rf.predict(X_test)))
print(f"Traditional Linear OLS R-Squared: {lr_r2:.3f}")
print(f"Advanced Random Forest R-Squared: {rf_r2:.3f}")
print(f"Random Forest RMSE (Error Rate):  {rf_rmse:.3f}")

# 2. Top Predictors (Feature Importance)
print("\nTOP PREDICTORS (Proving the Tipping Point):")
feat_importances = pd.Series(rf.feature_importances_, index=features)
print(feat_importances.sort_values(ascending=False).head(3).to_string())

# 3. Future Forecast for India (2024-2027)
print("\nINDIA FI-INDEX FORECAST (2024-2027):")
# Grab India's last known data point (2023)
india_data = df[df['Country'] == 'India'].sort_values('Year')
last_known = india_data.iloc[-1].copy()

# Project future features and predict FII
future_years = [2024, 2025, 2026, 2027]
for year in future_years:
    # Simulate realistic infrastructure growth for India
    last_known['Log_Digital_Volume'] *= 1.05  # 5% growth in log volume
    last_known['Internet_Users_pct_Population'] = min(last_known['Internet_Users_pct_Population'] + 4.0, 100) # +4% internet penetration per year
    
    # Predict the new Financial Inclusion Index
    future_features = pd.DataFrame([last_known[features]])
    pred_fii = rf.predict(future_features)[0]
    print(f"Year {year}: Predicted FI-Index = {pred_fii:.2f}")

print("="*50 + "\n")