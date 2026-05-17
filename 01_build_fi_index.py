import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import sys

# ==========================================
# 0. The Ultimate Bulletproof File Finder
# ==========================================
current_folder = Path(__file__).parent.absolute()
print(f"Scanning folder: {current_folder}")

# Look for ANY Excel or CSV file in the folder automatically
data_files = list(current_folder.glob("*.xlsx")) + list(current_folder.glob("*.csv"))

# Remove our own output file from the list if it exists from a previous run
data_files = [f for f in data_files if "Panel_Data_with_FI_Index" not in f.name]

if not data_files:
    print(f"\nERROR: I looked in {current_folder} and found ZERO Excel or CSV files.")
    print("Please drag your dataset into this folder!")
    sys.exit()

data_file = data_files[0] # Grab the first valid dataset it finds
print(f"SUCCESS: Found your dataset! Using file: {data_file.name}")

# ==========================================
# 1. Global Visualization Settings (High-End Academic)
# ==========================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 11,
    'figure.dpi': 300, 
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# ==========================================
# 2. Load and Prep the Data
# ==========================================
try:
    if data_file.suffix == '.csv':
        df = pd.read_csv(data_file, encoding='latin1')
    else:
        df = pd.read_excel(data_file)
    print("Data loaded perfectly into pandas!")
except Exception as e:
    print(f"Failed to read the file. Error: {e}")
    sys.exit()

# Variables for the Core Financial Inclusion Index
index_vars = [
    'Bank_Branches_per_100k_Adults', 
    'ATMs_per_100k_Adults', 
    'Domestic_Credit_Private_Sector_pct_GDP',
    'Internet_Users_pct_Population',
    'Mobile_Cellular_Subscriptions_per_100'
]

print("Imputing missing data to maintain panel balance...")
df_imputed = df.copy()
for col in index_vars:
    # Forward fill then backward fill within each country to handle missing years
    df_imputed[col] = df_imputed.groupby('Country')[col].transform(lambda x: x.ffill().bfill())

# Standardize the features (Mean=0, Variance=1) - CRITICAL for PCA math
X = df_imputed[index_vars]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 3. Exploratory Data Analysis (EDA) Visuals
# ==========================================
print("Generating Plot 1: Correlation Heatmap...")
plt.figure(figsize=(8, 6))
corr_matrix = X.corr()
clean_labels = [label.replace('_', ' ').replace('pct', '%') for label in index_vars]
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1, 
            xticklabels=clean_labels, yticklabels=clean_labels, cbar_kws={'shrink': .8})
plt.title('Correlation Matrix of Financial & Digital Indicators', pad=20)
plt.xticks(rotation=45, ha='right')
plt.savefig(current_folder / '01_Correlation_Heatmap.png')
plt.close()

# ==========================================
# 4. Run PCA & Generate PCA Visuals
# ==========================================
print("Generating Plot 2: Scree Plot...")
pca = PCA()
pca.fit(X_scaled)

plt.figure(figsize=(8, 5))
eigenvalues = pca.explained_variance_ratio_ * 100
plt.bar(range(1, len(eigenvalues) + 1), eigenvalues, color='#2c3e50', alpha=0.8)
plt.plot(range(1, len(eigenvalues) + 1), np.cumsum(eigenvalues), color='#e74c3c', marker='o', linewidth=2, label='Cumulative Variance')
plt.title('Scree Plot: Variance Explained by Principal Components')
plt.xlabel('Principal Component')
plt.ylabel('Percentage of Variance Explained (%)')
plt.xticks(range(1, len(eigenvalues) + 1))
plt.legend()
plt.savefig(current_folder / '02_Scree_Plot.png')
plt.close()

print("Generating Plot 3: Feature Loadings...")
plt.figure(figsize=(10, 6))
loadings = pd.DataFrame(
    pca.components_.T * np.sqrt(pca.explained_variance_), 
    columns=[f'PC{i+1}' for i in range(len(index_vars))],
    index=index_vars
)
loadings_pc1 = loadings.sort_values(by='PC1', ascending=True)

sns.barplot(x=loadings_pc1['PC1'], y=loadings_pc1.index, palette='viridis', hue=loadings_pc1.index, legend=False)
plt.title('Feature Contributions to the Financial Inclusion Index')
plt.xlabel('Correlation with FI Index (PC1)')
plt.ylabel('')
plt.yticks(ticks=range(len(clean_labels)), labels=[l.replace('_', ' ').replace('pct', '%') for l in loadings_pc1.index])
plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
plt.savefig(current_folder / '03_Feature_Loadings.png')
plt.close()

# Calculate the actual index (0 to 100 scale)
fi_raw = pca.transform(X_scaled)[:, 0]
fi_min, fi_max = fi_raw.min(), fi_raw.max()
df_imputed['FI_Index_PCA'] = ((fi_raw - fi_min) / (fi_max - fi_min)) * 100

# ==========================================
# 5. Narrative Visual: The India Trajectory
# ==========================================
print("Generating Plot 4: India Time Series...")
plt.figure(figsize=(10, 5))
india_data = df_imputed[df_imputed['Country'] == 'India']

plt.plot(india_data['Year'], india_data['FI_Index_PCA'], color='#2980b9', marker='o', linewidth=2.5, markersize=8)

# Add a vertical line for UPI Launch (2016)
plt.axvline(x=2016, color='#e74c3c', linestyle='--', linewidth=2, alpha=0.7)
plt.text(2016.2, india_data['FI_Index_PCA'].min() + 5, 'UPI Launched\n(April 2016)', color='#c0392b', fontsize=10, fontweight='bold')

plt.title('Calculated Financial Inclusion Index for India (2010-2023)')
plt.xlabel('Year')
plt.ylabel('FI Index Score (0-100 Scale)')
plt.grid(True, linestyle=':', alpha=0.6)
plt.savefig(current_folder / '04_India_FI_Trajectory.png')
plt.close()

# Save the new dataset
output_excel = current_folder / 'Panel_Data_with_FI_Index.xlsx'
df_imputed.to_excel(output_excel, index=False)

print("\nMISSION ACCOMPLISHED! All 4 images and the new dataset have been saved directly to your folder.")


# --- 1. Extracting PCA Weights & Explained Variance ---
print("\n--- PCA RESULTS ---")
print(f"Explained Variance (PC1): {pca.explained_variance_ratio_[0]*100:.2f}%")
loadings = pca.components_[0]
for feat, weight in zip(features, loadings):
    print(f"Weight for {feat}: {weight:.4f}")

# --- 2. Extracting Regression Results (The Linear Paradox) ---
print("\n--- LINEAR REGRESSION SUMMARY ---")
# If using statsmodels
print(model.summary()) 
# OR if using sklearn
# print(f"Coefficients: {model.coef_}")

# --- 3. Extracting ML Performance (The Model Winner) ---
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

print("\n--- MACHINE LEARNING PERFORMANCE ---")
# Replace 'y_test' and 'y_pred' with your actual variable names
print(f"Random Forest R2 Score: {r2_score(y_test, rf_pred):.4f}")
print(f"XGBoost R2 Score: {r2_score(y_test, xgb_pred):.4f}")
print(f"XGBoost RMSE: {np.sqrt(mean_squared_error(y_test, xgb_pred)):.4f}")

# --- 4. Extracting the 2026-2027 Forecast ---
print("\n--- INDIA FI-INDEX FORECAST ---")
# Replace 'forecast_df' with the name of your prediction dataframe
print(forecast_df[['Year', 'Predicted_FII']])