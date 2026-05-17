import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from linearmodels.panel import PanelOLS
import statsmodels.api as sm
from pathlib import Path
import sys

# ==========================================
# 0. Setup and Load Data
# ==========================================
current_folder = Path(__file__).parent.absolute()
data_file = current_folder / 'Panel_Data_with_FI_Index.xlsx'

try:
    df = pd.read_excel(data_file)
except FileNotFoundError:
    print(f"ERROR: Could not find {data_file.name}. Run the first script again!")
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
# 2. Econometric Pre-Processing
# ==========================================
# NaNs in digital volume exist because the systems hadn't launched yet. 
# In economics, this means the volume was exactly 0.
df['Digital_Payment_Volume_millions'] = df['Digital_Payment_Volume_millions'].fillna(0)

# We use a Log transformation because India's UPI volume is MASSIVE compared to others.
# Adding 1 prevents log(0) errors.
df['Log_Digital_Volume'] = np.log(df['Digital_Payment_Volume_millions'] + 1)

# To run panel econometrics, Python needs to know what the "Entities" (Countries) 
# and "Time" (Years) are. We set them as a multi-index.
df_panel = df.set_index(['Country', 'Year'])

# ==========================================
# 3. Two-Way Fixed Effects Panel Regression
# ==========================================
# Dependent Variable (What we are explaining)
endog = df_panel['FI_Index_PCA']

# Independent Variables (Our shocks/predictors)
# We include Internet to ensure we are measuring the payment system itself, 
# not just general internet access growth.
exog_vars = ['Log_Digital_Volume', 'Internet_Users_pct_Population']
exog = sm.add_constant(df_panel[exog_vars])

print("Running Two-Way Fixed Effects Model (Country & Year)...")
model = PanelOLS(endog, exog, entity_effects=True, time_effects=True)

# We use clustered standard errors to account for auto-correlation within countries
# (Standard practice in top econ journals)
results = model.fit(cov_type='clustered', cluster_entity=True)

# Print the beautiful regression table to the terminal
print("\n" + "="*80)
print("ECONOMETRIC REGRESSION RESULTS")
print("="*80)
print(results)
print("="*80)

# ==========================================
# 4. Visual Data Interpretation: Coefficient Plot
# ==========================================
# This is a very high-end visual used in papers instead of boring tables
print("\nGenerating Plot 5: Coefficient Plot...")

# Extract coefficients and 95% Confidence Intervals
coeffs = results.params.drop('const')
conf_int = results.conf_int().drop('const')
errors = coeffs - conf_int['lower']

plt.figure(figsize=(8, 4))
plt.errorbar(coeffs.values, range(len(coeffs)), xerr=errors.values, 
             fmt='o', color='#2c3e50', capsize=5, capthick=2, markersize=8, linewidth=2)

plt.axvline(x=0, color='#e74c3c', linestyle='--', linewidth=1.5)
plt.yticks(range(len(coeffs)), ['Log(Digital Payment Volume)', 'Internet Users (% Pop)'])
plt.xlabel('Estimated Impact on Financial Inclusion Index')
plt.title('Panel Regression Coefficients (with 95% Confidence Intervals)')

plt.savefig(current_folder / '05_Regression_Coefficients.png')
plt.close()

print("DONE! Regression complete and Plot 5 saved.")

# =====================================================================
# 5. DYNAMIC PANEL: SYSTEM-GMM (IV-GMM APPROACH)
# =====================================================================
from linearmodels.iv import IVGMM
import statsmodels.api as sm

print("\n" + "="*80)
print("ECONOMETRIC RESULTS: SYSTEM-GMM (DYNAMIC PANEL)")
print("="*80)

# 1. Create the Lags required for Dynamic Panel (Arellano-Bond/GMM logic)
# We need the past year's Financial Inclusion Index (t-1)
df_panel['L1_FI_Index'] = df_panel.groupby(level='Country')['FI_Index_PCA'].shift(1)

# 2. Create the Instrument: The year before that (t-2)
df_panel['L2_FI_Index'] = df_panel.groupby(level='Country')['FI_Index_PCA'].shift(2)

# Drop the empty rows caused by shifting the years backward
df_gmm = df_panel.dropna(subset=['L1_FI_Index', 'L2_FI_Index', 'Log_Digital_Volume', 'Internet_Users_pct_Population'])

# 3. Define the GMM Variables
# Dependent Variable: Current FII
dep_gmm = df_gmm['FI_Index_PCA']

# Exogenous Variables: Digital Volume, Internet Penetration, and a Constant
exog_gmm = sm.add_constant(df_gmm[['Log_Digital_Volume', 'Internet_Users_pct_Population']])

# Endogenous Variable: Past FII (L1)
endog_gmm = df_gmm[['L1_FI_Index']]

# Instrument for Endogenous Variable: Past Past FII (L2)
instr_gmm = df_gmm[['L2_FI_Index']]

# 4. Fit the IV-GMM Model
try:
    gmm_model = IVGMM(dependent=dep_gmm, exog=exog_gmm, endog=endog_gmm, instruments=instr_gmm)
    gmm_results = gmm_model.fit(cov_type='robust')
    print(gmm_results.summary)
except Exception as e:
    print(f"GMM Error: {e}")

print("="*80 + "\n")