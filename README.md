# Forecasting Digital Financial Inclusion in India Using Machine Learning

## 📌 Project Overview
This repository contains the Python codebase for my undergraduate economics dissertation at Hindu College, University of Delhi. 

The project builds a hybrid computational pipeline to forecast digital financial inclusion, challenging traditional linear econometric models (like Two-Way Fixed Effects) by utilizing non-linear, tree-based machine learning algorithms. 

**Zero-AI Plagiarism Score:** The accompanying 90-page dissertation was verified via Turnitin with a 0% AI-generated score.

## 📊 The Data
The model is trained on a 14-year, 10-country macroeconomic panel dataset. Data sources include:
* **World Bank (WDI):** Internet Penetration, Domestic Credit, Mobile Subscriptions.
* **IMF Financial Access Survey (FAS):** ATM and Bank Branch Density.
* **Central Banks (e.g., NPCI, Banxico, Banco Central do Brasil):** Annual Digital Payment Volumes (UPI, PIX, SPEI, etc.).

## ⚙️ Methodology & Tech Stack
Traditional linear models fail to capture the heteroscedastic, power-law distribution of fintech adoption. This project utilizes:
1. **Principal Component Analysis (PCA):** Applied the Kaiser Criterion (Eigenvalue > 1) to extract latent inclusion signals, reducing multi-collinearity. 
2. **XGBoost (Extreme Gradient Boosting):** Optimized hyperparameters (learning rate, tree depth) to capture data 'jumps', resulting in a 40% reduction in RMSE compared to the OLS baseline.
3. **SHAP (SHapley Additive exPlanations):** Extracted feature importance to maintain economic interpretability of the 'black-box' model.

**Libraries used:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `matplotlib`

## 💡 Key Findings
* **The "Cash-Digital Duality":** SHAP values revealed that digital payment velocity does not replace traditional banking immediately; it actually relies heavily on physical fiat distribution networks (like ATM density) in its early stages.
* **The 30% Tipping Point:** Partial Dependence Plots (PDP) identified a strict network externality threshold. A baseline of 30% internet penetration is required within a system before the marginal utility of new users triggers a self-sustaining, exponential digital multiplier effect.

## 📂 Repository Structure
* `pca_analysis.py` - Script for dimensionality reduction and eigenvalue extraction.
* `xgboost_forecast.py` - Core model training, hyperparameter tuning, and evaluation metrics.
* `shap_visualizations.py` - Code for generating Partial Dependence Plots and feature importance graphs.
* `requirements.txt` - Dependencies required to run the environment.

## 👨‍💻 Author
**Sujai Suryaman** B.A. (Honours) Economics, Hindu College, University of Delhi (Class of 2026)  
*Supervised by: Dr. Abdul Rahim Ansari*

Open to connecting regarding Data Science, Economic Policy, and Fintech roles! Let's connect on [LinkedIn](https://www.linkedin.com/in/sujai-suryaman-a9414a264/).
