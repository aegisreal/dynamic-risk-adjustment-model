import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRegressor
import xgboost as xgb
import shap
from statsmodels.tsa.arima.model import ARIMA
from scipy.stats import linregress

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import shap
import matplotlib.pyplot as plt


# Simulate enrollee data: demographics, health history, and future costs
np.random.seed(42)
n = 3000
df = pd.DataFrame({
    'age': np.random.randint(18, 85, n),
    'gender': np.random.choice(['Male', 'Female'], n, p=[0.5, 0.5]),
    'comorbidities_count': np.random.poisson(1.2, n),
    'chronic_conditions': np.random.binomial(1, 0.4, n),
    'past_year_cost': np.random.exponential(600, n),  # historical spending
    'ed_visits_last_year': np.random.poisson(0.8, n),
    'rural': np.random.binomial(1, 0.35, n),
})


# Simulate next year's cost (target variable)
df['next_year_cost'] = (
    df['age'] * 11 +
    df['comorbidities_count'] * 180 +
    df['past_year_cost'] * 0.7 +
    df['ed_visits_last_year'] * 120 +
    np.random.normal(0, 110, n)  # noise
)
df['next_year_cost'] = np.clip(df['next_year_cost'], 200, 5000)  # realistic bounds


# Prepare features (one-hot encode categorical)
X = pd.get_dummies(df[['age', 'comorbidities_count', 'past_year_cost',
                       'ed_visits_last_year', 'rural', 'chronic_conditions']], drop_first=True)
y = df['next_year_cost']


# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Train XGBoost model
model = XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42)
model.fit(X_train, y_train)


# Predict and evaluate
y_pred = model.predict(X_test)
rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
mae = np.mean(np.abs(y_test - y_pred))
r2 = 1 - (np.sum((y_test - y_pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2))

print(f"Model Performance: RMSE = ${rmse:.0f}, MAE = ${mae:.0f}, R² = {r2:.3f}")


# SHAP explainability for policy trust
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)


# Summary plot: which factors drive cost predictions?
shap.summary_plot(shap_values, X_test, feature_names=X.columns, show=False)
plt.title("SHAP Feature Importance: Drivers of Predicted Healthcare Costs")
plt.show()


# Example: Generate risk-adjusted capitation
df['predicted_cost'] = model.predict(pd.get_dummies(df[X.columns], drop_first=True))
df['risk_score'] = (df['predicted_cost'] - df['predicted_cost'].min()) / \
                   (df['predicted_cost'].max() - df['predicted_cost'].min())

print("Sample of Predicted Risk Scores for Capitation Adjustment:")
print(df[['age', 'comorbidities_count', 'predicted_cost', 'risk_score']].head(10))

# Export for system integration
# df[['enrollee_id', 'predicted_cost', 'risk_score']].to_csv("risk_adjustment_output.csv", index=False)


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import shap
import matplotlib.pyplot as plt

# Simulate enrollee data: demographics, health history, and future costs
np.random.seed(42)
n = 3000
df = pd.DataFrame({
    'age': np.random.randint(18, 85, n),
    'gender': np.random.choice(['Male', 'Female'], n, p=[0.5, 0.5]),
    'comorbidities_count': np.random.poisson(1.2, n),
    'chronic_conditions': np.random.binomial(1, 0.4, n),
    'past_year_cost': np.random.exponential(600, n),  # historical spending
    'ed_visits_last_year': np.random.poisson(0.8, n),
    'rural': np.random.binomial(1, 0.35, n),
})

# Simulate next year's cost (target variable)
df['next_year_cost'] = (
    df['age'] * 11 +
    df['comorbidities_count'] * 180 +
    df['past_year_cost'] * 0.7 +
    df['ed_visits_last_year'] * 120 +
    np.random.normal(0, 110, n)  # noise
)
df['next_year_cost'] = np.clip(df['next_year_cost'], 200, 5000)  # realistic bounds

# Prepare features (one-hot encode categorical)
X = pd.get_dummies(df[['age', 'comorbidities_count', 'past_year_cost',
                       'ed_visits_last_year', 'rural', 'chronic_conditions']], drop_first=True)
y = df['next_year_cost']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train XGBoost model
model = XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
mae = np.mean(np.abs(y_test - y_pred))
r2 = 1 - (np.sum((y_test - y_pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2))

print(f"Model Performance: RMSE = ${rmse:.0f}, MAE = ${mae:.0f}, R² = {r2:.3f}")

# SHAP explainability for policy trust
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Summary plot: which factors drive cost predictions?
shap.summary_plot(shap_values, X_test, feature_names=X.columns, show=False)
plt.title("SHAP Feature Importance: Drivers of Predicted Healthcare Costs")
plt.show()

# Example: Generate risk-adjusted capitation
df['predicted_cost'] = model.predict(pd.get_dummies(df[X.columns], drop_first=True))
df['risk_score'] = (df['predicted_cost'] - df['predicted_cost'].min()) / \
                   (df['predicted_cost'].max() - df['predicted_cost'].min())

print("Sample of Predicted Risk Scores for Capitation Adjustment:")
print(df[['age', 'comorbidities_count', 'predicted_cost', 'risk_score']].head(10))

# Export for system integration
# df[['enrollee_id', 'predicted_cost', 'risk_score']].to_csv("risk_adjustment_output.csv", index=False)
