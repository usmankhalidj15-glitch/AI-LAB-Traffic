import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""# Task 2: Machine Learning Approach for Traffic Prediction
This notebook implements a machine learning pipeline to predict a traffic multiplier based on temporal and environmental features, using the **Metro Interstate Traffic Volume** Kaggle dataset.

## 1. Data Preprocessing
We load the `Metro_Interstate_Traffic_Volume.csv` dataset and perform:
- **Feature Engineering**: Extracting `time_of_day` and `day_of_week`. Using environmental features like `temp`, `rain_1h`, `snow_1h`, and `clouds_all`. Creating a `traffic_multiplier` target variable.
- **Handling Missing Values & Encoding**: Normalizing numeric features and one-hot encoding the categorical `weather_main` feature.
"""))

cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('Metro_Interstate_Traffic_Volume.csv')

df['date_time'] = pd.to_datetime(df['date_time'])
df['time_of_day'] = df['date_time'].dt.hour
df['day_of_week'] = df['date_time'].dt.dayofweek

cap_volume = df['traffic_volume'].quantile(0.95)
df['traffic_multiplier'] = 1.0 + (df['traffic_volume'].clip(upper=cap_volume) / cap_volume) * 4.0

print(f"Dataset Shape: {df.shape}")
df[['time_of_day', 'day_of_week', 'temp', 'rain_1h', 'snow_1h', 'clouds_all', 'weather_main', 'traffic_multiplier']].head()
"""))

cells.append(nbf.v4.new_markdown_cell("""### Preprocessing Pipeline Setup
We prepare the feature set (`X`) and target variable (`y`) and apply missing value imputation, scaling, and one-hot encoding.
"""))

cells.append(nbf.v4.new_code_cell("""features = ['time_of_day', 'day_of_week', 'temp', 'rain_1h', 'snow_1h', 'clouds_all', 'weather_main']
X = df[features]
y = df['traffic_multiplier']

numeric_features = ['time_of_day', 'day_of_week', 'temp', 'rain_1h', 'snow_1h', 'clouds_all']
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_features = ['weather_main']
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])
"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. & 3. Model Implementation & Training (80/20 Split)
We evaluate two primary models: **Linear Regression** and **Decision Tree Regressor**, along with **Random Forest** (advanced requirement).
"""))

cells.append(nbf.v4.new_code_cell("""from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('regressor', LinearRegression())])

dt_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('regressor', DecisionTreeRegressor(max_depth=10, random_state=42))])

rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('regressor', RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42))])

print("Training Linear Regression...")
lr_pipeline.fit(X_train, y_train)

print("Training Decision Tree...")
dt_pipeline.fit(X_train, y_train)

print("Training Random Forest...")
rf_pipeline.fit(X_train, y_train)
print("Training Complete!")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 4. Evaluation Metrics
We compare models using Mean Absolute Error (MAE) and Mean Squared Error (MSE).
"""))

cells.append(nbf.v4.new_code_cell("""from sklearn.metrics import mean_absolute_error, mean_squared_error

models = {'Linear Regression': lr_pipeline, 'Decision Tree': dt_pipeline, 'Random Forest': rf_pipeline}
predictions = {}

for name, model in models.items():
    preds = model.predict(X_test)
    predictions[name] = preds
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    print(f"--- {name} ---")
    print(f"MAE: {mae:.4f} | MSE: {mse:.4f}\\n")
"""))

cells.append(nbf.v4.new_markdown_cell("""### Visualizations
- Actual vs Predicted
- Error Distribution
- Feature Importance (from Decision Tree)
"""))

cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.scatter(y_test, predictions['Random Forest'], alpha=0.1, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Multiplier')
plt.ylabel('Predicted Multiplier')
plt.title('RF: Actual vs Predicted')

plt.subplot(1, 3, 2)
errors = y_test - predictions['Random Forest']
plt.hist(errors, bins=50, color='purple', alpha=0.7)
plt.xlabel('Prediction Error')
plt.ylabel('Frequency')
plt.title('Error Distribution')

plt.subplot(1, 3, 3)
encoded_cat = dt_pipeline.named_steps['preprocessor'].transformers_[1][1].named_steps['onehot'].get_feature_names_out(categorical_features)
all_features = numeric_features + list(encoded_cat)
importances = dt_pipeline.named_steps['regressor'].feature_importances_

indices = np.argsort(importances)[-5:]
plt.barh(range(len(indices)), importances[indices], color='green', align='center')
plt.yticks(range(len(indices)), [all_features[i] for i in indices])
plt.xlabel('Relative Importance')
plt.title('Feature Importance (Decision Tree)')

plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Integration with A*
The predicted multiplier dynamically adjusts the edge weights (`travel_time` * `multiplier`) in the pathfinding graph.
"""))

cells.append(nbf.v4.new_code_cell("""def predict_multiplier(hour, day, weather):
    new_data = pd.DataFrame({
        'time_of_day': [hour], 
        'day_of_week': [day], 
        'temp': [290.0], 
        'rain_1h': [0.0], 
        'snow_1h': [0.0], 
        'clouds_all': [40], 
        'weather_main': [weather]
    })
    return rf_pipeline.predict(new_data)[0]

scenario_multiplier = predict_multiplier(hour=18, day=2, weather='Rain')
print(f"Scenario: Wednesday 6 PM, Raining")
print(f"Predicted Traffic Multiplier: {scenario_multiplier:.2f}")
print(f"An edge with a base cost of 100 seconds would be adjusted to {100 * scenario_multiplier:.2f} seconds.")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 6. Saving Model
We save the best performing model (Random Forest) via `pickle` for the application to load.
"""))

cells.append(nbf.v4.new_code_cell("""import pickle
import os

if not os.path.exists('data'):
    os.makedirs('data')

with open('data/traffic_model.pkl', 'wb') as f:
    pickle.dump(rf_pipeline, f)
print("Model saved successfully to data/traffic_model.pkl")
"""))

nb['cells'] = cells

with open('Task2_ML_Approach.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook 'Task2_ML_Approach.ipynb' generated successfully.")
