import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import pickle
import os
import warnings

warnings.filterwarnings('ignore')

def run_task2():
    print("="*50)
    print("TASK 2: MACHINE LEARNING APPROACH (KAGGLE DATASET)")
    print("="*50)

    data_path = 'Metro_Interstate_Traffic_Volume.csv'
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found!")
        return

    print(f"\n[1] Loading dataset: {data_path}")
    df = pd.read_csv(data_path)
    
    df['date_time'] = pd.to_datetime(df['date_time'])
    df['time_of_day'] = df['date_time'].dt.hour
    df['day_of_week'] = df['date_time'].dt.dayofweek
    
    cap_volume = df['traffic_volume'].quantile(0.95)
    df['traffic_multiplier'] = 1.0 + (df['traffic_volume'].clip(upper=cap_volume) / cap_volume) * 4.0
    
    print(f"Dataset Shape: {df.shape}")

    print("\n[2] Setting up Preprocessing Pipeline...")
    features = ['time_of_day', 'day_of_week', 'temp', 'rain_1h', 'snow_1h', 'clouds_all', 'weather_main']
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

    print("\n[3] Splitting Data (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("\n[4] Training and Comparing Models...")
    
    # Baseline models to compare
    models = {
        'Linear Regression': Pipeline(steps=[('preprocessor', preprocessor), ('regressor', LinearRegression())]),
        'Decision Tree': Pipeline(steps=[('preprocessor', preprocessor), ('regressor', DecisionTreeRegressor(max_depth=10, random_state=42))])
    }

    print("\n[4.a] Training baseline models...")
    best_mae = float('inf')
    best_model = None
    best_model_name = ""

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"{name:18} | MAE: {mae:.4f} | MSE: {mse:.4f} | R2: {r2:.4f}")
        if mae < best_mae:
            best_mae = mae
            best_model = model
            best_model_name = name

    # Hyperparameter tune RandomForest using GridSearchCV
    print("\n[4.b] Hyperparameter tuning RandomForest (GridSearchCV)...")
    rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', RandomForestRegressor(random_state=42))])
    param_grid = {
        'regressor__n_estimators': [50, 100],
        'regressor__max_depth': [8, 12]
    }
    grid = GridSearchCV(rf_pipeline, param_grid, scoring='neg_mean_absolute_error', cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)
    rf_best = grid.best_estimator_
    preds = rf_best.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"Random Forest (tuned) | MAE: {mae:.4f} | MSE: {mse:.4f} | R2: {r2:.4f}")

    if mae < best_mae:
        best_mae = mae
        best_model = rf_best
        best_model_name = f"Random Forest (tuned)"

    print(f"\nBest Model: {best_model_name}")

    if not os.path.exists('data'):
        os.makedirs('data')
    
    with open('data/traffic_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    print(f"Model saved to data/traffic_model.pkl")
    # Save evaluation metrics for the chosen model
    test_preds_final = best_model.predict(X_test)
    metrics = {
        'model_name': best_model_name,
        'test_mae': float(mean_absolute_error(y_test, test_preds_final)),
        'test_mse': float(mean_squared_error(y_test, test_preds_final)),
        'test_r2': float(r2_score(y_test, test_preds_final))
    }
    with open('data/task2_metrics.json', 'w') as mf:
        json.dump(metrics, mf, indent=2)
    print('Saved metrics to data/task2_metrics.json')

    print("\n[5] Generating Evaluation Plots (saving to 'evaluation_plots.png')...")
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    test_preds = best_model.predict(X_test)
    plt.scatter(y_test, test_preds, alpha=0.1)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.title(f'{best_model_name}: Actual vs Predicted')
    
    plt.subplot(1, 2, 2)
    sns.histplot(y_test - test_preds, kde=True)
    plt.title('Error Distribution')
    
    plt.tight_layout()
    plt.savefig('evaluation_plots.png')
    print("Plots saved.")

    print("\nDone!")

if __name__ == "__main__":
    run_task2()
