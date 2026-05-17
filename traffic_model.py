import pandas as pd
import numpy as np
import pickle
import os
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

MODEL_PATH = "data/traffic_model.pkl"
DATA_PATH = "Metro_Interstate_Traffic_Volume.csv"

def load_and_preprocess_data(filepath=DATA_PATH):
    df = pd.read_csv(filepath)
    df['date_time'] = pd.to_datetime(df['date_time'])
    df['time_of_day'] = df['date_time'].dt.hour
    df['day_of_week'] = df['date_time'].dt.dayofweek
    
    cap_volume = df['traffic_volume'].quantile(0.95)
    df['traffic_multiplier'] = 1.0 + (df['traffic_volume'].clip(upper=cap_volume) / cap_volume) * 4.0
    
    return df

def train_model():
    if not os.path.exists('data'):
        os.makedirs('data')
        
    print("Loading data and training model...")
    df = load_and_preprocess_data(DATA_PATH)
    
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

    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('regressor', RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42))])
    
    model.fit(X, y)
    
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    print("Model saved to", MODEL_PATH)
    
    return model

def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                return pickle.load(f)
        except:
            return train_model()
    else:
        return train_model()

def map_weather_condition(weather_int):
    mapping = {0: 'Clear', 1: 'Rain', 2: 'Clouds', 3: 'Snow'}
    if isinstance(weather_int, (int, np.integer, float)):
        return mapping.get(int(weather_int), 'Clear')
    return weather_int


def predict_single(model, hour, day_of_week, weather_condition):
    """Predict multiplier for a single instance and return scalar."""
    res = predict_traffic_batch(model, [hour], [day_of_week], [weather_condition])
    return float(res[0])


def get_model_info(metrics_path='data/task2_metrics.json'):
    """Load saved metrics about the trained model, if present."""
    if os.path.exists(metrics_path):
        try:
            import json
            with open(metrics_path, 'r') as f:
                return json.load(f)
        except Exception:
            return None
    return None

def predict_traffic_batch(model, time_of_day, day_of_week, weather_conditions):
    weather_main = [map_weather_condition(w) for w in weather_conditions]
    
    X = pd.DataFrame({
        'time_of_day': time_of_day,
        'day_of_week': day_of_week,
        'temp': [290.0] * len(time_of_day),
        'rain_1h': [0.0] * len(time_of_day),
        'snow_1h': [0.0] * len(time_of_day),
        'clouds_all': [40.0] * len(time_of_day),
        'weather_main': weather_main
    })
    
    return model.predict(X)
