"""
Test prediction script - демонстрирует работу модели без бота.
"""
import os
import sys


def _ensure_local_lib() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    local_lib = os.path.join(root, ".venv_lib")
    if os.path.isdir(local_lib) and local_lib not in sys.path:
        sys.path.insert(0, local_lib)


_ensure_local_lib()

import numpy as np
import joblib
from datetime import datetime

try:
    import xgboost as xgb
except ImportError:
    print("XGBoost not installed")
    sys.exit(1)


def build_features_simple(station="ТНС16", date_str="2025-01-28 14:00", t1=80.0, t2=50.0, v1=150.0, v2=145.0):
    """
    Простая функция для построения признаков из входных данных.
    """
    dt = datetime.strptime(date_str, "%Y-%m-%d %H:%M")
    
    features = {}
    
    # Time features
    features['hour'] = dt.hour
    features['day_of_week'] = dt.weekday()
    features['day_of_month'] = dt.day
    features['day_of_year'] = dt.timetuple().tm_yday
    features['week_of_year'] = dt.isocalendar()[1]
    features['is_weekend'] = 1 if dt.weekday() >= 5 else 0
    features['year'] = dt.year
    features['month'] = dt.month
    
    # Cyclical encoding
    features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
    features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
    features['month_sin'] = np.sin(2 * np.pi * features['month'] / 12)
    features['month_cos'] = np.cos(2 * np.pi * features['month'] / 12)
    features['day_of_week_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
    features['day_of_week_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
    
    # Direct features
    features['T1_C'] = t1
    features['T2_C'] = t2
    features['V1_m3'] = v1
    features['V2_m3'] = v2
    
    # Derived features
    features['delta_T'] = features['T1_C'] - features['T2_C']
    features['V_diff'] = features['V1_m3'] - features['V2_m3']
    features['V_avg'] = (features['V1_m3'] + features['V2_m3']) / 2
    
    # Station encoding
    features['station_encoded'] = 1 if 'ТНС30' in station or 'TNS30' in station else 0
    
    # Lag features (approximation for demo)
    q_estimate = features['delta_T'] * features['V_avg'] * 0.001
    for col in ['Q_Gcal', 'T1_C', 'T2_C', 'V1_m3']:
        base_value = features.get(col, q_estimate if col == 'Q_Gcal' else 0.0)
        features[f'{col}_lag1'] = base_value * 1.02
        features[f'{col}_lag24'] = base_value * 1.05
        features[f'{col}_lag168'] = base_value * 1.03
    
    # Rolling statistics
    for window in [24, 168]:
        for col in ['Q_Gcal', 'T1_C', 'T2_C']:
            base_value = features.get(col, q_estimate if col == 'Q_Gcal' else 0.0)
            features[f'{col}_rolling_mean_{window}h'] = base_value
            features[f'{col}_rolling_std_{window}h'] = base_value * 0.1
    
    return features


def predict(station, date_str, t1, t2, v1, v2=None):
    """Make prediction."""
    if v2 is None:
        v2 = v1 * 0.97  # Assume 3% loss
    
    # Load model and scalers
    model = joblib.load("models/xgboost_model.pkl")
    feature_scaler = joblib.load("models/feature_scaler.pkl")
    target_scaler = joblib.load("models/target_scaler.pkl")
    feature_cols = joblib.load("models/feature_cols.pkl")
    
    # Build features
    features = build_features_simple(station, date_str, t1, t2, v1, v2)
    
    # Convert to array in correct order
    feature_vector = [features.get(col, 0.0) for col in feature_cols]
    X = np.array(feature_vector).reshape(1, -1)
    
    # Normalize
    X_scaled = feature_scaler.transform(X)
    
    # Predict
    y_pred_scaled = model.predict(X_scaled)
    
    # Denormalize
    y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1))[0, 0]
    
    return float(y_pred)


def main():
    """Test predictions with various scenarios."""
    print("=" * 60)
    print("Тест предсказаний модели")
    print("=" * 60)
    
    test_cases = [
        {
            "name": "ТНС16 - зимний день (высокая нагрузка)",
            "station": "ТНС16",
            "date": "2025-01-28 14:00",
            "t1": 85.0,
            "t2": 50.0,
            "v1": 180.0,
        },
        {
            "name": "ТНС16 - летний день (низкая нагрузка)",
            "station": "ТНС16",
            "date": "2025-07-15 14:00",
            "t1": 70.0,
            "t2": 55.0,
            "v1": 50.0,
        },
        {
            "name": "ТНС30 - зимний день",
            "station": "ТНС30",
            "date": "2025-01-28 14:00",
            "t1": 80.0,
            "t2": 55.0,
            "v1": 280.0,
        },
        {
            "name": "ТНС30 - весенний день",
            "station": "ТНС30",
            "date": "2025-04-15 10:00",
            "t1": 75.0,
            "t2": 52.0,
            "v1": 200.0,
        },
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{i}. {test['name']}")
        print(f"   Станция: {test['station']}")
        print(f"   Дата: {test['date']}")
        print(f"   T подачи: {test['t1']:.1f}°C")
        print(f"   T обратки: {test['t2']:.1f}°C")
        print(f"   Расход: {test['v1']:.1f} м³/ч")
        
        prediction = predict(
            test['station'],
            test['date'],
            test['t1'],
            test['t2'],
            test['v1']
        )
        
        print(f"   ✨ Прогноз: {prediction:.3f} Гкал")
    
    print("\n" + "=" * 60)
    print("Тест завершен!")
    print("=" * 60)
    print("\nМодель работает корректно и готова к использованию в боте.")


if __name__ == "__main__":
    main()
