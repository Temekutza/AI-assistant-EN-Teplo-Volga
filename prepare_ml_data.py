"""
Prepare and normalize data for ML models.
Creates training/validation/test datasets with proper feature engineering.
"""
import os
import sys
from typing import Tuple


def _ensure_local_lib() -> None:
    """Add local .venv_lib to sys.path if present."""
    root = os.path.dirname(os.path.abspath(__file__))
    local_lib = os.path.join(root, ".venv_lib")
    if os.path.isdir(local_lib) and local_lib not in sys.path:
        sys.path.insert(0, local_lib)


_ensure_local_lib()

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib


def load_raw_data(data_dir: str = "Data") -> pd.DataFrame:
    """
    Load all hourly data from daily Excel files.
    Returns a unified DataFrame with all records.
    """
    from analyze_tns import find_daily_files, parse_daily_file
    
    daily_files = find_daily_files(data_dir)
    print(f"Found {len(daily_files)} daily files")
    
    all_records = []
    for station, path, year, month in daily_files:
        try:
            recs = parse_daily_file(station, path, year, month)
            all_records.extend(recs)
        except Exception as exc:
            print(f"Error parsing {path}: {exc}")
            continue
    
    # Convert to DataFrame
    df = pd.DataFrame([
        {
            "station": r.station,
            "date": r.date,
            "year": r.year,
            "month": r.month,
            "Q_Gcal": r.Q_Gcal,
            "V1_m3": r.V1_m3,
            "V2_m3": r.V2_m3,
            "T1_C": r.T1_C,
            "T2_C": r.T2_C,
        }
        for r in all_records
    ])
    
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-based and derived features for better ML performance.
    """
    df = df.copy()
    
    # Time features
    df["hour"] = df["date"].dt.hour
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = df["date"].dt.isocalendar().week
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    
    # Cyclical encoding for time features (better for neural networks)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    
    # Derived features
    df["delta_T"] = df["T1_C"] - df["T2_C"]  # Temperature difference
    df["V_diff"] = df["V1_m3"] - df["V2_m3"]  # Volume difference (losses)
    df["V_avg"] = (df["V1_m3"] + df["V2_m3"]) / 2
    
    # Station encoding (binary for now, can be one-hot if more stations)
    df["station_encoded"] = (df["station"] == "ТНС30").astype(int)
    
    # Lag features (previous hour values)
    for col in ["Q_Gcal", "T1_C", "T2_C", "V1_m3"]:
        df[f"{col}_lag1"] = df.groupby("station")[col].shift(1)
        df[f"{col}_lag24"] = df.groupby("station")[col].shift(24)  # Same hour yesterday
        df[f"{col}_lag168"] = df.groupby("station")[col].shift(168)  # Same hour last week
    
    # Rolling statistics (moving averages)
    for window in [24, 168]:  # 24h and 7 days
        for col in ["Q_Gcal", "T1_C", "T2_C"]:
            df[f"{col}_rolling_mean_{window}h"] = (
                df.groupby("station")[col]
                .transform(lambda x: x.rolling(window, min_periods=1).mean())
            )
            df[f"{col}_rolling_std_{window}h"] = (
                df.groupby("station")[col]
                .transform(lambda x: x.rolling(window, min_periods=1).std())
            )
    
    return df


def prepare_datasets(
    df: pd.DataFrame,
    target_col: str = "Q_Gcal",
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train/val/test sets with proper time-based splitting.
    For time series, we use chronological split to avoid data leakage.
    """
    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)
    
    # Drop rows with NaN in target
    df = df.dropna(subset=[target_col])
    
    # Time-based split
    n = len(df)
    train_end = int(n * (1 - test_size - val_size))
    val_end = int(n * (1 - test_size))
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    print(f"Train set: {len(train_df)} samples ({train_df['date'].min()} to {train_df['date'].max()})")
    print(f"Val set: {len(val_df)} samples ({val_df['date'].min()} to {val_df['date'].max()})")
    print(f"Test set: {len(test_df)} samples ({test_df['date'].min()} to {test_df['date'].max()})")
    
    return train_df, val_df, test_df


def normalize_data(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list,
    target_col: str = "Q_Gcal",
    scaler_type: str = "standard",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize features and target using StandardScaler or MinMaxScaler.
    Fit on train set only to avoid data leakage.
    """
    # Select features
    X_train = train_df[feature_cols].fillna(0).values
    X_val = val_df[feature_cols].fillna(0).values
    X_test = test_df[feature_cols].fillna(0).values
    
    y_train = train_df[target_col].values
    y_val = val_df[target_col].values
    y_test = test_df[target_col].values
    
    # Initialize scalers
    if scaler_type == "standard":
        feature_scaler = StandardScaler()
        target_scaler = StandardScaler()
    else:
        feature_scaler = MinMaxScaler()
        target_scaler = MinMaxScaler()
    
    # Fit and transform
    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_val_scaled = feature_scaler.transform(X_val)
    X_test_scaled = feature_scaler.transform(X_test)
    
    y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_val_scaled = target_scaler.transform(y_val.reshape(-1, 1)).ravel()
    y_test_scaled = target_scaler.transform(y_test.reshape(-1, 1)).ravel()
    
    # Save scalers
    os.makedirs("models", exist_ok=True)
    joblib.dump(feature_scaler, "models/feature_scaler.pkl")
    joblib.dump(target_scaler, "models/target_scaler.pkl")
    joblib.dump(feature_cols, "models/feature_cols.pkl")
    
    print(f"Normalized {len(feature_cols)} features")
    print(f"Feature scaler: {scaler_type}")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train_scaled, y_val_scaled, y_test_scaled


def main():
    """Main pipeline: load, engineer, split, normalize, and save."""
    print("=" * 60)
    print("ML Data Preparation Pipeline")
    print("=" * 60)
    
    # Load raw data
    print("\n[1/5] Loading raw data...")
    df = load_raw_data()
    print(f"Loaded {len(df)} hourly records")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Stations: {df['station'].unique()}")
    
    # Feature engineering
    print("\n[2/5] Engineering features...")
    df = engineer_features(df)
    print(f"Total features after engineering: {len(df.columns)}")
    
    # Select feature columns (exclude metadata and target)
    exclude_cols = ["date", "station", "year", "month", "Q_Gcal"]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    print(f"Selected {len(feature_cols)} features for model")
    
    # Split datasets
    print("\n[3/5] Splitting datasets...")
    train_df, val_df, test_df = prepare_datasets(df, target_col="Q_Gcal")
    
    # Normalize
    print("\n[4/5] Normalizing data...")
    X_train, X_val, X_test, y_train, y_val, y_test = normalize_data(
        train_df, val_df, test_df, feature_cols, target_col="Q_Gcal", scaler_type="standard"
    )
    
    # Save processed data
    print("\n[5/5] Saving processed data...")
    os.makedirs("data/processed", exist_ok=True)
    
    np.save("data/processed/X_train.npy", X_train)
    np.save("data/processed/X_val.npy", X_val)
    np.save("data/processed/X_test.npy", X_test)
    np.save("data/processed/y_train.npy", y_train)
    np.save("data/processed/y_val.npy", y_val)
    np.save("data/processed/y_test.npy", y_test)
    
    # Save full dataframes for reference
    train_df.to_csv("data/processed/train_full.csv", index=False)
    val_df.to_csv("data/processed/val_full.csv", index=False)
    test_df.to_csv("data/processed/test_full.csv", index=False)
    
    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print("=" * 60)
    print(f"\nSaved to:")
    print(f"  - data/processed/*.npy (numpy arrays)")
    print(f"  - data/processed/*.csv (full dataframes)")
    print(f"  - models/*_scaler.pkl (scalers)")
    print(f"  - models/feature_cols.pkl (feature names)")
    print(f"\nDataset shapes:")
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape}")


if __name__ == "__main__":
    main()
