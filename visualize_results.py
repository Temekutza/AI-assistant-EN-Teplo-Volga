"""
Visualize model results and feature importance.
Создает графики для анализа модели.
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
import pandas as pd
import joblib

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available. Install with:")
    print("  python3 -m pip install --target ./.venv_lib matplotlib seaborn")


def plot_feature_importance():
    """Plot top 20 most important features."""
    if not MATPLOTLIB_AVAILABLE:
        return
    
    # Load model and feature names
    model = joblib.load("models/xgboost_model.pkl")
    feature_cols = joblib.load("models/feature_cols.pkl")
    
    # Get feature importance
    importance = model.feature_importances_
    
    # Create dataframe
    df_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    # Plot top 20
    top_n = 20
    df_top = df_importance.head(top_n)
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(top_n), df_top['importance'].values)
    plt.yticks(range(top_n), df_top['feature'].values)
    plt.xlabel('Важность признака')
    plt.title(f'Top {top_n} самых важных признаков модели')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
    print(f"✅ График сохранен: feature_importance.png")
    
    # Print top features
    print("\n📊 Топ-10 самых важных признаков:")
    for i, row in df_top.head(10).iterrows():
        print(f"  {row['feature']:30s} : {row['importance']:.4f}")


def plot_predictions_vs_actual():
    """Plot predictions vs actual values on test set."""
    if not MATPLOTLIB_AVAILABLE:
        return
    
    # Load data
    X_test = np.load("data/processed/X_test.npy")
    y_test = np.load("data/processed/y_test.npy")
    
    # Load model and scalers
    model = joblib.load("models/xgboost_model.pkl")
    feature_scaler = joblib.load("models/feature_scaler.pkl")
    target_scaler = joblib.load("models/target_scaler.pkl")
    
    # Predict
    y_pred_scaled = model.predict(X_test)
    
    # Denormalize
    y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    y_actual = target_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
    
    # Plot
    plt.figure(figsize=(10, 10))
    plt.scatter(y_actual, y_pred, alpha=0.3, s=10)
    
    # Perfect prediction line
    min_val = min(y_actual.min(), y_pred.min())
    max_val = max(y_actual.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Идеальное предсказание')
    
    plt.xlabel('Фактическое значение (Гкал)')
    plt.ylabel('Предсказанное значение (Гкал)')
    plt.title('Предсказания модели vs Фактические значения')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('predictions_vs_actual.png', dpi=150, bbox_inches='tight')
    print(f"✅ График сохранен: predictions_vs_actual.png")


def plot_error_distribution():
    """Plot distribution of prediction errors."""
    if not MATPLOTLIB_AVAILABLE:
        return
    
    # Load data
    X_test = np.load("data/processed/X_test.npy")
    y_test = np.load("data/processed/y_test.npy")
    
    # Load model and scalers
    model = joblib.load("models/xgboost_model.pkl")
    target_scaler = joblib.load("models/target_scaler.pkl")
    
    # Predict
    y_pred_scaled = model.predict(X_test)
    
    # Denormalize
    y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    y_actual = target_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
    
    # Calculate errors
    errors = y_pred - y_actual
    
    # Plot
    plt.figure(figsize=(12, 5))
    
    # Histogram
    plt.subplot(1, 2, 1)
    plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Ошибка предсказания (Гкал)')
    plt.ylabel('Частота')
    plt.title('Распределение ошибок')
    plt.axvline(x=0, color='r', linestyle='--', lw=2)
    plt.grid(True, alpha=0.3)
    
    # Box plot
    plt.subplot(1, 2, 2)
    plt.boxplot(errors, vert=True)
    plt.ylabel('Ошибка предсказания (Гкал)')
    plt.title('Box plot ошибок')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('error_distribution.png', dpi=150, bbox_inches='tight')
    print(f"✅ График сохранен: error_distribution.png")
    
    # Print statistics
    print("\n📈 Статистика ошибок:")
    print(f"  Среднее: {errors.mean():.4f} Гкал")
    print(f"  Медиана: {np.median(errors):.4f} Гкал")
    print(f"  Std: {errors.std():.4f} Гкал")
    print(f"  Min: {errors.min():.4f} Гкал")
    print(f"  Max: {errors.max():.4f} Гкал")


def plot_time_series_sample():
    """Plot sample time series predictions."""
    if not MATPLOTLIB_AVAILABLE:
        return
    
    # Load test data
    test_df = pd.read_csv("data/processed/test_full.csv")
    test_df['date'] = pd.to_datetime(test_df['date'])
    
    # Filter one station and one week
    station = "ТНС16"
    df = test_df[test_df['station'] == station].head(168)  # 1 week
    
    if len(df) == 0:
        print("⚠️ Недостаточно данных для графика временного ряда")
        return
    
    # Load predictions
    X_test = np.load("data/processed/X_test.npy")[:168]
    y_test = np.load("data/processed/y_test.npy")[:168]
    
    model = joblib.load("models/xgboost_model.pkl")
    target_scaler = joblib.load("models/target_scaler.pkl")
    
    y_pred_scaled = model.predict(X_test)
    y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    y_actual = target_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
    
    # Plot
    plt.figure(figsize=(15, 6))
    plt.plot(df['date'].values, y_actual, label='Фактическое', linewidth=2)
    plt.plot(df['date'].values, y_pred, label='Предсказание', linewidth=2, linestyle='--')
    plt.xlabel('Время')
    plt.ylabel('Потребление тепла (Гкал)')
    plt.title(f'Пример предсказаний: {station} (1 неделя)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('time_series_sample.png', dpi=150, bbox_inches='tight')
    print(f"✅ График сохранен: time_series_sample.png")


def main():
    """Generate all visualizations."""
    print("=" * 60)
    print("Визуализация результатов модели")
    print("=" * 60)
    
    if not MATPLOTLIB_AVAILABLE:
        print("\n⚠️ matplotlib не установлен!")
        print("Установите командой:")
        print("  python3 -m pip install --target ./.venv_lib matplotlib seaborn")
        return
    
    print("\n[1/4] Важность признаков...")
    try:
        plot_feature_importance()
    except Exception as e:
        print(f"❌ Ошибка: {e}")
    
    print("\n[2/4] Предсказания vs Факт...")
    try:
        plot_predictions_vs_actual()
    except Exception as e:
        print(f"❌ Ошибка: {e}")
    
    print("\n[3/4] Распределение ошибок...")
    try:
        plot_error_distribution()
    except Exception as e:
        print(f"❌ Ошибка: {e}")
    
    print("\n[4/4] Пример временного ряда...")
    try:
        plot_time_series_sample()
    except Exception as e:
        print(f"❌ Ошибка: {e}")
    
    print("\n" + "=" * 60)
    print("✅ Визуализация завершена!")
    print("=" * 60)
    print("\nСозданные файлы:")
    print("  • feature_importance.png")
    print("  • predictions_vs_actual.png")
    print("  • error_distribution.png")
    print("  • time_series_sample.png")


if __name__ == "__main__":
    main()
