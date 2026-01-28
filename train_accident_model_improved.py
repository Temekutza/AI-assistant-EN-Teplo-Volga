"""
Улучшенная версия обучения модели с обработкой несбалансированных данных.
Оптимизирована для RTX 4070 Ti 12GB.
"""
import os
import sys


def _ensure_local_lib():
    root = os.path.dirname(os.path.abspath(__file__))
    local_lib = os.path.join(root, ".venv_lib")
    if os.path.isdir(local_lib) and local_lib not in sys.path:
        sys.path.insert(0, local_lib)


_ensure_local_lib()

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, roc_curve
import joblib
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, classification_report, confusion_matrix
)

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("❌ XGBoost не установлен")


def find_optimal_threshold(y_true, y_pred_proba):
    """Найти оптимальный порог для классификации по F1-score."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    return optimal_threshold


def evaluate_model_improved(y_true, y_pred_proba, horizon_name: str = "24h"):
    """Улучшенная оценка модели с оптимальным порогом."""
    print(f"\n{'='*80}")
    print(f"ОЦЕНКА МОДЕЛИ (горизонт: {horizon_name})")
    print(f"{'='*80}")
    
    # Найти оптимальный порог
    optimal_threshold = find_optimal_threshold(y_true, y_pred_proba)
    print(f"\n📊 Оптимальный порог: {optimal_threshold:.4f}")
    
    # Предсказания с оптимальным порогом
    y_pred_binary = (y_pred_proba >= optimal_threshold).astype(int)
    
    # Метрики
    precision = precision_score(y_true, y_pred_binary, zero_division=0)
    recall = recall_score(y_true, y_pred_binary, zero_division=0)
    f1 = f1_score(y_true, y_pred_binary, zero_division=0)
    
    try:
        roc_auc = roc_auc_score(y_true, y_pred_proba)
    except:
        roc_auc = 0.0
    
    # Early Warning Rate
    positive_samples = y_true.sum()
    if positive_samples > 0:
        true_positives = ((y_pred_binary == 1) & (y_true == 1)).sum()
        ewr = true_positives / positive_samples
    else:
        ewr = 0.0
    
    # False Alarm Rate
    negative_samples = (y_true == 0).sum()
    if negative_samples > 0:
        false_positives = ((y_pred_binary == 1) & (y_true == 0)).sum()
        far = false_positives / negative_samples
    else:
        far = 0.0
    
    print(f"\n📊 Метрики (порог={optimal_threshold:.4f}):")
    print(f"   Precision:  {precision:.4f}")
    print(f"   Recall:     {recall:.4f}")
    print(f"   F1-Score:   {f1:.4f}")
    print(f"   ROC-AUC:    {roc_auc:.4f}")
    print(f"   EWR:        {ewr:.4f} ({ewr*100:.1f}%)")
    print(f"   FAR:        {far:.4f} ({far*100:.1f}%)")
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred_binary)
    print(f"\n📋 Confusion Matrix:")
    print(f"   True Negatives:  {cm[0,0]}")
    print(f"   False Positives: {cm[0,1]}")
    print(f"   False Negatives: {cm[1,0]}")
    print(f"   True Positives:  {cm[1,1]}")
    
    # Также покажем метрики с порогом 0.5 для сравнения
    y_pred_05 = (y_pred_proba >= 0.5).astype(int)
    precision_05 = precision_score(y_true, y_pred_05, zero_division=0)
    recall_05 = recall_score(y_true, y_pred_05, zero_division=0)
    f1_05 = f1_score(y_true, y_pred_05, zero_division=0)
    
    print(f"\n📊 Метрики (порог=0.5 для сравнения):")
    print(f"   Precision:  {precision_05:.4f}")
    print(f"   Recall:     {recall_05:.4f}")
    print(f"   F1-Score:   {f1_05:.4f}")
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'ewr': ewr,
        'far': far,
        'optimal_threshold': optimal_threshold,
    }


def train_xgboost_improved(X_train, y_train, X_val, y_val, horizon_name: str = "24h"):
    """Обучить XGBoost с улучшенными параметрами для несбалансированных данных."""
    if not XGBOOST_AVAILABLE:
        raise RuntimeError("XGBoost не установлен")
    
    print(f"\n{'='*80}")
    print(f"ОБУЧЕНИЕ XGBOOST МОДЕЛИ (горизонт: {horizon_name})")
    print(f"{'='*80}")
    
    # Для XGBoost используем последний элемент последовательности
    if len(X_train.shape) == 3:
        X_train_flat = X_train[:, -1, :]
        X_val_flat = X_val[:, -1, :]
    else:
        X_train_flat = X_train
        X_val_flat = X_val
    
    # Вычислить scale_pos_weight для балансировки классов
    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    scale_pos_weight = negative_count / positive_count if positive_count > 0 else 1.0
    
    print(f"\n📊 Балансировка классов:")
    print(f"   Отрицательных: {negative_count}")
    print(f"   Положительных: {positive_count}")
    print(f"   scale_pos_weight: {scale_pos_weight:.2f}")
    
    # Проверка GPU
    try:
        import torch
        use_gpu = torch.cuda.is_available()
    except:
        use_gpu = False
    
    model = xgb.XGBClassifier(
        n_estimators=1000,  # Больше деревьев
        learning_rate=0.01,  # Меньший learning rate
        max_depth=6,  # Меньшая глубина для регуляризации
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,  # Регуляризация
        gamma=0.1,  # Минимальный loss reduction
        random_state=42,
        tree_method="gpu_hist" if use_gpu else "hist",
        gpu_id=0 if use_gpu else None,
        early_stopping_rounds=50,
        eval_metric='logloss',
        scale_pos_weight=scale_pos_weight,  # Балансировка классов
        objective='binary:logistic',
    )
    
    print("\nОбучение...")
    model.fit(
        X_train_flat,
        y_train,
        eval_set=[(X_val_flat, y_val)],
        verbose=100,
    )
    
    # Сохранить модель
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, f"models/xgboost_model_{horizon_name}_improved.pkl")
    print(f"\n✅ Модель сохранена: models/xgboost_model_{horizon_name}_improved.pkl")
    
    return model


def prepare_sequences(X: np.ndarray, y: np.ndarray, sequence_length: int = 24):
    """Подготовить последовательности для LSTM/Transformer."""
    X_seq = []
    y_seq = []
    
    for i in range(sequence_length, len(X)):
        X_seq.append(X[i-sequence_length:i])
        y_seq.append(y[i])
    
    return np.array(X_seq), np.array(y_seq)


def main():
    """Основной pipeline обучения."""
    print("\n" + "🚀" * 40)
    print("УЛУЧШЕННОЕ ОБУЧЕНИЕ МОДЕЛИ ДЛЯ ПРОГНОЗИРОВАНИЯ АВАРИЙ")
    print("🚀" * 40)
    
    # Загрузить данные
    json_path = "data/accident_prediction/normalized_data.json"
    if not os.path.exists(json_path):
        print(f"\n❌ Файл {json_path} не найден!")
        return
    
    print(f"\n📂 Загрузка данных...")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    X = np.array(data['features'])
    y = np.array(data['targets'])
    target_names = data['target_names']
    
    print(f"✅ Загружено: {X.shape[0]} записей, {X.shape[1]} признаков")
    print(f"   Горизонты: {target_names}")
    
    results = {}
    
    # Обучить для каждого горизонта
    for target_idx, horizon_name in enumerate(target_names):
        print(f"\n{'='*80}")
        print(f"ГОРИЗОНТ: {horizon_name}")
        print(f"{'='*80}")
        
        y_target = y[:, target_idx]
        positive = y_target.sum()
        total = len(y_target)
        
        print(f"\n📊 Статистика класса:")
        print(f"   Положительных: {positive} ({positive/total*100:.2f}%)")
        print(f"   Отрицательных: {total-positive} ({(total-positive)/total*100:.2f}%)")
        
        if positive < 10:
            print("⚠️  Слишком мало положительных примеров, пропускаем...")
            continue
        
        # Разделить данные
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_target, test_size=0.2, random_state=42, stratify=y_target
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
        )
        
        # Подготовить последовательности
        sequence_length = 24
        X_train_seq, y_train_seq = prepare_sequences(X_train, y_train, sequence_length)
        X_val_seq, y_val_seq = prepare_sequences(X_val, y_val, sequence_length)
        X_test_seq, y_test_seq = prepare_sequences(X_test, y_test, sequence_length)
        
        print(f"\n📊 Разделение данных:")
        print(f"   Train: {len(X_train_seq)}")
        print(f"   Val:   {len(X_val_seq)}")
        print(f"   Test:  {len(X_test_seq)}")
        
        # Обучить модель
        horizon_short = horizon_name.replace('accident_in_next_', '').replace('h', 'h')
        
        try:
            model = train_xgboost_improved(
                X_train_seq, y_train_seq,
                X_val_seq, y_val_seq,
                horizon_name=horizon_short
            )
            
            # Оценка
            X_test_flat = X_test_seq[:, -1, :]
            y_pred_proba = model.predict_proba(X_test_flat)[:, 1]
            
            metrics = evaluate_model_improved(y_test_seq, y_pred_proba, horizon_short)
            results[f'xgboost_{horizon_short}'] = metrics
            
        except Exception as e:
            print(f"❌ Ошибка: {e}")
            import traceback
            traceback.print_exc()
    
    # Итоговый отчет
    print("\n" + "="*80)
    print("ИТОГОВЫЙ ОТЧЕТ")
    print("="*80)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}:")
        for metric_name, value in metrics.items():
            if isinstance(value, float):
                print(f"   {metric_name}: {value:.4f}")
    
    # Сохранить результаты (конвертируем numpy типы в Python типы)
    results_serializable = {}
    for key, value in results.items():
        results_serializable[key] = {k: float(v) if isinstance(v, (np.float32, np.float64)) else v 
                                      for k, v in value.items()}
    
    with open("models/training_results_improved.json", 'w') as f:
        json.dump(results_serializable, f, indent=2)
    
    print(f"\n✅ Результаты сохранены в models/training_results_improved.json")


if __name__ == "__main__":
    main()
