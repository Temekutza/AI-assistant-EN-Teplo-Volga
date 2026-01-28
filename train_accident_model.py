"""
Обучение модели для прогнозирования аварий.
Оптимизировано для RTX 4070 Ti 12GB + Xeon E5-2666 v3 x 20.
Поддерживает LSTM, Transformer и XGBoost.
"""
import os
import sys
import json
import time
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


def _ensure_local_lib():
    root = os.path.dirname(os.path.abspath(__file__))
    local_lib = os.path.join(root, ".venv_lib")
    if os.path.isdir(local_lib) and local_lib not in sys.path:
        sys.path.insert(0, local_lib)


_ensure_local_lib()

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, classification_report, confusion_matrix
)
import joblib

# Проверка доступности библиотек
TORCH_AVAILABLE = False
XGBOOST_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
    print(f"✅ PyTorch {torch.__version__} доступен")
    if torch.cuda.is_available():
        print(f"✅ CUDA доступна: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
except ImportError:
    print("⚠️  PyTorch не установлен (LSTM будет пропущен)")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
    print(f"✅ XGBoost доступен")
except ImportError:
    print("⚠️  XGBoost не установлен")

# Определяем классы только если PyTorch доступен
if TORCH_AVAILABLE:
    class LSTMModel(nn.Module):
        """
        LSTM модель для прогнозирования аварий.
        Оптимизирована для RTX 4070 Ti 12GB.
        """
        def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.3):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            
            # LSTM слои
            self.lstm = nn.LSTM(
                input_dim, 
                hidden_dim, 
                num_layers, 
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=False  # Односторонний для скорости
            )
            
            # Полносвязные слои
            self.fc1 = nn.Linear(hidden_dim, 64)
            self.bn1 = nn.BatchNorm1d(64)
            self.dropout1 = nn.Dropout(dropout)
            
            self.fc2 = nn.Linear(64, 32)
            self.bn2 = nn.BatchNorm1d(32)
            self.dropout2 = nn.Dropout(dropout)
            
            self.fc_out = nn.Linear(32, 1)
            self.sigmoid = nn.Sigmoid()
        
        def forward(self, x):
            # x shape: (batch, seq_len, features)
            lstm_out, (h_n, c_n) = self.lstm(x)
            
            # Берем последний выход
            last_output = lstm_out[:, -1, :]
            
            # Полносвязные слои
            x = self.fc1(last_output)
            x = self.bn1(x)
            x = torch.relu(x)
            x = self.dropout1(x)
            
            x = self.fc2(x)
            x = self.bn2(x)
            x = torch.relu(x)
            x = self.dropout2(x)
            
            x = self.fc_out(x)
            return self.sigmoid(x)

    class TransformerModel(nn.Module):
        """
        Transformer модель для прогнозирования аварий.
        Использует encoder-only архитектуру.
        """
        def __init__(self, input_dim: int, d_model: int = 128, nhead: int = 8, 
                     num_layers: int = 3, dropout: float = 0.1):
            super().__init__()
            self.d_model = d_model
            
            # Input projection
            self.input_proj = nn.Linear(input_dim, d_model)
            
            # Positional encoding (learnable)
            self.pos_encoder = nn.Parameter(torch.randn(1000, d_model))
            
            # Transformer encoder
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            
            # Output layers
            self.fc1 = nn.Linear(d_model, 64)
            self.dropout1 = nn.Dropout(dropout)
            self.fc2 = nn.Linear(64, 32)
            self.dropout2 = nn.Dropout(dropout)
            self.fc_out = nn.Linear(32, 1)
            self.sigmoid = nn.Sigmoid()
        
        def forward(self, x):
            # x shape: (batch, seq_len, features)
            seq_len = x.size(1)
            
            # Project input
            x = self.input_proj(x)
            
            # Add positional encoding
            x = x + self.pos_encoder[:seq_len].unsqueeze(0)
            
            # Transformer
            x = self.transformer(x)
            
            # Global average pooling
            x = x.mean(dim=1)
            
            # Output layers
            x = self.fc1(x)
            x = torch.relu(x)
            x = self.dropout1(x)
            
            x = self.fc2(x)
            x = torch.relu(x)
            x = self.dropout2(x)
            
            x = self.fc_out(x)
            return self.sigmoid(x)


def load_normalized_data(json_path: str = "data/accident_prediction/normalized_data.json"):
    """Загрузить нормализованные данные из JSON."""
    print(f"\n📂 Загрузка данных из {json_path}...")
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    X = np.array(data['features'])
    y = np.array(data['targets'])
    feature_names = data['feature_names']
    target_names = data['target_names']
    metadata = data['metadata']
    
    print(f"✅ Загружено:")
    print(f"   Признаков: {X.shape[1]}")
    print(f"   Записей: {X.shape[0]}")
    print(f"   Целевых переменных: {len(target_names)}")
    print(f"   Горизонты: {target_names}")
    
    return X, y, feature_names, target_names, metadata


def prepare_sequences(X: np.ndarray, y: np.ndarray, sequence_length: int = 24):
    """
    Подготовить последовательности для LSTM/Transformer.
    Создает скользящее окно из последних N часов.
    """
    print(f"\n📊 Создание последовательностей (длина={sequence_length})...")
    
    X_seq = []
    y_seq = []
    
    for i in range(sequence_length, len(X)):
        X_seq.append(X[i-sequence_length:i])
        y_seq.append(y[i])
    
    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)
    
    print(f"✅ Создано {len(X_seq)} последовательностей")
    print(f"   Форма X: {X_seq.shape}")
    print(f"   Форма y: {y_seq.shape}")
    
    return X_seq, y_seq


def train_lstm_model(X_train, y_train, X_val, y_val, 
                     horizon_name: str = "24h",
                     device: str = "cuda",
                     epochs: int = 50,
                     batch_size: int = 256,
                     learning_rate: float = 0.001):
    """Обучить LSTM модель."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch не установлен")
    
    print(f"\n{'='*80}")
    print(f"ОБУЧЕНИЕ LSTM МОДЕЛИ (горизонт: {horizon_name})")
    print(f"{'='*80}")
    
    # Переместить на GPU
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")
    
    # Подготовить данные
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val).to(device)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Инициализировать модель
    input_dim = X_train.shape[2]
    model = LSTMModel(input_dim=input_dim, hidden_dim=128, num_layers=2).to(device)
    
    # Оптимизатор и функция потерь
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Обучение
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 10
    
    print("\nОбучение...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Валидация
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t).squeeze()
            val_loss = criterion(val_outputs, y_val_t).item()
        
        scheduler.step(val_loss)
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), f"models/lstm_model_{horizon_name}_best.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping на эпохе {epoch+1}")
                break
    
    # Загрузить лучшую модель
    model.load_state_dict(torch.load(f"models/lstm_model_{horizon_name}_best.pth"))
    return model


def train_xgboost_model(X_train, y_train, X_val, y_val, horizon_name: str = "24h"):
    """Обучить XGBoost модель (быстрая альтернатива)."""
    if not XGBOOST_AVAILABLE:
        raise RuntimeError("XGBoost не установлен")
    
    print(f"\n{'='*80}")
    print(f"ОБУЧЕНИЕ XGBOOST МОДЕЛИ (горизонт: {horizon_name})")
    print(f"{'='*80}")
    
    # Для XGBoost используем последний элемент последовательности
    if len(X_train.shape) == 3:
        X_train_flat = X_train[:, -1, :]  # Берем последний временной шаг
        X_val_flat = X_val[:, -1, :]
    else:
        X_train_flat = X_train
        X_val_flat = X_val
    
    # Проверка GPU
    use_gpu = TORCH_AVAILABLE and torch.cuda.is_available()
    
    model = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method="gpu_hist" if use_gpu else "hist",
        gpu_id=0 if use_gpu else None,
        early_stopping_rounds=30,
        eval_metric='logloss',
        scale_pos_weight=10,  # Для несбалансированных данных
    )
    
    print("Обучение...")
    model.fit(
        X_train_flat,
        y_train,
        eval_set=[(X_val_flat, y_val)],
        verbose=50,
    )
    
    joblib.dump(model, f"models/xgboost_model_{horizon_name}.pkl")
    return model


def evaluate_model(y_true, y_pred, y_pred_proba=None, horizon_name: str = "24h"):
    """Оценить модель."""
    print(f"\n{'='*80}")
    print(f"ОЦЕНКА МОДЕЛИ (горизонт: {horizon_name})")
    print(f"{'='*80}")
    
    # Бинаризация предсказаний
    y_pred_binary = (y_pred > 0.5).astype(int)
    
    # Метрики
    precision = precision_score(y_true, y_pred_binary, zero_division=0)
    recall = recall_score(y_true, y_pred_binary, zero_division=0)
    f1 = f1_score(y_true, y_pred_binary, zero_division=0)
    
    if y_pred_proba is not None:
        try:
            roc_auc = roc_auc_score(y_true, y_pred_proba)
        except:
            roc_auc = 0.0
    else:
        roc_auc = roc_auc_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.0
    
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
    
    print(f"\n📊 Метрики:")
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
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'ewr': ewr,
        'far': far,
    }


def main():
    """Основной pipeline обучения."""
    print("\n" + "🚀" * 40)
    print("ОБУЧЕНИЕ МОДЕЛИ ДЛЯ ПРОГНОЗИРОВАНИЯ АВАРИЙ")
    print("🚀" * 40)
    print(f"\n💻 Конфигурация:")
    print(f"   CPU: Intel Xeon E5-2666 v3 x 20")
    print(f"   RAM: 32 GB")
    if TORCH_AVAILABLE and torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Проверка данных
    json_path = "data/accident_prediction/normalized_data.json"
    if not os.path.exists(json_path):
        print(f"\n❌ Файл {json_path} не найден!")
        print("   Сначала запустите: python3 prepare_accident_prediction_data.py")
        return
    
    # Загрузить данные
    X, y, feature_names, target_names, metadata = load_normalized_data(json_path)
    
    # Создать директорию для моделей
    os.makedirs("models", exist_ok=True)
    
    # Обучить модель для каждого горизонта
    results = {}
    
    for target_idx, horizon_name in enumerate(target_names):
        print(f"\n{'='*80}")
        print(f"ГОРИЗОНТ ПРЕДСКАЗАНИЯ: {horizon_name}")
        print(f"{'='*80}")
        
        y_target = y[:, target_idx]
        
        # Статистика класса
        positive = y_target.sum()
        total = len(y_target)
        print(f"\n📊 Статистика класса:")
        print(f"   Положительных: {positive} ({positive/total*100:.2f}%)")
        print(f"   Отрицательных: {total-positive} ({(total-positive)/total*100:.2f}%)")
        
        if positive == 0:
            print("⚠️  Нет положительных примеров, пропускаем...")
            continue
        
        # Разделить на train/val/test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_target, test_size=0.2, random_state=42, stratify=y_target
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
        )
        
        print(f"\n📊 Разделение данных:")
        print(f"   Train: {len(X_train)}")
        print(f"   Val:   {len(X_val)}")
        print(f"   Test:  {len(X_test)}")
        
        # Подготовить последовательности для LSTM
        sequence_length = 24  # 24 часа истории
        X_train_seq, y_train_seq = prepare_sequences(X_train, y_train, sequence_length)
        X_val_seq, y_val_seq = prepare_sequences(X_val, y_val, sequence_length)
        X_test_seq, y_test_seq = prepare_sequences(X_test, y_test, sequence_length)
        
        # Обучить модели
        horizon_short = horizon_name.replace('accident_in_next_', '').replace('h', 'h')
        
        # XGBoost (быстро, хорошо работает)
        if XGBOOST_AVAILABLE:
            try:
                xgb_model = train_xgboost_model(
                    X_train_seq, y_train_seq, 
                    X_val_seq, y_val_seq,
                    horizon_name=horizon_short
                )
                
                # Оценка
                X_test_flat = X_test_seq[:, -1, :]
                y_pred_proba = xgb_model.predict_proba(X_test_flat)[:, 1]
                y_pred = y_pred_proba
                
                xgb_results = evaluate_model(y_test_seq, y_pred, y_pred_proba, horizon_short)
                results[f'xgboost_{horizon_short}'] = xgb_results
            except Exception as e:
                print(f"❌ Ошибка при обучении XGBoost: {e}")
        
        # LSTM (если есть GPU)
        if TORCH_AVAILABLE and torch.cuda.is_available():
            try:
                lstm_model = train_lstm_model(
                    X_train_seq, y_train_seq,
                    X_val_seq, y_val_seq,
                    horizon_name=horizon_short,
                    device="cuda",
                    epochs=50,
                    batch_size=256
                )
                
                # Оценка
                lstm_model.eval()
                with torch.no_grad():
                    X_test_t = torch.FloatTensor(X_test_seq).cuda()
                    y_pred = lstm_model(X_test_t).squeeze().cpu().numpy()
                
                lstm_results = evaluate_model(y_test_seq, y_pred, y_pred, horizon_short)
                results[f'lstm_{horizon_short}'] = lstm_results
            except Exception as e:
                print(f"❌ Ошибка при обучении LSTM: {e}")
                import traceback
                traceback.print_exc()
    
    # Итоговый отчет
    print("\n" + "="*80)
    print("ИТОГОВЫЙ ОТЧЕТ")
    print("="*80)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}:")
        for metric_name, value in metrics.items():
            print(f"   {metric_name}: {value:.4f}")
    
    # Сохранить результаты
    with open("models/training_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Результаты сохранены в models/training_results.json")


if __name__ == "__main__":
    main()
