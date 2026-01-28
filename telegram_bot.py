"""
Telegram bot for heat consumption prediction.
Provides predictions based on user input (date, station, temperature).
"""
import os
import sys
import logging
from datetime import datetime
from typing import Optional


def _ensure_local_lib() -> None:
    """Add local .venv_lib to sys.path if present."""
    root = os.path.dirname(os.path.abspath(__file__))
    local_lib = os.path.join(root, ".venv_lib")
    if os.path.isdir(local_lib) and local_lib not in sys.path:
        sys.path.insert(0, local_lib)


_ensure_local_lib()

import numpy as np
import joblib

try:
    from telegram import Update
    from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
    from dotenv import load_dotenv
except ImportError as e:
    print(f"Error: {e}")
    print("Please install required packages: pip install python-telegram-bot python-dotenv")
    sys.exit(1)

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


if TORCH_AVAILABLE:
    class FeedForwardNN(nn.Module):
        """Same architecture as in train_model.py"""
        def __init__(self, input_dim: int, hidden_dims: list = [256, 128, 64, 32]):
            super().__init__()
            layers = []
            prev_dim = input_dim
            
            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.2))
                prev_dim = hidden_dim
            
            layers.append(nn.Linear(prev_dim, 1))
            self.network = nn.Sequential(*layers)
        
        def forward(self, x):
            return self.network(x).squeeze()
else:
    FeedForwardNN = None


class PredictionModel:
    """Wrapper for model inference."""
    
    def __init__(self, model_type: str = "auto"):
        """
        Initialize prediction model.
        
        Args:
            model_type: "pytorch", "xgboost", or "auto" (try both)
        """
        self.model_type = model_type
        self.model = None
        self.feature_scaler = None
        self.target_scaler = None
        self.feature_cols = None

        # Device is only relevant when PyTorch is available; otherwise keep None
        if TORCH_AVAILABLE:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = None
        
        self._load_model()
    
    def _load_model(self):
        """Load model and scalers from disk."""
        # Load scalers
        try:
            self.feature_scaler = joblib.load("models/feature_scaler.pkl")
            self.target_scaler = joblib.load("models/target_scaler.pkl")
            self.feature_cols = joblib.load("models/feature_cols.pkl")
            logger.info(f"Loaded scalers and {len(self.feature_cols)} feature columns")
        except Exception as e:
            raise RuntimeError(f"Failed to load scalers: {e}")
        
        # Try loading PyTorch model
        if self.model_type in ["pytorch", "auto"] and TORCH_AVAILABLE:
            try:
                input_dim = len(self.feature_cols)
                self.model = FeedForwardNN(input_dim=input_dim)
                self.model.load_state_dict(torch.load("models/pytorch_model_best.pth", map_location=self.device))
                self.model.to(self.device)
                self.model.eval()
                self.model_type = "pytorch"
                logger.info(f"Loaded PyTorch model on {self.device}")
                return
            except Exception as e:
                logger.warning(f"Failed to load PyTorch model: {e}")
        
        # Try loading XGBoost model
        if self.model_type in ["xgboost", "auto"] and XGBOOST_AVAILABLE:
            try:
                self.model = joblib.load("models/xgboost_model.pkl")
                self.model_type = "xgboost"
                logger.info("Loaded XGBoost model")
                return
            except Exception as e:
                logger.warning(f"Failed to load XGBoost model: {e}")
        
        raise RuntimeError("No model could be loaded")
    
    def predict(self, features: dict) -> float:
        """
        Make prediction based on input features.
        
        Args:
            features: Dictionary with feature values
        
        Returns:
            Predicted heat consumption (Q_Gcal)
        """
        # Convert features dict to array in correct order
        feature_vector = []
        for col in self.feature_cols:
            feature_vector.append(features.get(col, 0.0))
        
        X = np.array(feature_vector).reshape(1, -1)
        
        # Normalize
        X_scaled = self.feature_scaler.transform(X)
        
        # Predict
        if self.model_type == "pytorch":
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_scaled).to(self.device)
                y_pred_scaled = self.model(X_tensor).cpu().numpy()
        else:
            y_pred_scaled = self.model.predict(X_scaled)
        
        # Denormalize
        y_pred = self.target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1))[0, 0]
        
        return float(y_pred)


# Global model instance
prediction_model: Optional[PredictionModel] = None


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Send welcome message."""
    welcome_text = """
🔥 **Прогноз теплопотребления ТНС**

Этот бот предсказывает потребление тепла на основе ML-модели.

**Команды:**
/predict - Сделать прогноз
/help - Помощь
/stats - Информация о модели

**Пример прогноза:**
Отправьте данные в формате:
```
Станция: ТНС16
Дата: 2025-01-28 14:00
Температура подачи: 80
Температура обратки: 50
Расход подачи: 150
```
    """
    await update.message.reply_text(welcome_text, parse_mode="Markdown")


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Send help message."""
    help_text = """
📖 **Помощь**

**Формат ввода для прогноза:**
```
Станция: ТНС16 или ТНС30
Дата: ГГГГ-ММ-ДД ЧЧ:ММ
Температура подачи: [число]
Температура обратки: [число]
Расход подачи: [число]
Расход обратки: [число] (опционально)
```

**Пример:**
```
Станция: ТНС30
Дата: 2025-02-15 10:00
Температура подачи: 75
Температура обратки: 48
Расход подачи: 200
Расход обратки: 195
```

Бот автоматически вычислит остальные признаки и выдаст прогноз.
    """
    await update.message.reply_text(help_text, parse_mode="Markdown")


async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show model statistics."""
    if prediction_model is None:
        await update.message.reply_text("⚠️ Модель не загружена")
        return
    
    stats_text = f"""
📊 **Информация о модели**

**Тип модели:** {prediction_model.model_type.upper()}
**Устройство:** {prediction_model.device or 'CPU'}
**Количество признаков:** {len(prediction_model.feature_cols)}
**Метод нормализации:** StandardScaler

**Признаки включают:**
- Временные (час, день недели, месяц, год)
- Температуры подачи/обратки
- Расходы
- Лаговые значения (предыдущие часы)
- Скользящие средние (24ч, 7 дней)
    """
    await update.message.reply_text(stats_text, parse_mode="Markdown")


def parse_user_input(text: str) -> dict:
    """
    Parse user input text into features dictionary.
    """
    lines = [line.strip() for line in text.strip().split('\n') if line.strip()]
    data = {}
    
    for line in lines:
        if ':' in line:
            key, value = line.split(':', 1)
            key = key.strip().lower()
            value = value.strip()
            
            if 'станция' in key or 'station' in key:
                data['station'] = value
            elif 'дата' in key or 'date' in key:
                data['date'] = value
            elif 'температура подачи' in key or 't1' in key:
                data['T1_C'] = float(value)
            elif 'температура обратки' in key or 't2' in key:
                data['T2_C'] = float(value)
            elif 'расход подачи' in key or 'v1' in key:
                data['V1_m3'] = float(value)
            elif 'расход обратки' in key or 'v2' in key:
                data['V2_m3'] = float(value)
    
    return data


def build_features_from_input(data: dict) -> dict:
    """
    Build full feature vector from user input.
    Fills in derived and time-based features.
    """
    features = {}
    
    # Parse date
    try:
        dt = datetime.strptime(data['date'], "%Y-%m-%d %H:%M")
    except:
        try:
            dt = datetime.strptime(data['date'], "%Y-%m-%d")
        except:
            dt = datetime.now()
    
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
    
    # Direct features from input
    features['T1_C'] = data.get('T1_C', 80.0)
    features['T2_C'] = data.get('T2_C', 50.0)
    features['V1_m3'] = data.get('V1_m3', 150.0)
    features['V2_m3'] = data.get('V2_m3', features['V1_m3'] * 0.97)  # Assume 3% loss
    
    # Derived features
    features['delta_T'] = features['T1_C'] - features['T2_C']
    features['V_diff'] = features['V1_m3'] - features['V2_m3']
    features['V_avg'] = (features['V1_m3'] + features['V2_m3']) / 2
    
    # Station encoding
    station = data.get('station', 'ТНС16')
    features['station_encoded'] = 1 if 'ТНС30' in station or 'TNS30' in station else 0
    
    # Lag features (use current values as approximation - not ideal but works for demo)
    # In production, we'd fetch actual historical data
    for col in ['Q_Gcal', 'T1_C', 'T2_C', 'V1_m3']:
        base_value = features.get(col, 0.0)
        features[f'{col}_lag1'] = base_value * 1.02  # Approximate
        features[f'{col}_lag24'] = base_value * 1.05
        features[f'{col}_lag168'] = base_value * 1.03
    
    # Rolling statistics (approximate with current values)
    for window in [24, 168]:
        for col in ['Q_Gcal', 'T1_C', 'T2_C']:
            base_value = features.get(col, 0.0)
            features[f'{col}_rolling_mean_{window}h'] = base_value
            features[f'{col}_rolling_std_{window}h'] = base_value * 0.1
    
    # Q_Gcal lags approximation (since we don't know it yet)
    # Use rough estimate based on temperature difference
    q_estimate = features['delta_T'] * features['V_avg'] * 0.001  # Rough formula
    features['Q_Gcal_lag1'] = q_estimate
    features['Q_Gcal_lag24'] = q_estimate
    features['Q_Gcal_lag168'] = q_estimate
    features['Q_Gcal_rolling_mean_24h'] = q_estimate
    features['Q_Gcal_rolling_std_24h'] = q_estimate * 0.1
    features['Q_Gcal_rolling_mean_168h'] = q_estimate
    features['Q_Gcal_rolling_std_168h'] = q_estimate * 0.1
    
    return features


async def predict_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle prediction request."""
    await update.message.reply_text(
        "Отправьте данные для прогноза в формате:\n\n"
        "Станция: ТНС16\n"
        "Дата: 2025-01-28 14:00\n"
        "Температура подачи: 80\n"
        "Температура обратки: 50\n"
        "Расход подачи: 150"
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle user messages with prediction input."""
    if prediction_model is None:
        await update.message.reply_text("⚠️ Модель не загружена")
        return
    
    text = update.message.text
    
    try:
        # Parse input
        user_data = parse_user_input(text)
        
        if not user_data:
            await update.message.reply_text(
                "⚠️ Не удалось распознать данные.\n"
                "Используйте /help для примера формата."
            )
            return
        
        # Build features
        features = build_features_from_input(user_data)
        
        # Make prediction
        prediction = prediction_model.predict(features)
        
        # Format response
        station = user_data.get('station', 'ТНС16')
        date = user_data.get('date', 'сейчас')
        t1 = features['T1_C']
        t2 = features['T2_C']
        v1 = features['V1_m3']
        
        response = f"""
🔥 **Прогноз теплопотребления**

**Входные данные:**
• Станция: {station}
• Дата: {date}
• T подачи: {t1:.1f}°C
• T обратки: {t2:.1f}°C
• Расход: {v1:.1f} м³/ч

**Прогноз:**
✨ **Q = {prediction:.2f} Гкал**

_(Модель: {prediction_model.model_type.upper()})_
        """
        
        await update.message.reply_text(response, parse_mode="Markdown")
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        await update.message.reply_text(
            f"❌ Ошибка при прогнозе: {str(e)}\n\n"
            "Проверьте формат данных и попробуйте снова."
        )


def main():
    """Start the bot."""
    global prediction_model
    
    # Load model
    try:
        logger.info("Loading prediction model...")
        prediction_model = PredictionModel(model_type="auto")
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        print("\n❌ Не удалось загрузить модель!")
        print("Сначала запустите: python prepare_ml_data.py && python train_model.py")
        sys.exit(1)
    
    # Get bot token
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        print("\n❌ Токен бота не найден!")
        print("Создайте файл .env и добавьте: TELEGRAM_BOT_TOKEN=your_token_here")
        sys.exit(1)
    
    # Create application
    application = Application.builder().token(token).build()
    
    # Add handlers
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("stats", stats_command))
    application.add_handler(CommandHandler("predict", predict_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    # Start bot
    logger.info("Starting bot...")
    print("\n✅ Бот запущен!")
    print("Нажмите Ctrl+C для остановки\n")
    
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
