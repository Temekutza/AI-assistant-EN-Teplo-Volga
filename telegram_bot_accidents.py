"""
Telegram бот для прогнозирования аварий на трубах теплоснабжения.
Использует обученные XGBoost модели для предсказания аварий.
"""
import os
import sys
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict
import warnings
warnings.filterwarnings('ignore')


def _ensure_local_lib() -> None:
    """Add local .venv_lib to sys.path if present."""
    root = os.path.dirname(os.path.abspath(__file__))
    local_lib = os.path.join(root, ".venv_lib")
    if os.path.isdir(local_lib) and local_lib not in sys.path:
        sys.path.insert(0, local_lib)


_ensure_local_lib()

try:
    from telegram import Update, ReplyKeyboardMarkup, KeyboardButton
    from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
    from dotenv import load_dotenv
except ImportError as e:
    print(f"Error: {e}")
    print("Please install: pip install python-telegram-bot python-dotenv")
    sys.exit(1)

try:
    import numpy as np
    import pandas as pd
    import joblib
    from sklearn.preprocessing import StandardScaler
except ImportError as e:
    print(f"Error: {e}")
    sys.exit(1)

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not available")

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)


class AccidentPredictionModel:
    """Wrapper for accident prediction models."""
    
    def __init__(self):
        """Initialize prediction models."""
        self.models = {}
        self.scaler = None
        self.feature_cols = None
        self.horizons = ['24h', '168h', '720h', '2160h']
        
        self._load_models()
    
    def _load_models(self):
        """Load all trained models."""
        try:
            # Load scaler and feature columns
            self.scaler = joblib.load("data/accident_prediction/feature_scaler.pkl")
            self.feature_cols = joblib.load("data/accident_prediction/feature_cols.pkl")
            logger.info(f"Loaded scaler and {len(self.feature_cols)} feature columns")
        except Exception as e:
            raise RuntimeError(f"Failed to load scaler: {e}")
        
        # Load models for each horizon
        for horizon in self.horizons:
            model_path = f"models/xgboost_model_{horizon}_improved.pkl"
            if os.path.exists(model_path):
                try:
                    self.models[horizon] = joblib.load(model_path)
                    logger.info(f"Loaded model for {horizon}")
                except Exception as e:
                    logger.warning(f"Failed to load model for {horizon}: {e}")
        
        if not self.models:
            raise RuntimeError("No models could be loaded")
    
    def build_features_from_input(self, data: Dict) -> np.ndarray:
        """
        Build feature vector from user input.
        Creates features similar to training pipeline.
        """
        # Parse date
        try:
            dt = datetime.strptime(data['date'], "%Y-%m-%d %H:%M")
        except:
            try:
                dt = datetime.strptime(data['date'], "%Y-%m-%d")
            except:
                dt = datetime.now()
        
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
        features['is_winter'] = 1 if dt.month in [12, 1, 2] else 0
        
        # Cyclical encoding
        features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
        features['month_sin'] = np.sin(2 * np.pi * features['month'] / 12)
        features['month_cos'] = np.cos(2 * np.pi * features['month'] / 12)
        features['day_of_week_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
        features['day_of_week_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
        
        # Operational features
        features['T1_C'] = data.get('T1_C', 80.0)
        features['T2_C'] = data.get('T2_C', 50.0)
        features['P1_bar'] = data.get('P1_bar', 6.0)
        features['P2_bar'] = data.get('P2_bar', 3.5)
        features['V1_m3'] = data.get('V1_m3', 150.0)
        features['V2_m3'] = data.get('V2_m3', features['V1_m3'] * 0.97)
        features['Q_Gcal'] = data.get('Q_Gcal', 4.5)
        
        # Derived features
        features['delta_T'] = features['T1_C'] - features['T2_C']
        features['delta_P'] = features['P1_bar'] - features['P2_bar']
        features['V_diff'] = features['V1_m3'] - features['V2_m3']
        v1_safe = features['V1_m3'] if features['V1_m3'] != 0 else 1.0
        features['V_loss_percent'] = (features['V_diff'] / v1_safe * 100) if v1_safe != 0 else 0
        
        # Station encoding
        station = data.get('station', 'ТНС16')
        features['station_encoded'] = 1 if 'ТНС30' in station or 'TNS30' in station else 0
        
        # Technical features (approximate - use station averages)
        features['diameter_supply_mm'] = 200.0  # Average
        features['wall_thickness_supply_mm'] = 5.0  # Average
        
        # Lag features (approximate - use current values)
        for col in ['P1_bar', 'T1_C', 'delta_T', 'V1_m3']:
            base_value = features.get(col, 0.0)
            features[f'{col}_lag1h'] = base_value * 1.02
            features[f'{col}_lag24h'] = base_value * 1.05
            features[f'{col}_lag168h'] = base_value * 1.03
        
        # Rolling statistics (approximate)
        for window in [24, 168]:
            for col in ['P1_bar', 'T1_C', 'delta_T', 'V1_m3']:
                base_value = features.get(col, 0.0)
                features[f'{col}_rolling_mean_{window}h'] = base_value
                features[f'{col}_rolling_std_{window}h'] = base_value * 0.1
        
        # History of accidents (approximate - would need real data)
        features['accidents_last_30days'] = data.get('accidents_last_30days', 0)
        features['accidents_last_90days'] = data.get('accidents_last_90days', 0)
        features['accidents_last_180days'] = data.get('accidents_last_180days', 0)
        
        # Convert to array in correct order
        feature_vector = []
        for col in self.feature_cols:
            feature_vector.append(features.get(col, 0.0))
        
        return np.array(feature_vector).reshape(1, -1)
    
    def predict(self, features: Dict, horizon: str = '24h') -> Dict:
        """
        Make prediction for specified horizon.
        
        Returns:
            Dictionary with prediction results
        """
        if horizon not in self.models:
            raise ValueError(f"Model for horizon {horizon} not available")
        
        # Build features
        X = self.build_features_from_input(features)
        
        # Normalize
        X_scaled = self.scaler.transform(X)
        
        # For XGBoost, we need to use the last element if it's a sequence
        # But our models were trained on flat features (last timestep)
        X_flat = X_scaled  # Already flat
        
        # Predict
        model = self.models[horizon]
        y_pred_proba = model.predict_proba(X_flat)[:, 1][0]
        
        # Optimal thresholds (from training)
        thresholds = {
            '24h': 0.1234,
            '168h': 0.15,
            '720h': 0.27,
            '2160h': 0.34
        }
        
        threshold = thresholds.get(horizon, 0.5)
        y_pred_binary = 1 if y_pred_proba >= threshold else 0
        
        return {
            'probability': float(y_pred_proba),
            'prediction': y_pred_binary,
            'threshold': threshold,
            'horizon': horizon,
        }


# Global model instance
prediction_model: Optional[AccidentPredictionModel] = None


def get_main_keyboard() -> ReplyKeyboardMarkup:
    """Create main menu keyboard."""
    keyboard = [
        [KeyboardButton("📊 Сделать прогноз")],
        [KeyboardButton("ℹ️ Помощь"), KeyboardButton("📈 Статистика моделей")],
        [KeyboardButton("📝 Пример ввода"), KeyboardButton("🔄 Главное меню")]
    ]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Send welcome message."""
    welcome_text = """
🔧 **Прогнозирование аварий на трубах теплоснабжения**

Этот бот предсказывает вероятность аварий на основе ML-моделей.

**Используйте меню ниже для работы с ботом:**
📊 Сделать прогноз
ℹ️ Помощь
📈 Статистика моделей
📝 Пример ввода

**Быстрый старт:**
1. Нажмите "📊 Сделать прогноз"
2. Отправьте данные по трубе
3. Получите прогноз по всем горизонтам
    """
    await update.message.reply_text(
        welcome_text, 
        parse_mode="Markdown",
        reply_markup=get_main_keyboard()
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Send help message."""
    help_text = """
📖 **Помощь**

**Формат ввода для прогноза:**
```
Станция: ТНС16 или ТНС30
Дата: ГГГГ-ММ-ДД ЧЧ:ММ
Давление подачи: [число] бар
Давление обратки: [число] бар
Температура подачи: [число] °C
Температура обратки: [число] °C
Расход подачи: [число] м³/ч
Расход обратки: [число] м³/ч (опционально)
Аварии за 30 дней: [число] (опционально)
```

**Горизонты предсказания:**
- 24 часа (экстренный ремонт)
- 7 дней (плановый ремонт)
- 30 дней (капитальный ремонт)
- 90 дней (долгосрочное планирование)

**Пример:**
```
Станция: ТНС30
Дата: 2025-02-15 10:00
Давление подачи: 7.0
Давление обратки: 3.5
Температура подачи: 75
Температура обратки: 48
Расход подачи: 200
Аварии за 30 дней: 1
```
    """
    await update.message.reply_text(
        help_text, 
        parse_mode="Markdown",
        reply_markup=get_main_keyboard()
    )


async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show model statistics."""
    if prediction_model is None:
        await update.message.reply_text("⚠️ Модели не загружены")
        return
    
    stats_text = f"""
📊 **Информация о моделях**

**Доступные горизонты:**
{', '.join(prediction_model.horizons)}

**Количество признаков:** {len(prediction_model.feature_cols)}

**Модели:**
- XGBoost для каждого горизонта
- Обучены на данных за 2023-2025 годы
- 47 аварий, 59,482 операционных записей

**Метрики (24ч):**
- EWR: 70% (70% аварий предсказано)
- Recall: 70%
- Precision: 2%

**Метрики (7д):**
- EWR: 97% (97% аварий предсказано)
- Recall: 97%
- Precision: 12%
    """
    await update.message.reply_text(
        stats_text, 
        parse_mode="Markdown",
        reply_markup=get_main_keyboard()
    )


async def predict_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle prediction request."""
    await update.message.reply_text(
        "📊 **Готов к прогнозу!**\n\n"
        "Отправьте данные в формате:\n\n"
        "Станция: ТНС16\n"
        "Дата: 2025-01-28 14:00\n"
        "Давление подачи: 6.5\n"
        "Давление обратки: 3.5\n"
        "Температура подачи: 80\n"
        "Температура обратки: 50\n"
        "Расход подачи: 150\n\n"
        "Или нажмите '📝 Пример ввода' для копирования",
        parse_mode="Markdown",
        reply_markup=get_main_keyboard()
    )


async def example_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Send example input."""
    example_text = """
📝 **Пример ввода (скопируйте и измените):**

```
Станция: ТНС16
Дата: 2025-01-28 14:00
Давление подачи: 6.5
Давление обратки: 3.5
Температура подачи: 80
Температура обратки: 50
Расход подачи: 150
Аварии за 30 дней: 0
```

Просто скопируйте текст выше, измените значения и отправьте!
    """
    await update.message.reply_text(
        example_text,
        parse_mode="Markdown",
        reply_markup=get_main_keyboard()
    )


def parse_user_input(text: str) -> Dict:
    """Parse user input text into features dictionary."""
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
            elif 'давление подачи' in key or 'p1' in key:
                data['P1_bar'] = float(value.replace('бар', '').replace('bar', '').strip())
            elif 'давление обратки' in key or 'p2' in key:
                data['P2_bar'] = float(value.replace('бар', '').replace('bar', '').strip())
            elif 'температура подачи' in key or 't1' in key:
                data['T1_C'] = float(value.replace('°c', '').replace('c', '').strip())
            elif 'температура обратки' in key or 't2' in key:
                data['T2_C'] = float(value.replace('°c', '').replace('c', '').strip())
            elif 'расход подачи' in key or 'v1' in key:
                data['V1_m3'] = float(value.replace('м³', '').replace('м3', '').replace('/ч', '').strip())
            elif 'расход обратки' in key or 'v2' in key:
                data['V2_m3'] = float(value.replace('м³', '').replace('м3', '').replace('/ч', '').strip())
            elif 'аварии за 30 дней' in key or 'accidents' in key:
                data['accidents_last_30days'] = int(value)
            elif 'аварии за 90 дней' in key:
                data['accidents_last_90days'] = int(value)
            elif 'аварии за 180 дней' in key:
                data['accidents_last_180days'] = int(value)
    
    return data


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle user messages with prediction input."""
    if prediction_model is None:
        await update.message.reply_text("⚠️ Модели не загружены")
        return
    
    text = update.message.text
    
    # Handle menu buttons
    if text == "📊 Сделать прогноз":
        await predict_command(update, context)
        return
    elif text == "ℹ️ Помощь":
        await help_command(update, context)
        return
    elif text == "📈 Статистика моделей":
        await stats_command(update, context)
        return
    elif text == "📝 Пример ввода":
        await example_command(update, context)
        return
    elif text == "🔄 Главное меню":
        await start(update, context)
        return
    
    try:
        # Parse input
        user_data = parse_user_input(text)
        
        if not user_data or 'date' not in user_data:
            await update.message.reply_text(
                "⚠️ Не удалось распознать данные.\n"
                "Нажмите 'ℹ️ Помощь' или '📝 Пример ввода' для формата.",
                reply_markup=get_main_keyboard()
            )
            return
        
        # Make predictions for all horizons
        results = {}
        for horizon in prediction_model.horizons:
            try:
                result = prediction_model.predict(user_data, horizon=horizon)
                results[horizon] = result
            except Exception as e:
                logger.error(f"Prediction error for {horizon}: {e}")
                continue
        
        # Format response
        station = user_data.get('station', 'ТНС16')
        date = user_data.get('date', 'сейчас')
        p1 = user_data.get('P1_bar', 0)
        p2 = user_data.get('P2_bar', 0)
        t1 = user_data.get('T1_C', 0)
        t2 = user_data.get('T2_C', 0)
        
        # Calculate derived metrics
        delta_p = p1 - p2
        delta_t = t1 - t2
        
        response = f"""
🔧 **Прогноз аварий**

**Входные данные:**
• Станция: {station}
• Дата: {date}
• P подачи: {p1:.1f} бар
• P обратки: {p2:.1f} бар
• ΔP: {delta_p:.1f} бар
• T подачи: {t1:.1f}°C
• T обратки: {t2:.1f}°C
• ΔT: {delta_t:.1f}°C

**Прогнозы:**

"""
        
        horizon_names = {
            '24h': '24 часа',
            '168h': '7 дней',
            '720h': '30 дней',
            '2160h': '90 дней'
        }
        
        for horizon, result in results.items():
            prob = result['probability'] * 100
            pred = result['prediction']
            status = "🔴 ВЫСОКИЙ РИСК" if pred == 1 else "🟢 Низкий риск"
            
            response += f"**{horizon_names.get(horizon, horizon)}:**\n"
            response += f"• Вероятность: {prob:.1f}%\n"
            response += f"• {status}\n\n"
        
        # Recommendations
        if any(r['prediction'] == 1 for r in results.values()):
            response += "⚠️ **Рекомендации:**\n"
            if delta_p > 7:
                response += "• Критический перепад давления! Проверка в течение 2 часов\n"
            if delta_t < 10 or delta_t > 60:
                response += "• Аномальный температурный перепад\n"
            response += "• Усилить мониторинг (каждый час)\n"
            response += "• Отправить бригаду на проверку\n"
        
        await update.message.reply_text(
            response, 
            parse_mode="Markdown",
            reply_markup=get_main_keyboard()
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        await update.message.reply_text(
            f"❌ Ошибка при прогнозе: {str(e)}\n\n"
            "Проверьте формат данных и попробуйте снова.\n"
            "Нажмите '📝 Пример ввода' для правильного формата.",
            reply_markup=get_main_keyboard()
        )


def main():
    """Start the bot."""
    global prediction_model
    
    # Load models
    try:
        logger.info("Loading prediction models...")
        prediction_model = AccidentPredictionModel()
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        print("\n❌ Не удалось загрузить модели!")
        print("Сначала запустите: python3 prepare_accident_prediction_data.py")
        print("Затем: python3 train_accident_model_improved.py")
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
    application.add_handler(CommandHandler("example", example_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    # Start bot
    logger.info("Starting bot...")
    print("\n✅ Бот запущен!")
    print("Нажмите Ctrl+C для остановки\n")
    
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
