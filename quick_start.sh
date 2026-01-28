#!/bin/bash
# Quick start script - автоматический запуск всего пайплайна

set -e

echo "=========================================="
echo "🚀 Быстрый старт ML проекта ТНС"
echo "=========================================="

# Проверка Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 не найден!"
    exit 1
fi

echo ""
echo "[1/5] Установка зависимостей..."
if [ ! -d ".venv_lib" ]; then
    python3 -m pip install --target ./.venv_lib -r requirements.txt
else
    echo "✅ Библиотеки уже установлены"
fi

echo ""
echo "[2/5] Подготовка данных для ML..."
if [ ! -f "data/processed/X_train.npy" ]; then
    python3 prepare_ml_data.py
else
    echo "✅ Данные уже подготовлены"
fi

echo ""
echo "[3/5] Обучение модели..."
if [ ! -f "models/xgboost_model.pkl" ]; then
    python3 train_model.py
else
    echo "✅ Модель уже обучена"
fi

echo ""
echo "[4/5] Тестирование модели..."
python3 test_prediction.py

echo ""
echo "[5/5] Проверка конфигурации бота..."
if [ ! -f ".env" ]; then
    echo "⚠️  Файл .env не найден!"
    echo ""
    echo "Для запуска бота:"
    echo "  1. Создайте бота через @BotFather"
    echo "  2. Скопируйте токен"
    echo "  3. Выполните: cp .env.example .env"
    echo "  4. Отредактируйте .env и вставьте токен"
    echo "  5. Запустите: python3 telegram_bot.py"
else
    echo "✅ Файл .env найден"
    echo ""
    echo "Для запуска бота выполните:"
    echo "  python3 telegram_bot.py"
fi

echo ""
echo "=========================================="
echo "✅ Настройка завершена!"
echo "=========================================="
echo ""
echo "Доступные скрипты:"
echo "  • python3 analyze_tns.py      - базовый анализ"
echo "  • python3 prepare_ml_data.py  - подготовка данных"
echo "  • python3 train_model.py      - обучение модели"
echo "  • python3 test_prediction.py  - тест модели"
echo "  • python3 telegram_bot.py     - запуск бота"
echo ""
echo "Документация:"
echo "  • README.md          - полное описание"
echo "  • SETUP.md           - инструкция по запуску"
echo "  • PROJECT_SUMMARY.md - итоговая сводка"
echo ""
