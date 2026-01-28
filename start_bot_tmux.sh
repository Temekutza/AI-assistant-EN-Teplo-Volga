#!/bin/bash
# Скрипт для запуска Telegram бота в tmux сессии

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOT_SCRIPT="$SCRIPT_DIR/telegram_bot_accidents.py"
SESSION_NAME="telegram_bot_accidents"

# Проверка наличия tmux
if ! command -v tmux &> /dev/null; then
    echo "❌ tmux не установлен!"
    echo "Установите: sudo apt install tmux"
    exit 1
fi

# Проверка наличия скрипта бота
if [ ! -f "$BOT_SCRIPT" ]; then
    echo "❌ Файл бота не найден: $BOT_SCRIPT"
    exit 1
fi

# Проверка наличия .env
if [ ! -f "$SCRIPT_DIR/.env" ]; then
    echo "❌ Файл .env не найден!"
    echo "Создайте .env с TELEGRAM_BOT_TOKEN=your_token"
    exit 1
fi

# Проверка, не запущен ли уже бот
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "⚠️  Сессия $SESSION_NAME уже существует!"
    echo "Используйте: tmux attach -t $SESSION_NAME"
    echo "Или остановите: tmux kill-session -t $SESSION_NAME"
    exit 1
fi

# Создать новую tmux сессию и запустить бота
echo "🚀 Запуск бота в tmux сессии '$SESSION_NAME'..."
cd "$SCRIPT_DIR"

tmux new-session -d -s "$SESSION_NAME" -c "$SCRIPT_DIR" \
    "python3 telegram_bot_accidents.py"

# Подождать немного для проверки запуска
sleep 2

# Проверить, что сессия запущена
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "✅ Бот запущен в tmux сессии!"
    echo ""
    echo "📋 Управление сессией:"
    echo "   Подключиться:  tmux attach -t $SESSION_NAME"
    echo "   Отключиться:   Ctrl+B, затем D"
    echo "   Остановить:    tmux kill-session -t $SESSION_NAME"
    echo "   Просмотр логов: tmux attach -t $SESSION_NAME"
    echo ""
    echo "💡 Совет: Используйте 'tmux attach -t $SESSION_NAME' для просмотра логов"
else
    echo "❌ Не удалось запустить сессию"
    exit 1
fi
