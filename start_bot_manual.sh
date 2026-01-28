#!/bin/bash
# Альтернативный способ запуска бота (без tmux, через nohup)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOT_SCRIPT="$SCRIPT_DIR/telegram_bot_accidents.py"
LOG_FILE="$SCRIPT_DIR/bot.log"
PID_FILE="$SCRIPT_DIR/bot.pid"

cd "$SCRIPT_DIR"

# Проверить, не запущен ли уже
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE")
    if ps -p "$OLD_PID" > /dev/null 2>&1; then
        echo "⚠️  Бот уже запущен (PID: $OLD_PID)"
        echo "Остановите: kill $OLD_PID"
        exit 1
    fi
fi

# Запустить бота в фоне
echo "🚀 Запуск бота в фоне..."
nohup python3 "$BOT_SCRIPT" > "$LOG_FILE" 2>&1 &
BOT_PID=$!

# Сохранить PID
echo $BOT_PID > "$PID_FILE"

# Подождать немного
sleep 2

# Проверить, что процесс запущен
if ps -p "$BOT_PID" > /dev/null 2>&1; then
    echo "✅ Бот запущен (PID: $BOT_PID)"
    echo "📋 Логи: tail -f $LOG_FILE"
    echo "🛑 Остановить: kill $BOT_PID"
else
    echo "❌ Бот не запустился. Проверьте логи:"
    echo "   tail -20 $LOG_FILE"
    exit 1
fi
