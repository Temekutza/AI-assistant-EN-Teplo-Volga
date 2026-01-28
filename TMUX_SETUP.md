# 🖥️ Запуск бота через tmux

## Установка tmux

```bash
sudo apt update
sudo apt install tmux
```

## Быстрый запуск

### Вариант 1: Использовать готовый скрипт

```bash
cd "/home/medj/projects/hacks/Эн+ Тепло Волга"
./start_bot_tmux.sh
```

### Вариант 2: Ручной запуск в tmux

```bash
cd "/home/medj/projects/hacks/Эн+ Тепло Волга"

# Создать новую сессию
tmux new-session -d -s telegram_bot_accidents

# Запустить бота в сессии
tmux send-keys -t telegram_bot_accidents "python3 telegram_bot_accidents.py" Enter
```

## Управление tmux сессией

### Подключиться к сессии (просмотр логов)
```bash
tmux attach -t telegram_bot_accidents
```

### Отключиться от сессии (не останавливая бота)
Нажмите: `Ctrl+B`, затем `D`

### Остановить бота
```bash
tmux kill-session -t telegram_bot_accidents
```

### Проверить статус
```bash
tmux list-sessions
```

### Просмотр логов без подключения
```bash
tmux capture-pane -t telegram_bot_accidents -p
```

## Полезные команды tmux

| Действие | Команда |
|----------|---------|
| Создать сессию | `tmux new -s имя` |
| Подключиться | `tmux attach -t имя` |
| Отключиться | `Ctrl+B`, затем `D` |
| Остановить | `tmux kill-session -t имя` |
| Список сессий | `tmux ls` |
| Переименовать окно | `Ctrl+B`, затем `,` |

## Автозапуск при перезагрузке

### Создать systemd service (рекомендуется)

Создайте файл `/etc/systemd/system/telegram-bot-accidents.service`:

```ini
[Unit]
Description=Telegram Bot for Accident Prediction
After=network.target

[Service]
Type=simple
User=medj
WorkingDirectory=/home/medj/projects/hacks/Эн+ Тепло Волга
ExecStart=/usr/bin/python3 /home/medj/projects/hacks/Эн+ Тепло Волга/telegram_bot_accidents.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Затем:
```bash
sudo systemctl daemon-reload
sudo systemctl enable telegram-bot-accidents
sudo systemctl start telegram-bot-accidents
sudo systemctl status telegram-bot-accidents
```

### Или добавить в crontab (@reboot)

```bash
crontab -e
```

Добавить строку:
```
@reboot cd /home/medj/projects/hacks/Эн+\ Тепло\ Волга && /usr/bin/tmux new-session -d -s telegram_bot_accidents "python3 telegram_bot_accidents.py"
```

## Проверка работы бота

### 1. Проверить, что сессия запущена
```bash
tmux ls
```

Должно показать:
```
telegram_bot_accidents: 1 windows (created ...)
```

### 2. Подключиться и посмотреть логи
```bash
tmux attach -t telegram_bot_accidents
```

Вы должны увидеть:
```
✅ Бот запущен!
Нажмите Ctrl+C для остановки
```

### 3. Протестировать в Telegram
Откройте `@test271828_bot` и отправьте `/start`

## Troubleshooting

### Бот не отвечает
1. Проверить сессию: `tmux ls`
2. Подключиться: `tmux attach -t telegram_bot_accidents`
3. Проверить ошибки в логах

### Сессия не создается
1. Проверить, не запущен ли уже: `tmux ls`
2. Убить старую сессию: `tmux kill-session -t telegram_bot_accidents`
3. Запустить заново

### Ошибка "Models not loaded"
1. Проверить наличие файлов:
   ```bash
   ls -lh models/xgboost_model_*_improved.pkl
   ls -lh data/accident_prediction/feature_scaler.pkl
   ```
2. Если файлов нет - запустить подготовку данных:
   ```bash
   python3 prepare_accident_prediction_data.py
   python3 train_accident_model_improved.py
   ```
