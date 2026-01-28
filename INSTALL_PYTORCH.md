# 🔧 Установка PyTorch с CUDA для RTX 4070 Ti

## Ваше железо
- **GPU**: NVIDIA RTX 4070 Ti 12GB
- **CUDA Compute Capability**: 8.9 (Ada Lovelace)
- **Поддерживаемая CUDA**: 12.x

## Быстрая установка

### Вариант 1: CUDA 12.4 (рекомендуется)

```bash
cd "/home/medj/projects/hacks/Эн+ Тепло Волга"
python3 -m pip install --target ./.venv_lib torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Вариант 2: CUDA 11.8 (если 12.4 не работает)

```bash
python3 -m pip install --target ./.venv_lib torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Вариант 3: CPU only (если нет CUDA драйверов)

```bash
python3 -m pip install --target ./.venv_lib torch torchvision torchaudio
```

## Проверка установки

```bash
python3 -c "
import sys
sys.path.insert(0, '.venv_lib')
import torch
print('PyTorch версия:', torch.__version__)
print('CUDA доступна:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('VRAM:', torch.cuda.get_device_properties(0).total_memory / 1024**3, 'GB')
"
```

## Размер установки

- PyTorch с CUDA: ~3-4 GB
- Установка займет: 5-10 минут (зависит от скорости интернета)

## После установки

Запустите обучение:
```bash
python3 train_accident_model.py
```

Скрипт автоматически:
- Использует GPU если доступен
- Fallback на CPU если GPU нет
- Обучает XGBoost (работает на CPU/GPU)
- Обучает LSTM (требует PyTorch)

## Troubleshooting

### Ошибка: "CUDA out of memory"
- Уменьшите `batch_size` в `train_accident_model.py` (строка с `batch_size=256` → `batch_size=128`)

### Ошибка: "CUDA driver version is insufficient"
- Обновите драйверы NVIDIA:
  ```bash
  sudo apt update
  sudo apt install nvidia-driver-535  # или новее
  ```

### Ошибка: "No CUDA-capable device is detected"
- Проверьте драйверы: `nvidia-smi`
- Если нет вывода - установите драйверы NVIDIA
