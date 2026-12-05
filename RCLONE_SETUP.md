# Rclone Setup - Настройка для Google Drive

## Зачем нужен rclone?

Google Drive часто закрывает HTTP-соединения при прямой загрузке больших файлов, что делает систему нестабильной.

**Rclone решает эту проблему:**
- ✅ Автоматический resume при разрыве соединения
- ✅ Built-in retries с экспоненциальной задержкой
- ✅ Chunked download (64MB чанки)
- ✅ Rate limiting
- ✅ 100% стабильность для больших файлов
- ✅ Поддержка всех облачных провайдеров

---

## Установка rclone

### macOS
```bash
# Через Homebrew (рекомендуется)
brew install rclone

# Или через curl
curl https://rclone.org/install.sh | sudo bash
```

### Linux (Ubuntu/Debian)
```bash
sudo apt update
sudo apt install rclone

# Или последняя версия через curl
curl https://rclone.org/install.sh | sudo bash
```

### Docker (для продакшена)
```dockerfile
# В Dockerfile добавить:
RUN curl https://rclone.org/install.sh | bash
```

### Проверка установки
```bash
rclone version

# Должно вывести:
# rclone v1.65.0
# ...
```

---

## Настройка Google Drive Remote

### 1. Запустить интерактивную настройку
```bash
rclone config
```

### 2. Создать новый remote
```
n) New remote
name> gdrive
```

### 3. Выбрать Google Drive
```
Storage> 18  # или номер Google Drive в списке
```

### 4. Оставить client_id и client_secret пустыми
```
client_id> [Enter]
client_secret> [Enter]
```

### 5. Права доступа - Full access
```
scope> 1  # Full access to all files
```

### 6. Root folder - оставить пустым
```
root_folder_id> [Enter]
```

### 7. Service Account - No
```
service_account_file> [Enter]
```

### 8. Auto config
```
# На локальной машине:
y) Yes  # Откроется браузер для авторизации

# На сервере без GUI:
n) No
# Скопировать ссылку, открыть на локальной машине
# Вставить полученный код обратно
```

### 9. Team Drive - No
```
team_drive> [Enter]
```

### 10. Подтвердить конфигурацию
```
y) Yes this is OK
q) Quit config
```

### Проверка
```bash
rclone listremotes

# Должно вывести:
# gdrive:
```

---

## Тестирование

### Список файлов на Google Drive
```bash
rclone ls gdrive:
```

### Скачать тестовый файл
```bash
# Создать тестовый файл на Google Drive
# Получить file_id из URL: https://drive.google.com/file/d/FILE_ID/view

rclone copy gdrive:{FILE_ID} ./test/ --progress
```

### Проверка интеграции с приложением
```bash
# Запустить воркер и веб (см. README), затем на сайте:
# «Новая задача» → вкладка «Ссылка» → вставить Google Drive ссылку.

# В логе задачи (data/logs/<job>.log) должно быть:
# INFO - URL is Google Drive -> rclone
# INFO - rclone health check passed: v1.65.0, remote: gdrive
# INFO - Starting rclone download: FILE_ID
# INFO - rclone download completed
```

---

## Продакшен настройка

### Для Amvera / Docker

**1. Добавить rclone в Dockerfile**
```dockerfile
FROM python:3.10-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    tesseract-ocr \
    tesseract-ocr-rus \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install rclone
RUN curl https://rclone.org/install.sh | bash

# Copy application
COPY . /app
WORKDIR /app

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy rclone config (see below)
COPY rclone.conf /root/.config/rclone/rclone.conf

CMD ["uvicorn", "web.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

**2. Экспортировать rclone config**
```bash
# На локальной машине после настройки
rclone config show > rclone.conf

# Проверить содержимое
cat rclone.conf

# Должно быть примерно так:
# [gdrive]
# type = drive
# scope = drive
# token = {"access_token":"ya29.a0...","token_type":"Bearer",...}
```

**3. Добавить rclone.conf в .gitignore**
```bash
echo "rclone.conf" >> .gitignore
```

**4. В продакшене - через переменные окружения**
```bash
# Установить конфиг через environment variable
export RCLONE_CONFIG=$(cat rclone.conf)

# Или через Kubernetes Secret / Docker Compose secret
```

**5. Docker Compose с secrets**
```yaml
# docker-compose.yml
services:
  bot:
    build: .
    secrets:
      - rclone_config
    environment:
      - RCLONE_CONFIG_FILE=/run/secrets/rclone_config

secrets:
  rclone_config:
    file: ./rclone.conf
```

---

## Конфигурация rclone в коде

### Параметры по умолчанию (utils/rclone_downloader.py)
```python
RCLONE_RETRIES = 10               # Количество повторных попыток
RCLONE_LOW_LEVEL_RETRIES = 10     # Низкоуровневые повторы
RCLONE_TIMEOUT = "300s"           # Таймаут на операцию (5 минут)
RCLONE_TRANSFERS = 1              # Одновременные трансферы
RCLONE_CHECKERS = 1               # Одновременные проверки
--drive-chunk-size = "64M"        # Размер чанка (64 МБ)
```

### Изменение параметров
Отредактируйте константы в `utils/rclone_downloader.py`:

```python
# Для очень больших файлов (>5GB)
RCLONE_RETRIES = 20
RCLONE_TIMEOUT = "600s"  # 10 минут

# Для быстрого интернета
--drive-chunk-size = "128M"  # 128 MB чанки
```

---

## Troubleshooting

### Ошибка: "rclone не установлен"
```bash
# Проверить PATH
which rclone

# Если не найден - переустановить
curl https://rclone.org/install.sh | sudo bash

# Проверить версию
rclone version
```

### Ошибка: "Google Drive remote не настроен"
```bash
# Проверить список remotes
rclone listremotes

# Если пусто - настроить заново
rclone config
```

### Ошибка: "Failed to copy: couldn't find file"
```bash
# Проверить file_id
# URL: https://drive.google.com/file/d/FILE_ID/view
# Убедиться что файл публичный или доступен для аккаунта

# Тест доступа
rclone lsf gdrive:{FILE_ID}
```

### Ошибка: "token expired"
```bash
# Обновить токен
rclone config reconnect gdrive:

# Или удалить и создать заново
rclone config delete gdrive
rclone config  # Создать снова
```

### Медленная загрузка
```bash
# Увеличить chunk size
rclone copy ... --drive-chunk-size 128M

# Увеличить transfers (осторожно!)
rclone copy ... --transfers 2
```

### Логи rclone для отладки
```bash
# В коде логи уже настроены, но для ручной проверки:
rclone copy gdrive:{FILE_ID} ./test/ --progress --verbose

# Детальные логи
rclone copy ... --log-level DEBUG --log-file rclone.log
```

---

## Мониторинг

### Проверка здоровья rclone
```bash
# В Python
python3 << EOF
import asyncio
from utils.rclone_downloader import check_rclone_health

async def check():
    health = await check_rclone_health()
    print(f"Status: {health['status']}")
    print(f"Version: {health['version']}")
    print(f"Remote: {health['remote_name']}")

asyncio.run(check())
EOF
```

### Команды для администратора
```bash
# Список всех remotes
rclone listremotes

# Информация о remote
rclone config show gdrive

# Тест соединения
rclone lsd gdrive:

# Статистика использования
rclone about gdrive:
```

---

## Альтернативные облачные провайдеры

Rclone поддерживает множество провайдеров:

### Dropbox
```bash
rclone config
# Storage> Dropbox
# Имя: dropbox
```

### Yandex Disk
```bash
rclone config
# Storage> Yandex Disk
# Имя: yadisk
```

### OneDrive
```bash
rclone config
# Storage> Microsoft OneDrive
# Имя: onedrive
```

В коде бот автоматически определит Google Drive URL и использует rclone.
Для других провайдеров используется HTTP fallback.

---

## Безопасность

### Защита токена доступа
```bash
# rclone.conf содержит OAuth токены!
# НЕ коммитить в git
# НЕ делиться публично

# Проверить .gitignore
grep rclone.conf .gitignore
```

### Ограничение доступа
```bash
# При настройке выбрать минимальные права
# scope> 2  # Read-only access
# Если нужна только загрузка
```

### Rotation токенов
```bash
# Токены истекают автоматически
# rclone обновит токен при необходимости
# Периодически (раз в месяц) пересоздавать remote
```

---

## Преимущества rclone vs HTTP

| Параметр | HTTP | rclone |
|----------|------|--------|
| Resume при обрыве | ❌ | ✅ |
| Retries | ❌ | ✅ (10+) |
| Chunked download | ❌ | ✅ (64MB) |
| Rate limiting | ❌ | ✅ |
| Connection close | ❌ Падает | ✅ Resume |
| Большие файлы (>1GB) | ⚠️ Нестабильно | ✅ Стабильно |
| Скорость | Зависит | Оптимизирована |
| Логи | Минимальные | Подробные |

---

## Следующие шаги

1. ✅ Установить rclone
2. ✅ Настроить gdrive remote
3. ✅ Протестировать загрузку
4. ✅ Запустить бота с rclone
5. ✅ Проверить логи
6. ✅ Добавить rclone.conf в продакшен

---

## Ссылки

- **Официальный сайт:** https://rclone.org/
- **Документация:** https://rclone.org/docs/
- **Google Drive setup:** https://rclone.org/drive/
- **GitHub:** https://github.com/rclone/rclone

---

## Вопросы?

См. также:
- `README.md` - Основная документация проекта
- `RACE_CONDITION_FIX.md` - Race condition защита
- `bot.py` - Интеграция rclone в коде
