# AvtoDrom Smart - установка на Windows (ноутбук с видеокартой NVIDIA).
#
# Проще всего: двойной щелчок по setup_windows.bat в папке проекта.
# Или в PowerShell из папки проекта:
#   powershell -ExecutionPolicy Bypass -File setup_windows.ps1
#
# Что делает (можно запускать повторно - готовое пропускается):
#   1) проверяет, что установлены Python, Git, ffmpeg, драйвер NVIDIA, Memurai, PostgreSQL;
#   2) создаёт окружение venv и ставит torch с поддержкой CUDA, затем остальные пакеты;
#   3) создаёт .env: настройки для видеокарты, подключение к базе, вход на сайт;
#   4) создаёт базу avtodrom, если её нет;
#   5) скачивает модели (YOLO и распознавание текста) и проверяет, что всё работает.

# 'Continue', not 'Stop': in Windows PowerShell 5.1 'Stop' turns any stderr line
# of a native program (py, pip, psql) into a fatal error. Exit codes are checked instead.
$ErrorActionPreference = 'Continue'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
Set-Location -Path $PSScriptRoot

$TorchVersion = '2.9.1'
$TorchvisionVersion = '0.24.1'
$CudaIndex = 'https://download.pytorch.org/whl/cu128'
$DbName = 'avtodrom'
$problems = New-Object System.Collections.ArrayList

function Step($text) { Write-Host ''; Write-Host "=== $text ===" -ForegroundColor Cyan }
function Ok($text)   { Write-Host "  [OK] $text" -ForegroundColor Green }
function Warn($text) { Write-Host "  [!]  $text" -ForegroundColor Yellow; [void]$problems.Add($text) }
function Bad($text)  { Write-Host "  [X]  $text" -ForegroundColor Red }

function Test-Port([int]$Port) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
        if (-not $iar.AsyncWaitHandle.WaitOne(1500)) { return $false }
        $client.EndConnect($iar)
        return $true
    } catch { return $false } finally { $client.Close() }
}

function Read-Plain([string]$Prompt) {
    # Password input without echo; returns plain text for writing into .env.
    $secure = Read-Host -Prompt $Prompt -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
}

# ---- .env helpers (UTF-8 without BOM: python-dotenv would choke on a BOM) ----
$EnvPath = Join-Path $PSScriptRoot '.env'
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false

function Get-EnvValue([string]$Key) {
    if (-not (Test-Path $EnvPath)) { return $null }
    foreach ($line in [IO.File]::ReadAllLines($EnvPath, [Text.Encoding]::UTF8)) {
        if ($line -match "^\s*$([regex]::Escape($Key))\s*=(.*)$") {
            return (($Matches[1] -replace '\s+#.*$', '').Trim().Trim('"'))
        }
    }
    return $null
}

function Set-EnvValue([string]$Key, [string]$Value) {
    $lines = New-Object System.Collections.Generic.List[string]
    if (Test-Path $EnvPath) { $lines.AddRange([IO.File]::ReadAllLines($EnvPath, [Text.Encoding]::UTF8)) }
    $done = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match "^\s*$([regex]::Escape($Key))\s*=") {
            if (-not $done) { $lines[$i] = "$Key=$Value"; $done = $true } else { $lines[$i] = "# $($lines[$i])" }
        }
    }
    if (-not $done) { $lines.Add("$Key=$Value") }
    [IO.File]::WriteAllLines($EnvPath, $lines, $Utf8NoBom)
}

# =========================================================================== #
Step '1/5  Проверка установленных программ'

$PyVer = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($v in @('3.13', '3.12')) {
        & py "-$v" -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) { $PyVer = $v; break }
    }
}
if ($PyVer) { Ok "Python $PyVer" } else {
    Bad 'Python 3.13 не найден. Установите: winget install Python.Python.3.13  (или с python.org, 64-bit), затем запустите этот скрипт снова.'
    exit 1
}

if (Get-Command git -ErrorAction SilentlyContinue) { Ok 'Git' } else { Warn 'Git не найден (нужен для обновлений: git pull). Установите: winget install Git.Git' }
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) { Ok 'ffmpeg' } else { Warn 'ffmpeg не найден - склейка записей из нескольких частей работать не будет. Установите: winget install Gyan.FFmpeg и откройте новое окно.' }

$HasGpu = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $gpu = (& nvidia-smi '--query-gpu=name,driver_version' '--format=csv,noheader' 2>$null | Select-Object -First 1)
    if ($gpu) { $HasGpu = $true; Ok "Видеокарта: $gpu" }
}
if (-not $HasGpu) { Warn 'Видеокарта NVIDIA не найдена (нет nvidia-smi). Установите свежий драйвер NVIDIA - без него обработка пойдёт на процессоре, в разы медленнее.' }

if (Test-Port 6379) { Ok 'Memurai / Redis отвечает (порт 6379)' } else { Warn 'Memurai (Redis) не отвечает на порту 6379. Установите Memurai Developer с memurai.com - без него задачи не попадут в обработку.' }
$PgUp = Test-Port 5432
if ($PgUp) { Ok 'PostgreSQL отвечает (порт 5432)' } else { Warn 'PostgreSQL не отвечает на порту 5432. Установите его с postgresql.org (запомните пароль пользователя postgres).' }

# =========================================================================== #
Step '2/5  Окружение Python и пакеты'

$Py = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) {
    & py "-$PyVer" -m venv venv
    if ($LASTEXITCODE -ne 0) { Bad 'Не удалось создать venv'; exit 1 }
    Ok 'Создано окружение venv'
} else { Ok 'Окружение venv уже есть' }

& $Py -m pip install --upgrade pip --quiet
# torch FIRST: requirements.lock.txt was frozen on a Mac, its torch line would
# pull the CPU-only build from PyPI. "torch==2.9.1" in the lock file is then
# already satisfied by the CUDA build (2.9.1+cu128) and is left alone.
$haveCuda = (& $Py -c "import torch; print(torch.cuda.is_available())" 2>$null)
if ($HasGpu -and $haveCuda -ne 'True') {
    Write-Host '  Ставлю torch с поддержкой CUDA (около 3 ГБ, несколько минут)...'
    & $Py -m pip install "torch==$TorchVersion" "torchvision==$TorchvisionVersion" --index-url $CudaIndex
    if ($LASTEXITCODE -ne 0) { Bad 'Не удалось установить torch с CUDA'; exit 1 }
} elseif ($haveCuda -eq 'True') { Ok 'torch с CUDA уже установлен' }

Write-Host '  Ставлю остальные пакеты (requirements.lock.txt)...'
& $Py -m pip install -r requirements.lock.txt
if ($LASTEXITCODE -ne 0) {
    Warn 'Точные версии из requirements.lock.txt не встали - ставлю по requirements.txt (свежие версии).'
    & $Py -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Bad 'Не удалось установить пакеты - пришлите текст ошибки выше.'; exit 1 }
}
Ok 'Пакеты установлены'

# =========================================================================== #
Step '3/5  Настройки (.env)'

if (-not (Test-Path $EnvPath)) {
    Copy-Item '.env.example' $EnvPath
    # Copy-Item keeps the encoding; rewrite once as UTF-8 without BOM to be safe.
    [IO.File]::WriteAllLines($EnvPath, [IO.File]::ReadAllLines($EnvPath, [Text.Encoding]::UTF8), $Utf8NoBom)
    Ok 'Создан .env из .env.example'
} else { Ok '.env уже есть - меняю только нужные строки' }

# Settings for the NVIDIA laptop (.env.predator.example), DEVICE adjusted to the hardware.
foreach ($line in [IO.File]::ReadAllLines((Join-Path $PSScriptRoot '.env.predator.example'), [Text.Encoding]::UTF8)) {
    if ($line -match '^\s*([A-Z_]+)\s*=\s*([^#]*?)\s*(#.*)?$') {
        $k = $Matches[1]; $v = $Matches[2]
        if (-not $HasGpu -and ($k -eq 'DEVICE' -or $k -eq 'OCR_USE_GPU' -or $k -eq 'YOLO_HALF')) {
            $v = @{ 'DEVICE' = 'cpu'; 'OCR_USE_GPU' = 'false'; 'YOLO_HALF' = 'false' }[$k]
        }
        Set-EnvValue $k $v
    }
}
Ok 'Настройки для видеокарты записаны'

# Database connection: only asked while .env still has the example value.
$dbUrl = Get-EnvValue 'DATABASE_URL'
if (-not $dbUrl -or $dbUrl -match 'lapuser:lapsecret') {
    Write-Host ''
    Write-Host '  Подключение к PostgreSQL.' -ForegroundColor White
    $pgPass = Read-Plain '  Пароль пользователя postgres (задавали при установке PostgreSQL)'
    $enc = [Uri]::EscapeDataString($pgPass)
    Set-EnvValue 'DATABASE_URL' "postgresql://postgres:$enc@localhost:5432/$DbName"
    Ok "DATABASE_URL записан (база $DbName)"
} else { $pgPass = $null; Ok 'DATABASE_URL уже настроен' }

# Web login: only asked while the example password is still there.
$authPass = Get-EnvValue 'AUTH_PASSWORD'
if (-not $authPass -or $authPass -eq 'change-me') {
    Write-Host ''
    $remote = Read-Host '  Будут ли открывать сайт с других устройств (телефон, другой компьютер)? [y/N]'
    if ($remote -match '^(y|yes|д|да)$') {
        $user = Read-Host '  Логин для входа на сайт [admin]'
        if (-not $user) { $user = 'admin' }
        do {
            $p1 = Read-Plain '  Придумайте пароль для входа (не короче 8 символов)'
            $p2 = Read-Plain '  Повторите пароль'
            if ($p1 -ne $p2) { Write-Host '  Пароли не совпали, ещё раз.' -ForegroundColor Yellow }
            elseif ($p1.Length -lt 8) { Write-Host '  Слишком короткий, ещё раз.' -ForegroundColor Yellow }
        } while ($p1 -ne $p2 -or $p1.Length -lt 8)
        Set-EnvValue 'AUTH_ENABLED' 'true'
        Set-EnvValue 'AUTH_USERNAME' $user
        Set-EnvValue 'AUTH_PASSWORD' $p1
        Set-EnvValue 'WEB_HOST' '0.0.0.0'
        Ok 'Вход по паролю включён, сайт доступен в локальной сети'
    } else {
        Set-EnvValue 'AUTH_ENABLED' 'false'
        Set-EnvValue 'WEB_HOST' '127.0.0.1'
        Ok 'Сайт только для этого ноутбука, без пароля (http://localhost:8000)'
    }
} else { Ok 'Вход на сайт уже настроен' }

# =========================================================================== #
Step '4/5  База данных'

if (-not $PgUp) {
    Warn 'PostgreSQL не запущен - базу создам при следующем запуске скрипта.'
} else {
    $psql = $null
    $cmd = Get-Command psql -ErrorAction SilentlyContinue
    if ($cmd) { $psql = $cmd.Source } else {
        $found = Get-ChildItem 'C:\Program Files\PostgreSQL\*\bin\psql.exe' -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1
        if ($found) { $psql = $found.FullName }
    }
    if (-not $psql) {
        Warn "Не нашёл psql. Создайте базу $DbName вручную: pgAdmin -> Databases -> Create -> Database."
    } else {
        if (-not $pgPass) {
            # Password from the existing DATABASE_URL.
            $u = Get-EnvValue 'DATABASE_URL'
            if ($u -match '^postgresql://[^:]+:([^@]*)@') { $pgPass = [Uri]::UnescapeDataString($Matches[1]) }
        }
        $env:PGPASSWORD = $pgPass
        try {
            $exists = (& $psql -U postgres -h localhost -tAc "SELECT 1 FROM pg_database WHERE datname='$DbName'" 2>$null)
            if ($LASTEXITCODE -ne 0) {
                Warn 'Не удалось подключиться к PostgreSQL - проверьте пароль в .env (DATABASE_URL) и запустите скрипт снова.'
            } elseif ("$exists".Trim() -eq '1') {
                Ok "База $DbName уже есть"
            } else {
                & $psql -U postgres -h localhost -c "CREATE DATABASE $DbName" | Out-Null
                if ($LASTEXITCODE -eq 0) { Ok "База $DbName создана" } else { Warn "Не удалось создать базу $DbName" }
            }
        } finally { Remove-Item Env:PGPASSWORD -ErrorAction SilentlyContinue }
    }
}

# =========================================================================== #
Step '5/5  Проверка и загрузка моделей'

& $Py -c "import torch; ok=torch.cuda.is_available(); print('  CUDA:', 'да, ' + torch.cuda.get_device_name(0) if ok else 'НЕТ - будет работать на процессоре')"
if ($PgUp) {
    & $Py -c "from db import ensure_tables; ensure_tables(); print('  База: таблицы готовы')"
    if ($LASTEXITCODE -ne 0) { Warn 'Не удалось подготовить таблицы в базе (см. ошибку выше).' }
}
Write-Host '  Скачиваю модели (около 150 МБ, нужен интернет)...'
& $Py -c "from processor import get_model; get_model(); from utils.plate_ocr import get_recognizer; r=get_recognizer(); print('  Модели готовы, распознавание текста:', r.engine if r.available else 'НЕ работает')"
if ($LASTEXITCODE -ne 0) { Warn 'Модели не загрузились - проверьте интернет и запустите скрипт снова.' }

# =========================================================================== #
Write-Host ''
if ($problems.Count -eq 0) {
    Write-Host 'Готово! Всё установлено.' -ForegroundColor Green
} else {
    Write-Host 'Установка закончена, но есть что поправить:' -ForegroundColor Yellow
    foreach ($p in $problems) { Write-Host "  - $p" -ForegroundColor Yellow }
}
Write-Host ''
Write-Host 'Запуск:'
Write-Host '  1) run_worker.bat  - обработчик видео (окно не закрывать)'
Write-Host '  2) run_web.bat     - сайт, затем откройте http://localhost:8000'
Write-Host ''
Write-Host 'Проверить скорость на этом ноутбуке:'
Write-Host '  venv\Scripts\python tools\bench.py "D:\путь\к\записи.mp4" --imgsz 640,960,1280'
Write-Host ''
