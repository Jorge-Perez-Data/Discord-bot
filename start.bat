@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creando entorno virtual .venv...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    echo Instalando dependencias...
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

if not exist ".env" (
    copy .env.example .env >nul
    echo.
    echo [AVISO] Se creo el archivo .env a partir de .env.example.
    echo Edita .env y coloca tu DISCORD_TOKEN antes de ejecutar el bot.
    pause
    exit /b 1
)

python bot.py
pause
