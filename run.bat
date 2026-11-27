@echo off
REM Arranque reproducible en un clic (Windows):
REM crea el entorno, instala dependencias exactas, verifica datos, entrena y levanta la API.
cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
    echo [1/5] Creando entorno virtual...
    python -m venv .venv || goto :error
)
echo [2/5] Instalando dependencias (requirements.txt)...
.venv\Scripts\python -m pip install -q -r requirements.txt || goto :error

echo [3/5] Verificando integridad de los datos versionados...
.venv\Scripts\python -m src.data_version verify || goto :error

echo [4/5] Entrenando modelo con datos v3...
.venv\Scripts\python -m src.train --data-version v3 || goto :error

echo [4b/5] Analizando datos, atipicos y ajustando hiperparametros (puede tardar unos minutos)...
.venv\Scripts\python -m src.analysis --data-version v3 || goto :error

echo [5/5] API en App: http://127.0.0.1:8000/app  (Swagger: /docs, Scalar: /scalar)  - Ctrl+C para detener
start "" http://127.0.0.1:8000/app
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
goto :eof

:error
echo.
echo ERROR en el paso anterior. Revisa el mensaje de arriba.
pause
exit /b 1
