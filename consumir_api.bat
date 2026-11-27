@echo off
REM Ejecuta los clientes que consumen APIs (la API local debe estar corriendo, p. ej. con run.bat).
cd /d "%~dp0"
REM Opcional: pon tu correo (Wikipedia pide identificar al cliente)
REM set API_CONTACT_EMAIL=tu_correo@dominio.com
echo === Nuestra API ===
.venv\Scripts\python -m client.consume_api
echo.
echo === APIs externas (GBIF, Wikipedia; requiere internet) ===
.venv\Scripts\python -m client.consume_external
pause
