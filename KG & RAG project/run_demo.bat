@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set "PY313=C:\Users\The Hoang\AppData\Local\Programs\Python\Python313\python.exe"
if exist "%PY313%" (
    set "PY_CMD=%PY313%"
) else (
    set "PY_CMD=python"
)

if not exist "kb_diabet.cypher" (
    echo [1/2] Dang nap 6 link Web + 1 PDF vao kb_diabet.cypher...
    "%PY_CMD%" ingest_sources.py
)

if not exist "outputs\demo_results.json" (
    echo [2/2] Dang chay benchmark va tao bieu do...
    "%PY_CMD%" run_demo.py
)

echo Khoi dong Web Demo tai http://127.0.0.1:8585 ...
"%PY_CMD%" demo_web_app.py --open-browser
pause
