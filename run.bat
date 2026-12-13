@echo off
cd /d "%~dp0"

if not exist ".venv\installed.txt" (
    echo First run: setting up HOVR, this takes a few minutes...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 goto fail
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
    echo ok> ".venv\installed.txt"
)

".venv\Scripts\python.exe" app.py
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo HOVR could not start. Make sure Python 3.12 is installed and you are online for the first run.
pause
exit /b 1
