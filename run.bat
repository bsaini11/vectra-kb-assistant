@echo off
rem One-click start for Windows: first run sets everything up (~2-3 min), later runs start in seconds.
cd /d "%~dp0"

set "PY=python"
where py >nul 2>nul && set "PY=py -3"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python environment...
    %PY% -m venv .venv || goto :nopython
    echo [2/3] Installing packages - first run only, please wait...
    ".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements-local.txt || goto :fail
)

if not exist ".pgdata" (
    echo [3/3] Loading the knowledge base...
    ".venv\Scripts\python.exe" ingest.py || goto :fail
)

if not defined PORT set "PORT=8000"
if not defined NO_BROWSER start "" cmd /c "timeout /t 5 >nul & start http://localhost:%PORT%"
echo.
echo Vectra IT Assistant is starting on http://localhost:%PORT%  (close this window to stop)
".venv\Scripts\python.exe" server.py
goto :eof

:nopython
echo Python 3.10 or newer is required: https://www.python.org/downloads/
pause
exit /b 1

:fail
echo Setup failed - see the message above.
pause
exit /b 1
