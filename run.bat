@echo off
rem One-click start for Windows. First run installs packages (~1-2 min); later runs start in seconds.
cd /d "%~dp0"

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env - please add your OPENAI_API_KEY and PINECONE_API_KEY to it, then run this again.
    start "" notepad ".env"
    pause
    exit /b 1
)

set "PY=python"
where py >nul 2>nul && set "PY=py -3"

set "PGMODE="
findstr /I /B "VECTOR_BACKEND=pgvector" ".env" >nul 2>nul && set "PGMODE=1"

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Creating Python environment...
    %PY% -m venv .venv || goto :nopython
)
if not exist ".venv\installed.txt" (
    echo [2/2] Installing packages - first run only, please wait...
    ".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt || goto :fail
    echo ok> ".venv\installed.txt"
)

if defined PGMODE (
    ".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements-pgvector.txt || goto :fail
    if not exist ".pgdata" (
        echo Loading the knowledge base into local Postgres...
        ".venv\Scripts\python.exe" ingest.py || goto :fail
    )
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
