@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating the virtual environment...
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 goto setup_error
)

call ".venv\Scripts\activate.bat"
echo Installing or checking dependencies...
python -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto setup_error

echo Starting Image Processing Studio...
python main.py
if errorlevel 1 goto run_error
goto end

:setup_error
echo.
echo Setup failed. Make sure Python 3 is installed and available on PATH.
pause
exit /b 1

:run_error
echo.
echo The application exited with an error.
pause
exit /b 1

:end
endlocal
