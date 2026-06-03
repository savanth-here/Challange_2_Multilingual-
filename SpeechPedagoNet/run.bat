@echo off
REM ─────────────────────────────────────────────────────────────────
REM  SpeechPedagoNet — One-Click Launcher (Windows)
REM ─────────────────────────────────────────────────────────────────

echo.
echo ============================================================
echo   SpeechPedagoNet v1.0 - Experimental Pipeline
echo ============================================================
echo.

REM Change to script directory
cd /d "%~dp0"

REM Check Python availability
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Install Python 3.10+ from https://www.python.org/
    pause
    exit /b 1
)

REM Check dataset
if not exist "dataset\train.csv" (
    echo [WARNING] Dataset not found at: dataset\train.csv
    echo.
    echo Download from:
    echo   https://www.kaggle.com/datasets/thedevastator/multi-language-dialogue-dataset-for-gpt-4
    echo.
    echo Place 'train.csv' in the 'dataset' folder, then re-run this script.
    pause
    exit /b 1
)

REM Install dependencies if missing
echo Checking dependencies...
python -c "import pandas, numpy, sklearn, matplotlib, seaborn, scipy" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages...
    python -m pip install -r requirements.txt
)

REM Run the pipeline
echo.
echo Starting experiment...
echo.
python main.py

echo.
echo ============================================================
echo   Experiment complete! Check the 'outputs' folder.
echo ============================================================
pause
