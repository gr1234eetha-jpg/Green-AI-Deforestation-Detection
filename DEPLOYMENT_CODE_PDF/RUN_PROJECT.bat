@echo off
title Green AI - Run Project
cd /d "%~dp0"
echo Installing required Python packages...
py -m pip install --upgrade pip
if errorlevel 1 goto error
py -m pip install -r requirements.txt
if errorlevel 1 goto error
echo.
echo Training U-Net on included satellite dataset...
py train.py --epochs 10 --batch-size 4 --size 256
if errorlevel 1 goto error
echo.
echo Evaluating held-out test dataset...
py evaluate_test.py
if errorlevel 1 goto error
echo.
echo Starting Green AI dashboard...
py -m streamlit run app.py
goto end
:error
echo.
echo An error occurred. Make sure Python is installed and available as "py".
pause
:end
