@echo off
cd /d "%~dp0"
where py >nul 2>&1
if %errorlevel%==0 (set PYTHON=py -3) else (set PYTHON=python)
%PYTHON% -m pip install -r requirements.txt
if errorlevel 1 (pause & exit /b 1)
%PYTHON% -m streamlit run streamlit_app.py
pause
