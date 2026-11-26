@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" -m streamlit run app/streamlit_app.py --server.address=localhost
if errorlevel 1 pause
