@echo off
cd /d "%~dp0v1"
"..\.venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.port 8501 --browser.gatherUsageStats false
if errorlevel 1 pause
