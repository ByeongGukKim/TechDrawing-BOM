@echo off
cd /d "%~dp0v2"
"..\.venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.port 8502 --browser.gatherUsageStats false
if errorlevel 1 pause
