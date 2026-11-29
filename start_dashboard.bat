@echo off
REM TAO-EC results dashboard: starts the FastAPI backend and opens the browser.
cd /d "%~dp0"
start "" http://127.0.0.1:8000/
".venv\Scripts\python.exe" web\server.py
pause
