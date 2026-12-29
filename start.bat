@echo off
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
rem Models are picked up automatically from the data folder:
rem   data\football-player-detection.pt  data\football-ball-detection.pt  data\football-pitch-detection.pt
rem Optional quick-test limit (remove "rem" to use):
rem set MAX_FRAMES=100
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8000"
python server.py
pause
