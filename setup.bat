```bat
@echo off
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
echo ============================================================
echo  StatFoot setup - installs packages (each one is retried)
echo ============================================================
for %%P in (numpy opencv-python scipy scikit-learn pandas tqdm pyyaml matplotlib fastapi uvicorn python-multipart imageio-ffmpeg) do call :inst %%P
python -c "import torch, ultralytics" 2>nul || (echo Installing PyTorch + ultralytics - this is a big download... & call :inst torch & call :inst torchvision & call :inst ultralytics)
echo.
echo Downloading the pitch model from Hugging Face (resumes if the connection drops)...
python scripts\get_hf_models.py
echo.
echo Setup finished. Now double-click start.bat
pause
goto :eof

:inst
set N=0
:retry
python -m pip install --default-timeout=300 --retries 10 %1 && goto :eof
set /a N+=1
if %N% LSS 5 goto retry
echo FAILED to install %1 - run setup.bat again later (try a mobile hotspot)
goto :eof

```