@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist .venv\Scripts\python.exe goto packages
echo [1/3] Creating the Python environment...
where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
if not exist .venv\Scripts\python.exe goto python
:packages
.venv\Scripts\python.exe -c "import sys; sys.exit(sys.version_info < (3, 12))" || goto oldpython
.venv\Scripts\python.exe -c "import fastapi, uvicorn, httpx, numpy" >nul 2>nul && goto model
echo [2/3] Installing packages...
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -q -r requirements.txt || goto failed
:model
if exist models\persian-g2p-tiny\model.safetensors goto run
echo [3/3] Downloading the Persian pronunciation model (33 MB)...
.venv\Scripts\python.exe -m hamava.download g2p || goto failed
:run
.venv\Scripts\python.exe -m hamava %*
if errorlevel 1 pause
exit /b
:oldpython
rmdir /s /q .venv
:python
echo Python 3.12 or newer is needed: https://www.python.org/downloads/
pause
exit /b 1
:failed
echo Setup did not finish. Check the internet connection and run start.bat again.
pause
exit /b 1
