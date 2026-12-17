@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto packages
py -3.12 -m venv .venv
if errorlevel 1 python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto problem
:packages
if exist ".venv\ready.txt" goto start
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto problem
echo OK > ".venv\ready.txt"
:start
".venv\Scripts\python.exe" proyecto.py
if errorlevel 1 goto problem
exit /b
:problem
echo Instala Python 3.12 y comprueba la conexion a internet.
pause
