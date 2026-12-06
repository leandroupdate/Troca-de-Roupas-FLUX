@echo off
setlocal
cd /d "%~dp0"
echo Instalando dependencias do Flux2 Klein Editor...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Falha ao instalar dependencias.
  pause
  exit /b 1
)
echo.
echo Dependencias instaladas com sucesso.
pause
