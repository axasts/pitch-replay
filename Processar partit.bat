@echo off
rem Arrossega el video d'un partit damunt d'aquest fitxer.
rem 1) Si es el primer cop amb aquest video, clica els colors de cada equip.
rem 2) La IA detecta i segueix els jugadors (pot tardar hores en un partit sencer).
rem 3) S'obre la revisio per dir qui es qui.
setlocal
cd /d "%~dp0"
if "%~1"=="" (
  echo Arrossega el video del partit damunt d'aquest fitxer.
  pause
  exit /b 1
)
set VIDEO=%~1
set NAME=%~n1
set OUT=partits\%NAME%
set ROLES=%OUT%\colors.json
if not exist "%OUT%" mkdir "%OUT%"

if not exist "%ROLES%" (
  echo.
  echo === Pas 1: clica la samarreta d'un jugador de cada equip, porters, arbitre i liniers ===
  ".venv\Scripts\pitch-replay.exe" label-roles "%VIDEO%" -o "%ROLES%" --at 30
  if errorlevel 1 goto :error
)

echo.
echo === Pas 2: deteccio i seguiment dels jugadors (no tanquis aquesta finestra) ===
".venv\Scripts\pitch-replay.exe" extract "%VIDEO%" -o "%OUT%" --fixed-camera calib\home-camera.json --roles "%ROLES%" --tile-size 960 --device cuda
if errorlevel 1 goto :error

echo.
echo === Pas 3: video intelligent (zoom a la jugada + camp al costat) ===
".venv\Scripts\pitch-replay.exe" smart-export "%OUT%" -o "%OUT%\video-intelligent.mp4"
if errorlevel 1 goto :error

echo.
echo === Pas 4: revisio ===
".venv\Scripts\pitch-replay.exe" review "%OUT%"
exit /b 0

:error
echo.
echo Hi ha hagut un error. Copia el missatge d'aqui dalt i envia-me'l.
pause
exit /b 1
