@echo off
rem Obre la revisio de jugadors d'un partit extret, en aquest ordinador.
rem Us: arrossega la carpeta extreta damunt d'aquest fitxer, o fes doble clic
rem per obrir la carpeta de prova.
cd /d "%~dp0"
set FOLDER=%~1
if "%FOLDER%"=="" set FOLDER=build\iter-rev1
".venv\Scripts\pitch-replay.exe" review "%FOLDER%"
pause
