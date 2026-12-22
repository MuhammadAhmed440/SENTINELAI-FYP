@echo off
title SENTINELAI - keep this window open during the demo
rem Double-click to start SENTINELAI. The web page opens in your browser when it is ready.
rem Any older SENTINELAI that is still running is closed first, so this copy is the one you see.
cd /d "%~dp03_App"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp03_App\stop_sentinelai.ps1"
echo.
echo Starting SENTINELAI... the page opens at http://127.0.0.1:8000 in a few seconds.
echo Keep this window open. Close it (or run STOP SENTINELAI.bat) to stop.
echo.
".venv\Scripts\python.exe" -m sentinel_runtime.launch
pause
