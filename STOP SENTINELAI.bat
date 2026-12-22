@echo off
title Stop SENTINELAI
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp03_App\stop_sentinelai.ps1"
timeout /t 3 >nul
