@echo off
title Referral Governance (port 8100)
start "" cmd /c "timeout /t 12 >nul && start http://127.0.0.1:8100/"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-referral.ps1"
pause
