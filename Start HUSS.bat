@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" huss.py
if errorlevel 1 pause
