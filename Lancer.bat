@echo off
cd /d "%~dp0"
if exist "oot-auto-split.exe" (start "" "oot-auto-split.exe") else (start "" pyw -3.12 autosplit.py)
