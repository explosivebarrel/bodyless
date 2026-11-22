@echo off
rem BodyLess tracking server launcher (scheduled task "BodyLess", ONLOGON)
rem Runs from the project-local venv (ML/CV deps are isolated there; the
rem system Python no longer needs the heavy stack).
cd /d X:\Games\VRCHAT_TOOLS\BodyTracking\MLBodyTracking
".venv\Scripts\python.exe" -m mlbodytracking.main >> "%TEMP%\mlbt_service.log" 2>&1
