@echo off
rem BodyLess tracking server launcher (scheduled task "BodyLess", ONLOGON)
cd /d X:\Games\VRCHAT_TOOLS\BodyTracking\MLBodyTracking
"C:\Users\BlackX\AppData\Local\Programs\Python\Python310\python.exe" -m mlbodytracking.main >> "%TEMP%\mlbt_service.log" 2>&1
