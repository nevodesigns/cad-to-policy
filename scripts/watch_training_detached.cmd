@echo off
rem Run the credit watcher as a detached process: watch_training_detached.cmd <training_uuid> <cap> <start_balance> <log_name>
cd /d %~dp0
set PYTHONIOENCODING=utf-8
..\.venv\Scripts\python.exe -u t09_watch_training.py %1 %2 %3 >> ..\docs\data\%4 2>&1
