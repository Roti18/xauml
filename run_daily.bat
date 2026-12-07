@echo off
rem Paper trading run, started by Windows Task Scheduler: Mon-Fri 06:30 WIB (signal, BUY LIMIT),
rem Tue-Sat 03:30 WIB with --fallback (unfilled limit -> market buy, before the D1 close).
cd /d "%~dp0"
if not exist results mkdir results
echo ===== %date% %time% >> results\daily.log
.venv\Scripts\python paper.py %* >> results\daily.log 2>&1
.venv\Scripts\python paper.py --no-filter %* >> results\daily.log 2>&1
