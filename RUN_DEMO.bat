@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Running DEMO mode ...
"C:\Users\Lenovo\anaconda3\python.exe" main.py run --mode demo
echo.
echo ===== Done! Opening result image =====
start "" "%~dp0data\output_d\nav_comparison.png"
echo Press any key to close ...
pause >nul
