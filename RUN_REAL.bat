@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Running REAL mode. This downloads 300 stocks and takes about 2-3 minutes ...
"C:\Users\Lenovo\anaconda3\python.exe" main.py run --mode real
echo.
echo ===== Done! Opening result image =====
start "" "%~dp0data\output_real\nav_comparison.png"
echo Press any key to close ...
pause >nul
