@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem 自动寻找可用的 Python（优先 py 启动器，其次 python）
set "PY=python"
where py >nul 2>nul && set "PY=py -3"

echo Running REAL mode. This downloads ~300 stocks and takes about 2-3 minutes ...
%PY% main.py run --mode real
if errorlevel 1 (
  echo.
  echo [ERROR] Run failed. Please install dependencies first:
  echo   python -m pip install -r requirements.txt
  echo Press any key to close ...
  pause >nul
  exit /b 1
)
echo.
echo ===== Done! Opening result image =====
start "" "%~dp0data\output_real\nav_comparison.png"
echo Press any key to close ...
pause >nul
