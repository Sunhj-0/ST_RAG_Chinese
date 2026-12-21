@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || (
    echo [错误] 无法进入后端目录 "%~dp0"
    pause
    exit /b 1
)

set "rc=1"
set "python=.venv\Scripts\python.exe"
if not exist "%python%" (
    echo [错误] 找不到 "%CD%\%python%"，请在 backend 目录执行 uv sync --locked
    goto failed
)
if not exist "main.py" (
    echo [错误] 找不到 "%CD%\main.py"
    goto failed
)

set "PYTHONIOENCODING=utf-8"
if /i "%~1"=="--log" goto log
echo 正在启动后端，按 Ctrl+C 停止。
"%python%" -u main.py
set "rc=%errorlevel%"
goto check

:log
if not exist "logs\" mkdir "logs"
if not exist "logs\" (
    echo [错误] 无法创建日志目录 "%CD%\logs"
    goto failed
)
set "stamp="
for /f %%T in ('powershell.exe -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss_fff"') do set "stamp=%%T"
if not defined stamp set "stamp=%random%_%random%"
set "logfile=logs\backend_%stamp%.log"
echo 正在启动后端，按 Ctrl+C 停止。日志文件为 "%CD%\%logfile%"
"%python%" -u main.py >"%logfile%" 2>&1
set "rc=%errorlevel%"
if not "%rc%"=="0" if exist "%logfile%" type "%logfile%"

:check
if "%rc%"=="0" goto done
echo [错误] 后端异常退出，退出码为 %rc%。
:failed
pause
:done
popd
exit /b %rc%
