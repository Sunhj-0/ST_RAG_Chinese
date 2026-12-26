@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0backend" || exit /b 1
set "PYTHONUTF8=1"
set "UV_PROJECT_ENVIRONMENT=.venv-api"
where uv >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 uv。请先安装 uv 并重新打开此窗口。
    echo winget install --id astral-sh.uv -e
    goto failed
)
echo 正在检查 API 环境，首次启动将下载 Python 和依赖...
uv sync --locked --no-default-groups --python 3.11
if errorlevel 1 goto failed
".venv-api\Scripts\python.exe" -u launcher.py %*
if errorlevel 1 goto failed
popd
exit /b 0

:failed
echo [错误] 启动未完成，请查看上方提示和 docs\quickstart.md。
popd
pause
exit /b 1
