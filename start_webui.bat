@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

cd /d "%~dp0"
echo ============================================================
echo   ArcCreate AI Chart Studio - Local RTX GPU Web UI Launcher
echo ============================================================

set "VENV_PY="
if exist "%~dp0.venv\Scripts\python.exe" (
    set "VENV_PY=%~dp0.venv\Scripts\python.exe"
) else if exist "%~dp0workspace\.venv\Scripts\python.exe" (
    set "VENV_PY=%~dp0workspace\.venv\Scripts\python.exe"
)

if "%VENV_PY%"=="" (
    echo.
    echo [1/3] Virtual environment not found. Running one-time RTX 5060 CUDA 12.8 setup...
    if exist "%~dp0workspace\scripts\setup_and_train_windows.ps1" (
        powershell -ExecutionPolicy Bypass -File "%~dp0workspace\scripts\setup_and_train_windows.ps1" -SkipTrain
    ) else if exist "%~dp0scripts\setup_and_train_windows.ps1" (
        powershell -ExecutionPolicy Bypass -File "%~dp0scripts\setup_and_train_windows.ps1" -SkipTrain -CudaIndex cu128
    ) else (
        echo ERROR: Could not find setup_and_train_windows.ps1.
        pause
        exit /b 1
    )
    if errorlevel 1 (
        echo ERROR: Environment setup failed. Please check the log above.
        pause
        exit /b 1
    )
    if exist "%~dp0.venv\Scripts\python.exe" (
        set "VENV_PY=%~dp0.venv\Scripts\python.exe"
    ) else if exist "%~dp0workspace\.venv\Scripts\python.exe" (
        set "VENV_PY=%~dp0workspace\.venv\Scripts\python.exe"
    )
)

if "%VENV_PY%"=="" (
    echo ERROR: Python virtual environment still not found after setup.
    pause
    exit /b 1
)

echo [2/3] Checking Gradio Web UI package...
"%VENV_PY%" -c "import gradio" >nul 2>&1
if errorlevel 1 (
    echo Installing gradio...
    where uv >nul 2>&1
    if not errorlevel 1 (
        uv pip install --python "%VENV_PY%" "gradio>=4.40.0"
    ) else (
        "%VENV_PY%" -m pip install "gradio>=4.40.0"
    )
    if errorlevel 1 (
        echo ERROR: Failed to install gradio.
        pause
        exit /b 1
    )
)

echo [3/3] Starting ArcCreate AI Chart Studio at http://127.0.0.1:7860 ...
echo (Keep this window open while generating charts; close it to stop the server.)
echo.
"%VENV_PY%" "%~dp0workspace\scripts\local_webui.py" %*

if errorlevel 1 (
    echo.
    echo Web UI exited with an error.
    pause
)
endlocal
