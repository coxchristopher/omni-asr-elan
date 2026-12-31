@echo off
REM Build the standalone Windows ELAN recognizer launcher (`omni-asr-elan.exe`)
REM for Windows x64 (Intel/AMD) or Windows arm64 (Snapdragon / Copilot+ PC)
REM from `windows_wsl_bridge.py`.

SETLOCAL
CD /D "%~dp0"
SET "REPO_ROOT=%CD%"

SET "WIN_ARCH=x64"
IF /I "%PROCESSOR_ARCHITECTURE%"=="ARM64" SET "WIN_ARCH=arm64"
IF /I "%TARGET_WIN_ARCH%"=="arm64" SET "WIN_ARCH=arm64"
IF /I "%TARGET_WIN_ARCH%"=="x64" SET "WIN_ARCH=x64"

SET "BUILD_VENV=%REPO_ROOT%\.venv-pyinstaller-build"
SET "PACKAGE_NAME=omni-asr-elan-windows-%WIN_ARCH%"
SET "RELEASE_ROOT=%REPO_ROOT%\release"
SET "STAGE_DIR=%RELEASE_ROOT%\%PACKAGE_NAME%"

IF NOT EXIST "%REPO_ROOT%\windows_wsl_bridge.py" (
    echo ERROR: windows_wsl_bridge.py not found in %REPO_ROOT%
    EXIT /B 1
)

echo === [1/3] Creating isolated build venv [Windows %WIN_ARCH%] ===
IF EXIST "%BUILD_VENV%" RMDIR /S /Q "%BUILD_VENV%"
IF NOT EXIST "%REPO_ROOT%\build" MKDIR "%REPO_ROOT%\build"

python -m venv "%BUILD_VENV%"
IF NOT ERRORLEVEL 1 GOTO :venv_ready
py -3.11 -m venv "%BUILD_VENV%"
IF NOT ERRORLEVEL 1 GOTO :venv_ready
echo ERROR: Python 3.11+ not found on Windows build host.
EXIT /B 1

:venv_ready
CALL "%BUILD_VENV%\Scripts\activate.bat"
python -c "import platform, sys; print('Python:', sys.version, 'Arch:', platform.machine())"
python -m pip install --upgrade pip wheel setuptools packaging
python -m pip install "pyinstaller>=6.10"
IF ERRORLEVEL 1 EXIT /B 1

echo === [2/3] Building standalone omni-asr-elan.exe via PyInstaller ===
python -m py_compile "%REPO_ROOT%\windows_wsl_bridge.py"
IF ERRORLEVEL 1 EXIT /B 1

IF EXIST "dist" RMDIR /S /Q "dist"
pyinstaller --clean --noconfirm --onefile --console --name "omni-asr-elan" "%REPO_ROOT%\windows_wsl_bridge.py"
IF ERRORLEVEL 1 EXIT /B 1

COPY /Y "omni-asr-elan.cmdi" "dist\" >NUL
COPY /Y "omni-asr-elan.html" "dist\" >NUL

echo === [3/3] Smoke-testing omni-asr-elan.exe [--help] and staging archive ===
"dist\omni-asr-elan.exe" --help
IF ERRORLEVEL 1 (
    echo ERROR: Smoke test of dist\omni-asr-elan.exe failed.
    EXIT /B 1
)

IF EXIST "%STAGE_DIR%" RMDIR /S /Q "%STAGE_DIR%"
MKDIR "%STAGE_DIR%"
IF NOT EXIST "%RELEASE_ROOT%" MKDIR "%RELEASE_ROOT%"

COPY /Y "dist\omni-asr-elan.exe" "%STAGE_DIR%\" >NUL
COPY /Y "omni-asr-elan.cmdi" "%STAGE_DIR%\" >NUL
COPY /Y "omni-asr-elan.html" "%STAGE_DIR%\" >NUL
ECHO wsl-bridge > "%STAGE_DIR%\.windows_wsl_bridge"

python -c "import pathlib, sys; arch = sys.argv[1]; pkg = sys.argv[2]; dst = pathlib.Path(sys.argv[3]); dst.write_text('\r\n'.join(['Omnilingual-ASR Local Recognizer for ELAN (Windows ' + arch + ' via WSL2)', '====================================================================', '', 'Because Meta fairseq2n C++ engine supports only Linux and macOS, this', 'Windows recognizer bundle runs the self-contained Linux recognizer', 'transparently through Windows Subsystem for Linux (WSL2).', '', 'Prerequisite (one-time Windows 10/11 setup):', '  Ensure WSL2 is installed with any default Linux distribution.', '  If not yet installed, open PowerShell as Administrator and run:', '      wsl --install', '  (No Python, FFmpeg, CUDA, or packages need to be installed inside WSL.)', '', 'Installation into ELAN:', '  1. Right-click the downloaded .zip file -> Properties -> check Unblock -> OK.', '  2. Extract and copy the ' + pkg + ' folder into ELANs extensions folder', '     (typically C:\\Program Files\\ELAN_6.x\\app\\extensions\\).', '  3. Restart ELAN, open the Recognizer tab, and select:', '     Omnilingual-ASR speech recognition.', '']), encoding='utf-8')" "%WIN_ARCH%" "%PACKAGE_NAME%" "%STAGE_DIR%\INSTALL.txt"
IF ERRORLEVEL 1 EXIT /B 1

IF EXIST "%RELEASE_ROOT%\%PACKAGE_NAME%.zip" DEL /F /Q "%RELEASE_ROOT%\%PACKAGE_NAME%.zip"
powershell -NoProfile -Command "Compress-Archive -Path '%STAGE_DIR%' -DestinationPath '%RELEASE_ROOT%\%PACKAGE_NAME%.zip' -Force"
IF ERRORLEVEL 1 EXIT /B 1

echo Build complete: %RELEASE_ROOT%\%PACKAGE_NAME%.zip
ENDLOCAL
EXIT /B 0
