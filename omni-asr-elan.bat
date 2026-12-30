@echo off
:: Set UTF-8 encoding and environment settings needed for ELAN local recognizers
:: on Windows, then run the Omnilingual-ASR recognizer using the local virtual
:: environment's Python interpreter.

SETLOCAL
CD /D "%~dp0"

:: Optional custom directory containing ffmpeg.exe (edit if ffmpeg is not in
:: your Windows System PATH):
SET "FFMPEG_DIR=C:\ffmpeg\bin"
IF EXIST "%FFMPEG_DIR%" (
    SET "PATH=%FFMPEG_DIR%;%PATH%"
)

SET "LC_ALL=en_US.UTF-8"
SET "PYTHONIOENCODING=utf-8"
SET "PYTHONUTF8=1"

:: Invoke the virtual environment's python.exe directly (without `start`) so
:: standard input/output pipes remain attached to ELAN and any command-line
:: arguments (%*) are forwarded cleanly when run from PowerShell or cmd.exe.
"venv-omni-asr-elan\Scripts\python.exe" "omni-asr-elan.py" %*
EXIT /B %ERRORLEVEL%
