@echo off
REM Build the standalone Windows ELAN recognizer launcher (`omni-asr-elan.exe`)
REM for Windows x64 (Intel/AMD) or Windows arm64 (Snapdragon / Copilot+ PC).
REM
REM Note: Meta's `fairseq2n` C++ library explicitly enforces
REM   "fairseq2n supports only Linux and macOS operating systems!"
REM in `native/cmake/base.cmake` and relies on POSIX syscalls. On Windows,
REM `omni-asr-elan.exe` is a native Win32/ARM64 console executable that
REM transparently bridges ELAN's CMDI stdin/XML/tier protocol to the bundled
REM self-contained Linux recognizer archive (`_linux_recognizer/payload.tar.gz`)
REM inside WSL2's native ext4 filesystem (`~/.cache/omni-asr-elan/`).

SETLOCAL EnableDelayedExpansion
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

echo === [1/4] Creating isolated build venv [Windows %WIN_ARCH%] ===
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

echo === [2/4] Generating native Windows WSL2 ELAN bridge source ===
REM Write `build\_wsl_bridge_script_gen.py` using pure ASCII lines with zero `<` or `>` characters
REM so cmd.exe never misinterprets redirection operators.
(
echo import pathlib
echo CODE = r'''#!/usr/bin/env python3
echo """Native Windows ELAN CMDI Recognizer Bridge for Omnilingual-ASR via WSL2."""
echo import hashlib
echo import os
echo import re
echo import shutil
echo import subprocess
echo import sys
echo from pathlib import Path
echo.
echo WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\x00-\x1f\x22\x3c\x3e\r\n]+")
echo.
echo def win_to_wsl(p: str) -^> str:
echo     m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
echo     if m:
echo         drive = m.group(1).lower()
echo         rest = m.group(2).replace("\\", "/")
echo         return f"/mnt/{drive}/{rest}"
echo     return p
echo.
echo def translate_text_win_to_wsl(text: str) -^> str:
echo     return WIN_PATH_RE.sub(lambda m: win_to_wsl(m.group(0)), text)
echo.
echo def main() -^> int:
echo     if getattr(sys, "frozen", False):
echo         exe_dir = Path(sys.executable).resolve().parent
echo     else:
echo         exe_dir = Path(__file__).resolve().parent
echo.
echo     cmdi = exe_dir / "omni-asr-elan.cmdi"
echo     if not cmdi.is_file():
echo         sys.stderr.write(f"ERROR: CMDI file '{cmdi}' not found!\n")
echo         return 255
echo.
echo     if "--help" in sys.argv or "-h" in sys.argv:
echo         print("Omnilingual-ASR Local Recognizer for ELAN (Windows WSL2 Edition)")
echo         print("Usage: Invoked automatically by ELAN via omni-asr-elan.cmdi, or pass --help.")
echo         return 0
echo.
echo     if not shutil.which("wsl.exe"):
echo         print("RESULT: FAILED.", flush=True)
echo         sys.stderr.write(
echo             "ERROR: Windows Subsystem for Linux (WSL2) is not installed.\n"
echo             "Open PowerShell as Administrator, run:  wsl --install\n"
echo             "Then restart Windows and run the recognizer again.\n"
echo         )
echo         return 1
echo.
echo     payload_tgz = exe_dir / "_linux_recognizer" / "payload.tar.gz"
echo     direct_bin = exe_dir / "_linux_recognizer" / "omni-asr-elan"
echo     if not payload_tgz.is_file() and not direct_bin.is_file():
echo         print("RESULT: FAILED.", flush=True)
echo         sys.stderr.write(
echo             f"ERROR: Bundled Linux recognizer payload not found under '{exe_dir / '_linux_recognizer'}'.\n"
echo         )
echo         return 1
echo.
echo     # Translate CLI args and any XML parameter files passed on the command line
echo     translated_args = []
echo     for arg in sys.argv[1:]:
echo         if re.match(r"^[A-Za-z]:[\\/]", arg):
echo             p = Path(arg)
echo             if p.is_file() and p.suffix.lower() in (".xml", ".txt", ".cmdi"):
echo                 try:
echo                     orig = p.read_text(encoding="utf-8")
echo                     conv = translate_text_win_to_wsl(orig)
echo                     if conv != orig:
echo                         tmp_p = p.with_suffix(p.suffix + ".wsl.tmp")
echo                         tmp_p.write_text(conv, encoding="utf-8")
echo                         translated_args.append(win_to_wsl(str(tmp_p)))
echo                         continue
echo                 except Exception:
echo                     pass
echo             translated_args.append(win_to_wsl(arg))
echo         else:
echo             translated_args.append(arg)
echo.
echo     raw_stdin = ""
echo     if not sys.stdin.isatty():
echo         raw_stdin = sys.stdin.buffer.read().decode("utf-8", errors="replace")
echo     translated_stdin = translate_text_win_to_wsl(raw_stdin)
echo.
echo     if payload_tgz.is_file():
echo         st = payload_tgz.stat()
echo         tag = hashlib.sha256(f"{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
echo         wsl_tgz = win_to_wsl(str(payload_tgz))
echo         # Unpack once into WSL native ext4 cache so Linux .so symlinks and permissions work
echo         boot_script = (
echo             "set -e; "
echo             f"CACHE_DIR=\"$HOME/.cache/omni-asr-elan/rt-{tag}\"; "
echo             "if [ ! -x \"$CACHE_DIR/omni-asr-elan\" ]; then "
echo             "  rm -rf \"$CACHE_DIR.tmp\" \"$CACHE_DIR\"; "
echo             "  mkdir -p \"$CACHE_DIR.tmp\"; "
echo             "  tar -xzf \"$0\" -C \"$CACHE_DIR.tmp\" --strip-components=1; "
echo             "  chmod +x \"$CACHE_DIR.tmp/omni-asr-elan\"; "
echo             "  mv \"$CACHE_DIR.tmp\" \"$CACHE_DIR\"; "
echo             "fi; "
echo             "exec \"$CACHE_DIR/omni-asr-elan\" \"$@\""
echo         )
echo         wsl_cmd = ["wsl.exe", "--", "bash", "-c", boot_script, wsl_tgz, *translated_args]
echo     else:
echo         wsl_bin = win_to_wsl(str(direct_bin))
echo         boot_script = "chmod +x \"$0\" 2^>/dev/null ^|^| true; exec \"$0\" \"$@\""
echo         wsl_cmd = ["wsl.exe", "--", "bash", "-c", boot_script, wsl_bin, *translated_args]
echo.
echo     proc = subprocess.Popen(
echo         wsl_cmd,
echo         stdin=subprocess.PIPE,
echo         stdout=subprocess.PIPE,
echo         stderr=sys.stderr,
echo         text=True,
echo         encoding="utf-8",
echo         errors="replace",
echo     )
echo     assert proc.stdin is not None and proc.stdout is not None
echo     if translated_stdin:
echo         proc.stdin.write(translated_stdin)
echo     proc.stdin.close()
echo     for line in proc.stdout:
echo         sys.stdout.write(line)
echo         sys.stdout.flush()
echo     return proc.wait()
echo.
echo if __name__ == "__main__":
echo     sys.exit(main())
echo '''
echo pathlib.Path("build/_wsl_bridge_main.py").write_text(CODE, encoding="utf-8")
) > "%REPO_ROOT%\build\_gen_bridge.py"

python "%REPO_ROOT%\build\_gen_bridge.py"
IF ERRORLEVEL 1 (
    echo ERROR: Failed to generate build\_wsl_bridge_main.py
    EXIT /B 1
)

echo === [3/4] Building standalone omni-asr-elan.exe via PyInstaller ===
IF EXIST "dist" RMDIR /S /Q "dist"
pyinstaller --clean --noconfirm --onefile --console --name "omni-asr-elan" "build\_wsl_bridge_main.py"
IF ERRORLEVEL 1 EXIT /B 1

COPY /Y "omni-asr-elan.cmdi" "dist\" >NUL
COPY /Y "omni-asr-elan.html" "dist\" >NUL

echo === [4/4] Smoke-testing omni-asr-elan.exe [--help] and staging archive ===
"dist\omni-asr-elan.exe" --help
IF ERRORLEVEL 1 (
    echo ERROR: Smoke test of dist\omni-asr-elan.exe failed!
    EXIT /B 1
)

IF EXIST "%STAGE_DIR%" RMDIR /S /Q "%STAGE_DIR%"
MKDIR "%STAGE_DIR%"
IF NOT EXIST "%RELEASE_ROOT%" MKDIR "%RELEASE_ROOT%"

COPY /Y "dist\omni-asr-elan.exe" "%STAGE_DIR%\" >NUL
COPY /Y "omni-asr-elan.cmdi" "%STAGE_DIR%\" >NUL
COPY /Y "omni-asr-elan.html" "%STAGE_DIR%\" >NUL
ECHO wsl-bridge > "%STAGE_DIR%\.windows_wsl_bridge"

(
echo Omnilingual-ASR Local Recognizer for ELAN ^(Windows %WIN_ARCH% via WSL2^)
echo ====================================================================
echo.
echo Because Meta's fairseq2n C++ engine supports only Linux and macOS, this
echo Windows recognizer bundle runs the self-contained Linux recognizer
echo transparently through Windows Subsystem for Linux ^(WSL2^).
echo.
echo Prerequisite ^(one-time Windows 10/11 setup^):
echo   Ensure WSL2 is installed with any default Linux distribution.
echo   If not yet installed, open PowerShell as Administrator and run:
echo       wsl --install
echo   ^(No Python, FFmpeg, CUDA, or packages need to be installed inside WSL!^)
echo.
echo Installation into ELAN:
echo   1. Right-click the downloaded .zip file -^> Properties -^> check "Unblock" -^> OK.
echo   2. Extract and copy the "%PACKAGE_NAME%" folder into ELAN's "extensions" folder
echo      ^(typically C:\Program Files\ELAN_6.x\app\extensions\^).
echo   3. Restart ELAN, open the "Recognizer" tab, and select:
echo      "Omnilingual-ASR speech recognition".
) > "%STAGE_DIR%\INSTALL.txt"

IF EXIST "%RELEASE_ROOT%\%PACKAGE_NAME%.zip" DEL /F /Q "%RELEASE_ROOT%\%PACKAGE_NAME%.zip"
powershell -NoProfile -Command ^
    "Compress-Archive -Path '%STAGE_DIR%' -DestinationPath '%RELEASE_ROOT%\%PACKAGE_NAME%.zip' -Force"
IF ERRORLEVEL 1 EXIT /B 1

echo Build complete: %RELEASE_ROOT%\%PACKAGE_NAME%.zip
ENDLOCAL
EXIT /B 0
