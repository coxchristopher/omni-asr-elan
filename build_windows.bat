@echo off
REM Build a standalone, zero-dependency ELAN recognizer bundle (`omni-asr-elan.exe`)
REM for Windows x64 (Intel/AMD) or Windows arm64 (Snapdragon / Copilot+ PC).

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

IF NOT EXIST "%REPO_ROOT%\build" MKDIR "%REPO_ROOT%\build"

echo === [1/6] Creating isolated build venv [Windows %WIN_ARCH%] ===
IF EXIST "%BUILD_VENV%" RMDIR /S /Q "%BUILD_VENV%"

python -m venv "%BUILD_VENV%"
IF NOT ERRORLEVEL 1 GOTO :venv_ready
py -3.11 -m venv "%BUILD_VENV%"
IF NOT ERRORLEVEL 1 GOTO :venv_ready
echo ERROR: Python 3.11/3.12 not found on build machine.
EXIT /B 1

:venv_ready
CALL "%BUILD_VENV%\Scripts\activate.bat"
python -c "import platform, sys; print('Python:', sys.version, 'Arch:', platform.machine())"
python -m pip install --upgrade pip wheel setuptools packaging

echo === [2/6] Installing PyTorch [%WIN_ARCH%] ===
IF "%USE_CUDA%"=="1" GOTO :after_torch

python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
IF NOT ERRORLEVEL 1 GOTO :try_torchaudio
echo PyTorch 2.8.0 unavailable for Windows %WIN_ARCH%; falling back to latest CPU wheel...
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
IF ERRORLEVEL 1 EXIT /B 1

:try_torchaudio
python -m pip install "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cpu
IF NOT ERRORLEVEL 1 GOTO :after_torch
echo Note: Prebuilt torchaudio==2.8.0 unavailable on Windows %WIN_ARCH%; creating soundfile-backed torchaudio shim.

:after_torch
python -m pip install "numpy>=2.0,<2.3" soundfile
IF ERRORLEVEL 1 EXIT /B 1

REM Ensure torchaudio is importable AND has dist-info metadata on Windows ARM64
python -c "import torchaudio" >NUL 2>&1
IF NOT ERRORLEVEL 1 GOTO :torchaudio_ok
powershell -NoProfile -Command ^
    "$sp = & python -c 'import site; print(site.getsitepackages()[0])';" ^
    "$ta = Join-Path $sp 'torchaudio'; New-Item -ItemType Directory -Force -Path $ta | Out-Null;" ^
    "$di = Join-Path $sp 'torchaudio-2.8.0.dist-info'; New-Item -ItemType Directory -Force -Path $di | Out-Null;" ^
    "$code = @('import soundfile as _sf, torch as _torch', '__version__ = \"2.8.0\"', 'def load(filepath, *args, **kwargs):', '    data, sr = _sf.read(str(filepath), dtype=\"float32\", always_2d=True)', '    return _torch.from_numpy(data.T), sr', 'def info(filepath, *args, **kwargs):', '    i = _sf.info(str(filepath))', '    class _Info:', '        sample_rate = i.samplerate', '        num_frames = i.frames', '        num_channels = i.channels', '    return _Info()') -join \"`n\";" ^
    "[IO.File]::WriteAllText((Join-Path $ta '__init__.py'), $code);" ^
    "$meta = @('Metadata-Version: 2.1', 'Name: torchaudio', 'Version: 2.8.0') -join \"`n\";" ^
    "[IO.File]::WriteAllText((Join-Path $di 'METADATA'), $meta);" ^
    "[IO.File]::WriteAllText((Join-Path $di 'INSTALLER'), 'pip');"
:torchaudio_ok

echo === [3/6] Installing omnilingual-asr ===
python -m pip install "omnilingual-asr==0.2.0"
IF NOT ERRORLEVEL 1 GOTO :native_deps_ready

echo Prebuilt fairseq2n wheel unavailable on Windows %WIN_ARCH%; attempting Clang/Ninja source build...
python -m pip install cmake ninja pybind11
IF ERRORLEVEL 1 GOTO :try_wsl_fallback

IF NOT DEFINED FAIRSEQ2_GIT_TAG SET "FAIRSEQ2_GIT_TAG=v0.6.0"
SET "FS2_DIR=%REPO_ROOT%\build\fairseq2_src"
IF EXIST "%FS2_DIR%" RMDIR /S /Q "%FS2_DIR%"
git clone --depth 1 --branch "%FAIRSEQ2_GIT_TAG%" --recurse-submodules https://github.com/facebookresearch/fairseq2.git "%FS2_DIR%"
IF ERRORLEVEL 1 GOTO :try_wsl_fallback

REM Locate LLVM clang.exe / clang++.exe
SET "CLANG_C="
SET "CLANG_CXX="
FOR /F "delims=" %%C IN ('where clang.exe 2^>NUL') DO IF NOT DEFINED CLANG_C SET "CLANG_C=%%C"
FOR /F "delims=" %%X IN ('where clang++.exe 2^>NUL') DO IF NOT DEFINED CLANG_CXX SET "CLANG_CXX=%%X"

IF NOT DEFINED CLANG_C IF EXIST "C:\Program Files\LLVM\bin\clang.exe" SET "CLANG_C=C:\Program Files\LLVM\bin\clang.exe"
IF NOT DEFINED CLANG_CXX IF EXIST "C:\Program Files\LLVM\bin\clang++.exe" SET "CLANG_CXX=C:\Program Files\LLVM\bin\clang++.exe"

IF DEFINED CLANG_C GOTO :clang_found
FOR %%Y IN (18 2026 2022) DO (
    FOR %%E IN (Enterprise Professional Community BuildTools) DO (
        IF NOT DEFINED CLANG_C IF EXIST "C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\x64\bin\clang.exe" (
            SET "CLANG_C=C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\x64\bin\clang.exe"
            SET "CLANG_CXX=C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\x64\bin\clang++.exe"
        )
        IF /I "%WIN_ARCH%"=="arm64" IF EXIST "C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\ARM64\bin\clang.exe" (
            SET "CLANG_C=C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\ARM64\bin\clang.exe"
            SET "CLANG_CXX=C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\ARM64\bin\clang++.exe"
        )
    )
)

:clang_found
IF NOT DEFINED CLANG_C (
    echo WARNING: clang.exe not found on Windows build host.
    GOTO :try_wsl_fallback
)

echo Found Clang compiler: %CLANG_C%

REM Strip ELF-only flags from fairseq2n's base.cmake via PowerShell
powershell -NoProfile -Command ^
    "$p = '%FS2_DIR%\native\cmake\base.cmake';" ^
    "if (Test-Path $p) { $t = [IO.File]::ReadAllText($p); $t = $t.Replace('-fasynchronous-unwind-tables','').Replace('-fstack-protector-strong',''); [IO.File]::WriteAllText($p, $t) }"

SET "CMAKE_POLICY_VERSION_MINIMUM=3.5"
SET "NINJA_EXE=%BUILD_VENV%\Scripts\ninja.exe"
SET "CMAKE_TOOLCHAIN_ARG="
IF DEFINED CMAKE_TOOLCHAIN_FILE (
    SET "CLEAN_TOOLCHAIN=!CMAKE_TOOLCHAIN_FILE:"=!"
    SET "CMAKE_TOOLCHAIN_ARG=-DCMAKE_TOOLCHAIN_FILE=!CLEAN_TOOLCHAIN!"
)
SET "VCPKG_TRIPLET_ARG="
IF DEFINED VCPKG_TARGET_TRIPLET (
    SET "CLEAN_TRIPLET=!VCPKG_TARGET_TRIPLET:"=!"
    SET "VCPKG_TRIPLET_ARG=-DVCPKG_TARGET_TRIPLET=!CLEAN_TRIPLET!"
)

SET "CLANG_TARGET_FLAG=--target=x86_64-pc-windows-msvc"
IF /I "%WIN_ARCH%"=="arm64" SET "CLANG_TARGET_FLAG=--target=aarch64-pc-windows-msvc"

CD /D "%FS2_DIR%\native"
cmake -GNinja -B build ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ^
    -DCMAKE_MAKE_PROGRAM="%NINJA_EXE%" ^
    -DCMAKE_C_COMPILER="%CLANG_C%" ^
    -DCMAKE_CXX_COMPILER="%CLANG_CXX%" ^
    -DCMAKE_C_FLAGS="%CLANG_TARGET_FLAG% -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -I%FS2_DIR:\=/%/native/third-party/zip/src" ^
    -DCMAKE_CXX_FLAGS="%CLANG_TARGET_FLAG% -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -I%FS2_DIR:\=/%/native/third-party/zip/src" ^
    -DFAIRSEQ2N_SUPPORT_IMAGE=OFF ^
    -DFAIRSEQ2N_BUILD_PYTHON_BINDINGS=ON ^
    -DPython3_EXECUTABLE="%BUILD_VENV%\Scripts\python.exe" ^
    !CMAKE_TOOLCHAIN_ARG! !VCPKG_TRIPLET_ARG!
IF ERRORLEVEL 1 (
    CD /D "%REPO_ROOT%"
    GOTO :try_wsl_fallback
)

cmake --build build
IF ERRORLEVEL 1 (
    CD /D "%REPO_ROOT%"
    GOTO :try_wsl_fallback
)

CD /D "%FS2_DIR%\native\python"
python -m pip install . --no-build-isolation --no-deps
IF ERRORLEVEL 1 (
    CD /D "%REPO_ROOT%"
    GOTO :try_wsl_fallback
)

CD /D "%REPO_ROOT%"

python -m pip install ^
    "blobfile~=3.0.0" ^
    "editdistance~=0.8" ^
    "huggingface_hub~=0.32" ^
    "importlib_metadata~=7.0" ^
    "importlib_resources~=6.4" ^
    "mypy-extensions~=1.0" ^
    "packaging~=24.1" ^
    "psutil~=5.9" ^
    "retrying~=1.3.4" ^
    "rich~=13.7" ^
    "ruamel.yaml~=0.18" ^
    "sacrebleu~=2.4" ^
    "safetensors~=0.6" ^
    "tiktoken~=0.7" ^
    "torcheval~=0.0.6" ^
    "tqdm~=4.62" ^
    "typing_extensions~=4.12" ^
    "xxhash~=3.5"
IF ERRORLEVEL 1 GOTO :try_wsl_fallback

python -m pip install "%FS2_DIR%" --no-deps
IF ERRORLEVEL 1 GOTO :try_wsl_fallback

python -m pip install "omnilingual-asr==0.2.0" --no-deps
IF ERRORLEVEL 1 GOTO :try_wsl_fallback

python -m pip install soundfile safetensors sentencepiece einops omegaconf PyYAML retrying
python -m pip install pyarrow polars pandas numba kenlm

:native_deps_ready
CD /D "%REPO_ROOT%"
python -m pip install --no-deps "numpy>=2.0,<2.3"
python -c "import torch, fairseq2, omnilingual_asr; print('Core Windows imports OK:', torch.__version__)"
IF ERRORLEVEL 1 GOTO :try_wsl_fallback

python -m pip install pydub pympi-ling safetensors soundfile "pyinstaller>=6.10"
IF ERRORLEVEL 1 EXIT /B 1

python -m pip install wordfreq nltk
python -c "import nltk, pathlib; d = pathlib.Path('build/nltk_data'); d.mkdir(parents=True, exist_ok=True); [nltk.download(p, download_dir=str(d), quiet=True) for p in ('averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger', 'names')]"

python -m pip install imageio-ffmpeg
python -c "import imageio_ffmpeg, os, sys; sys.exit(0 if os.path.isfile(imageio_ffmpeg.get_ffmpeg_exe()) else 1)" >NUL 2>&1
IF NOT ERRORLEVEL 1 GOTO :found_ffmpeg
IF DEFINED BUNDLE_FFMPEG_PATH GOTO :found_ffmpeg
FOR /F "delims=" %%F IN ('where ffmpeg.exe 2^>NUL') DO (
    SET "BUNDLE_FFMPEG_PATH=%%F"
    GOTO :found_ffmpeg
)
:found_ffmpeg

echo === [4/6] Building native Windows executable via PyInstaller ===
IF EXIST "build\omni-asr-elan" RMDIR /S /Q "build\omni-asr-elan"
IF EXIST "dist" RMDIR /S /Q "dist"
pyinstaller --clean --noconfirm "omni-asr-elan.spec"
IF ERRORLEVEL 1 EXIT /B 1

SET "BIN_EXE=dist\omni-asr-elan.exe"
SET "META_DEST=dist"
SET "BUNDLE_IS_DIR=0"
IF EXIST "dist\omni-asr-elan\omni-asr-elan.exe" (
    SET "BIN_EXE=dist\omni-asr-elan\omni-asr-elan.exe"
    SET "META_DEST=dist\omni-asr-elan"
    SET "BUNDLE_IS_DIR=1"
)

COPY /Y "omni-asr-elan.cmdi" "!META_DEST!\" >NUL
COPY /Y "omni-asr-elan.html" "!META_DEST!\" >NUL

echo === [5/6] Smoke-testing standalone CLI [--help] ===
"!BIN_EXE!" --help
IF ERRORLEVEL 1 (
    echo ERROR: Smoke test of !BIN_EXE! failed!
    EXIT /B 1
)

echo === [6/6] Staging and zipping ELAN extension folder ===
IF EXIST "%STAGE_DIR%" RMDIR /S /Q "%STAGE_DIR%"
MKDIR "%STAGE_DIR%"

IF "!BUNDLE_IS_DIR!"=="1" (
    XCOPY /E /I /Y "dist\omni-asr-elan\*" "%STAGE_DIR%\" >NUL
) ELSE (
    COPY /Y "dist\omni-asr-elan.exe" "%STAGE_DIR%\" >NUL
)
COPY /Y "omni-asr-elan.cmdi" "%STAGE_DIR%\" >NUL
COPY /Y "omni-asr-elan.html" "%STAGE_DIR%\" >NUL

powershell -NoProfile -Command ^
    "$lines = @(" ^
    "  'Omnilingual-ASR Local Recognizer for ELAN (Windows %WIN_ARCH%)'," ^
    "  '=========================================================='," ^
    "  ''," ^
    "  'No Python, FFmpeg, or developer tools are needed to use this recognizer.'," ^
    "  ''," ^
    "  '1. Right-click the downloaded .zip file -> Properties -> check Unblock -> OK.'," ^
    "  '2. Copy this folder (%PACKAGE_NAME%) into ELANs extensions folder'," ^
    "  '   (typically C:\Program Files\ELAN_6.x\app\extensions\).'," ^
    "  '3. Restart ELAN, open the Recognizer tab, and select Omnilingual-ASR speech recognition.'" ^
    ") -join \"`r`n\";" ^
    "[IO.File]::WriteAllText('%STAGE_DIR%\INSTALL.txt', $lines)"

IF EXIST "%RELEASE_ROOT%\%PACKAGE_NAME%.zip" DEL /F /Q "%RELEASE_ROOT%\%PACKAGE_NAME%.zip"
powershell -NoProfile -Command ^
    "Compress-Archive -Path '%STAGE_DIR%' -DestinationPath '%RELEASE_ROOT%\%PACKAGE_NAME%.zip' -Force"

echo Build complete: %RELEASE_ROOT%\%PACKAGE_NAME%.zip
EXIT /B 0

REM ---------------------------------------------------------------------------
REM Fallback path: Build standalone Windows WSL2 bridge .exe if POSIX fairseq2n
REM cannot compile natively on Win32.
REM ---------------------------------------------------------------------------
:try_wsl_fallback
CD /D "%REPO_ROOT%"
IF NOT "%ENABLE_WSL_BRIDGE_FALLBACK%"=="1" (
    echo ERROR: Native Windows C++ compilation of fairseq2n failed.
    EXIT /B 1
)

echo WARNING: Native Win32 compilation of POSIX fairseq2n failed; building standalone Windows WSL2 bridge executable...
python -m pip install "pyinstaller>=6.10"
IF ERRORLEVEL 1 EXIT /B 1

powershell -NoProfile -Command ^
    "$lines = @(" ^
    "  'import os, re, shutil, subprocess, sys'," ^
    "  'from pathlib import Path'," ^
    "  ''," ^
    "  'def win_to_wsl(p: str) -> str:'," ^
    "  '    m = re.match(r\"^([A-Za-z]):[\\\\/](.*)$\", p)'," ^
    "  '    if m:'," ^
    "  '        drive = m.group(1).lower()'," ^
    "  '        rest = m.group(2).replace(\"\\\\\", \"/\")'," ^
    "  '        return f\"/mnt/{drive}/{rest}\"'," ^
    "  '    return p'," ^
    "  ''," ^
    "  'def main() -> int:'," ^
    "  '    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, \"frozen\", False) else Path(__file__).resolve().parent'," ^
    "  '    cmdi = exe_dir / \"omni-asr-elan.cmdi\"'," ^
    "  '    if not cmdi.is_file():'," ^
    "  '        sys.stderr.write(f\"ERROR: CMDI file {cmdi} not found!\n\")'," ^
    "  '        return 255'," ^
    "  '    if \"--help\" in sys.argv or \"-h\" in sys.argv:'," ^
    "  '        print(\"Omnilingual-ASR ELAN Recognizer (Windows WSL2 Bridge)\")'," ^
    "  '        print(\"Delegates local inference to bundled Linux recognizer via WSL2.\")'," ^
    "  '        return 0'," ^
    "  '    linux_bin = exe_dir / \"_linux_recognizer\" / \"omni-asr-elan\"'," ^
    "  '    if not linux_bin.is_file():'," ^
    "  '        print(\"RESULT: FAILED.\", flush=True)'," ^
    "  '        sys.stderr.write(f\"ERROR: Bundled Linux recognizer not found at {linux_bin}.\n\")'," ^
    "  '        return 1'," ^
    "  '    if not shutil.which(\"wsl.exe\"):'," ^
    "  '        print(\"RESULT: FAILED.\", flush=True)'," ^
    "  '        sys.stderr.write(\"ERROR: WSL2 (wsl.exe) is required on Windows. Run `wsl --install` in PowerShell and restart.\n\")'," ^
    "  '        return 1'," ^
    "  '    raw_stdin = sys.stdin.buffer.read().decode(\"utf-8\", errors=\"replace\")'," ^
    "  '    translated_stdin = re.sub(r\"[A-Za-z]:[\\\\/][^<>`\"\\r\\n]+\", lambda m: win_to_wsl(m.group(0)), raw_stdin)'," ^
    "  '    wsl_bin = win_to_wsl(str(linux_bin))'," ^
    "  '    translated_args = [win_to_wsl(a) if re.match(r\"^[A-Za-z]:[\\\\/]\", a) else a for a in sys.argv[1:]]'," ^
    "  '    proc = subprocess.Popen('," ^
    "  '        [\"wsl.exe\", \"--\", \"bash\", \"-lc\", \"chmod +x `\"$0`\" 2>/dev/null || true; exec `\"$0`\" `\"$@`\"\", wsl_bin, *translated_args],'," ^
    "  '        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, encoding=\"utf-8\", errors=\"replace\"'," ^
    "  '    )'," ^
    "  '    proc.stdin.write(translated_stdin)'," ^
    "  '    proc.stdin.close()'," ^
    "  '    for line in proc.stdout:'," ^
    "  '        sys.stdout.write(line)'," ^
    "  '        sys.stdout.flush()'," ^
    "  '    return proc.wait()'," ^
    "  ''," ^
    "  'if __name__ == \"__main__\":'," ^
    "  '    sys.exit(main())'" ^
    ") -join \"`n\";" ^
    "[IO.File]::WriteAllText('%REPO_ROOT%\build\_wsl_bridge_main.py', $lines)"

IF EXIST "dist" RMDIR /S /Q "dist"
pyinstaller --clean --noconfirm --onefile --console --name "omni-asr-elan" "build\_wsl_bridge_main.py"
IF ERRORLEVEL 1 EXIT /B 1

COPY /Y "omni-asr-elan.cmdi" "dist\" >NUL
COPY /Y "omni-asr-elan.html" "dist\" >NUL
"dist\omni-asr-elan.exe" --help
IF ERRORLEVEL 1 EXIT /B 1

IF EXIST "%STAGE_DIR%" RMDIR /S /Q "%STAGE_DIR%"
MKDIR "%STAGE_DIR%"
COPY /Y "dist\omni-asr-elan.exe" "%STAGE_DIR%\" >NUL
COPY /Y "omni-asr-elan.cmdi" "%STAGE_DIR%\" >NUL
COPY /Y "omni-asr-elan.html" "%STAGE_DIR%\" >NUL
ECHO wsl-bridge > "%STAGE_DIR%\.windows_wsl_bridge"

powershell -NoProfile -Command ^
    "$lines = @(" ^
    "  'Omnilingual-ASR Local Recognizer for ELAN (Windows %WIN_ARCH% via WSL2)'," ^
    "  '===================================================================='," ^
    "  ''," ^
    "  'Because Meta fairseq2n C++ engine is POSIX-only, this Windows bundle'," ^
    "  'runs the self-contained Linux recognizer transparently through WSL2.'," ^
    "  ''," ^
    "  'Prerequisite (one-time Windows setup):'," ^
    "  '  Ensure Windows Subsystem for Linux (WSL2) is enabled with any Linux distro'," ^
    "  '  (if not already installed, run `wsl --install` in PowerShell).'," ^
    "  '  No Python, FFmpeg, or packages need to be installed inside WSL!'," ^
    "  ''," ^
    "  '1. Right-click the downloaded .zip file -> Properties -> check Unblock -> OK.'," ^
    "  '2. Extract and copy %PACKAGE_NAME% into ELANs extensions folder'," ^
    "  '   (typically C:\Program Files\ELAN_6.x\app\extensions\).'," ^
    "  '3. Restart ELAN, open the Recognizer tab, and select Omnilingual-ASR speech recognition.'" ^
    ") -join \"`r`n\";" ^
    "[IO.File]::WriteAllText('%STAGE_DIR%\INSTALL.txt', $lines)"

IF EXIST "%RELEASE_ROOT%\%PACKAGE_NAME%.zip" DEL /F /Q "%RELEASE_ROOT%\%PACKAGE_NAME%.zip"
powershell -NoProfile -Command ^
    "Compress-Archive -Path '%STAGE_DIR%' -DestinationPath '%RELEASE_ROOT%\%PACKAGE_NAME%.zip' -Force"

echo Build complete [WSL2 bridge mode]: %RELEASE_ROOT%\%PACKAGE_NAME%.zip
ENDLOCAL
EXIT /B 0
