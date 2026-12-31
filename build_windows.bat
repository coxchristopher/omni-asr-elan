@echo off
:: Build a standalone, zero-dependency ELAN recognizer bundle (`omni-asr-elan.exe`)
:: for Windows x64 (Intel/AMD) or Windows arm64 (Snapdragon / Copilot+ PC).

SETLOCAL EnableDelayedExpansion
CD /D "%~dp0"
SET "REPO_ROOT=%CD%"

:: Detect native Windows architecture (AMD64 vs ARM64)
SET "WIN_ARCH=x64"
IF /I "%PROCESSOR_ARCHITECTURE%"=="ARM64" SET "WIN_ARCH=arm64"
IF /I "%TARGET_WIN_ARCH%"=="arm64" SET "WIN_ARCH=arm64"
IF /I "%TARGET_WIN_ARCH%"=="x64" SET "WIN_ARCH=x64"

SET "BUILD_VENV=%REPO_ROOT%\.venv-pyinstaller-build"
SET "PACKAGE_NAME=omni-asr-elan-windows-%WIN_ARCH%"
SET "RELEASE_ROOT=%REPO_ROOT%\release"
SET "STAGE_DIR=%RELEASE_ROOT%\%PACKAGE_NAME%"

echo === [1/6] Creating isolated build venv (Windows %WIN_ARCH%) ===
IF EXIST "%BUILD_VENV%" RMDIR /S /Q "%BUILD_VENV%"

python -m venv "%BUILD_VENV%"
IF ERRORLEVEL 1 (
    py -3.11 -m venv "%BUILD_VENV%"
    IF ERRORLEVEL 1 (
        echo ERROR: Python 3.11/3.12 not found on build machine.
        EXIT /B 1
    )
)

CALL "%BUILD_VENV%\Scripts\activate.bat"
python -c "import platform, sys; print('Python:', sys.version, 'Arch:', platform.machine())"
python -m pip install --upgrade pip wheel setuptools packaging

echo === [2/6] Installing PyTorch (%WIN_ARCH%) ===
:: Install torch==2.8.0 separately from torchaudio so win_arm64 keeps torch 2.8.0+cpu
:: even though PyTorch does not publish a win_arm64 wheel for torchaudio.
IF NOT "%USE_CUDA%"=="1" (
    python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
    IF ERRORLEVEL 1 (
        echo PyTorch 2.8.0 unavailable for Windows %WIN_ARCH%; falling back to latest CPU wheel...
        python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
        IF ERRORLEVEL 1 EXIT /B 1
    )
    python -m pip install "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cpu
    IF ERRORLEVEL 1 (
        echo Note: Prebuilt torchaudio==2.8.0 unavailable on Windows %WIN_ARCH%; installing soundfile-backed torchaudio shim if needed.
    )
)

python -m pip install "numpy>=2.0,<2.3" soundfile

:: If torchaudio has no wheel on Windows ARM64, provide a minimal soundfile-backed
:: torchaudio compatibility package in site-packages so omnilingual-asr imports cleanly.
python -c "import torchaudio" >NUL 2>&1
IF ERRORLEVEL 1 (
    python -c "import pathlib, site; sp = pathlib.Path(site.getsitepackages()[0]) / 'torchaudio'; sp.mkdir(parents=True, exist_ok=True); (sp / '__init__.py').write_text('import soundfile as _sf, torch as _torch\n__version__ = \"2.8.0\"\ndef load(filepath, *args, **kwargs):\n    data, sr = _sf.read(str(filepath), dtype=\"float32\", always_2d=True)\n    return _torch.from_numpy(data.T), sr\ndef info(filepath, *args, **kwargs):\n    i = _sf.info(str(filepath))\n    class _Info:\n        sample_rate = i.samplerate\n        num_frames = i.frames\n        num_channels = i.channels\n    return _Info()\n', encoding='utf-8')"
)

echo === [3/6] Installing omnilingual-asr ===
SET "NATIVE_WIN_OK=1"
python -m pip install "omnilingual-asr==0.2.0"
IF ERRORLEVEL 1 (
    echo Prebuilt fairseq2n wheel unavailable on Windows %WIN_ARCH%; attempting Clang/Ninja source build...
    python -m pip install cmake ninja pybind11
    IF NOT DEFINED FAIRSEQ2_GIT_TAG SET "FAIRSEQ2_GIT_TAG=v0.6.0"
    SET "FS2_DIR=%REPO_ROOT%\build\fairseq2_src"
    IF EXIST "!FS2_DIR!" RMDIR /S /Q "!FS2_DIR!"
    IF NOT EXIST "%REPO_ROOT%\build" MKDIR "%REPO_ROOT%\build"
    git clone --depth 1 --branch "!FAIRSEQ2_GIT_TAG!" --recurse-submodules https://github.com/facebookresearch/fairseq2.git "!FS2_DIR!"
    IF ERRORLEVEL 1 EXIT /B 1

    :: Locate LLVM clang.exe / clang++.exe (required by fairseq2n's cmake/base.cmake,
    :: which rejects cl.exe with "fairseq2n supports only GCC and Clang toolchains!").
    SET "CLANG_C="
    SET "CLANG_CXX="
    FOR /F "delims=" %%C IN ('where clang.exe 2^>NUL') DO (
        IF NOT DEFINED CLANG_C SET "CLANG_C=%%C"
    )
    FOR /F "delims=" %%X IN ('where clang++.exe 2^>NUL') DO (
        IF NOT DEFINED CLANG_CXX SET "CLANG_CXX=%%X"
    )
    IF NOT DEFINED CLANG_C (
        IF EXIST "C:\Program Files\LLVM\bin\clang.exe" (
            SET "CLANG_C=C:\Program Files\LLVM\bin\clang.exe"
            SET "CLANG_CXX=C:\Program Files\LLVM\bin\clang++.exe"
        )
    )
    IF NOT DEFINED CLANG_C (
        FOR %%Y IN (18 2026 2022) DO (
            FOR %%E IN (Enterprise Professional Community BuildTools) DO (
                IF EXIST "C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\x64\bin\clang.exe" (
                    SET "CLANG_C=C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\x64\bin\clang.exe"
                    SET "CLANG_CXX=C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\x64\bin\clang++.exe"
                )
                IF /I "%WIN_ARCH%"=="arm64" (
                    IF EXIST "C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\ARM64\bin\clang.exe" (
                        SET "CLANG_C=C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\ARM64\bin\clang.exe"
                        SET "CLANG_CXX=C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Tools\Llvm\ARM64\bin\clang++.exe"
                    )
                )
            )
        )
    )

    :: Patch ELF-only flags (-fasynchronous-unwind-tables / -fstack-protector-strong) out of
    :: fairseq2n's cmake/base.cmake when Clang compiles for the Windows MSVC target.
    python -c "import pathlib; p = pathlib.Path(r'!FS2_DIR!\native\cmake\base.cmake'); t = p.read_text(encoding='utf-8'); t = t.replace('-fasynchronous-unwind-tables', '').replace('-fstack-protector-strong', ''); p.write_text(t, encoding='utf-8')"

    SET "CMAKE_POLICY_VERSION_MINIMUM=3.5"
    SET "NINJA_EXE=%BUILD_VENV%\Scripts\ninja.exe"
    SET "CMAKE_TOOLCHAIN_ARG="
    IF DEFINED CMAKE_TOOLCHAIN_FILE (
        SET "CLEAN_TOOLCHAIN=%CMAKE_TOOLCHAIN_FILE:"=%"
        SET "CMAKE_TOOLCHAIN_ARG=-DCMAKE_TOOLCHAIN_FILE=!CLEAN_TOOLCHAIN!"
    )
    SET "VCPKG_TRIPLET_ARG="
    IF DEFINED VCPKG_TARGET_TRIPLET (
        SET "CLEAN_TRIPLET=%VCPKG_TARGET_TRIPLET:"=%"
        SET "VCPKG_TRIPLET_ARG=-DVCPKG_TARGET_TRIPLET=!CLEAN_TRIPLET!"
    )

    SET "CLANG_TARGET_FLAG="
    IF /I "%WIN_ARCH%"=="arm64" (
        SET "CLANG_TARGET_FLAG=--target=aarch64-pc-windows-msvc"
    ) ELSE (
        SET "CLANG_TARGET_FLAG=--target=x86_64-pc-windows-msvc"
    )

    IF DEFINED CLANG_C (
        echo Using Clang toolchain: "!CLANG_C!" / "!CLANG_CXX!" ^(!CLANG_TARGET_FLAG!^)
        CD /D "!FS2_DIR!\native"
        cmake -GNinja -B build ^
            -DCMAKE_BUILD_TYPE=Release ^
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ^
            -DCMAKE_MAKE_PROGRAM="!NINJA_EXE!" ^
            -DCMAKE_C_COMPILER="!CLANG_C!" ^
            -DCMAKE_CXX_COMPILER="!CLANG_CXX!" ^
            -DCMAKE_C_FLAGS="!CLANG_TARGET_FLAG! -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX" ^
            -DCMAKE_CXX_FLAGS="!CLANG_TARGET_FLAG! -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -EHsc" ^
            -DFAIRSEQ2N_SUPPORT_IMAGE=OFF ^
            -DFAIRSEQ2N_BUILD_PYTHON_BINDINGS=ON ^
            -DPython3_EXECUTABLE="%BUILD_VENV%\Scripts\python.exe" ^
            !CMAKE_TOOLCHAIN_ARG! !VCPKG_TRIPLET_ARG!
        IF ERRORLEVEL 1 (
            SET "NATIVE_WIN_OK=0"
        ) ELSE (
            cmake --build build
            IF ERRORLEVEL 1 (
                SET "NATIVE_WIN_OK=0"
            ) ELSE (
                CD /D "!FS2_DIR!\native\python"
                python -m pip install . --no-build-isolation --no-deps
                IF ERRORLEVEL 1 SET "NATIVE_WIN_OK=0"
            )
        )
        CD /D "%REPO_ROOT%"
    ) ELSE (
        echo WARNING: clang.exe not found on Windows build host.
        SET "NATIVE_WIN_OK=0"
    )

    IF "!NATIVE_WIN_OK!"=="1" (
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

        python -m pip install "!FS2_DIR!" --no-deps
        python -m pip install "omnilingual-asr==0.2.0" --no-deps
        python -m pip install soundfile safetensors sentencepiece einops omegaconf PyYAML retrying
        :: pyarrow/numba/kenlm may not have prebuilt wheels on win_arm64; install best-effort
        python -m pip install pyarrow polars pandas numba kenlm
    )
)

CD /D "%REPO_ROOT%"

:: ---------------------------------------------------------------------------
:: Fallback: If fairseq2n's POSIX C++ codebase cannot compile natively on Win32
:: and ENABLE_WSL_BRIDGE_FALLBACK=1 is set, build a lightweight native Windows
:: `omni-asr-elan.exe` WSL2 bridge launcher so Windows 10/11 ELAN users can
:: run the bundled standalone Linux recognizer transparently via WSL2.
:: ---------------------------------------------------------------------------
IF "!NATIVE_WIN_OK!"=="0" (
    IF "%ENABLE_WSL_BRIDGE_FALLBACK%"=="1" (
        echo WARNING: Native Win32 compilation of POSIX fairseq2n failed; building standalone Windows WSL2 bridge executable...
        python -m pip install "pyinstaller>=6.10"
        IF ERRORLEVEL 1 EXIT /B 1

        IF NOT EXIST "build" MKDIR "build"
        python -c "import pathlib; pathlib.Path('build/_wsl_bridge_main.py').write_text('''import os, re, shutil, subprocess, sys, tempfile\nfrom pathlib import Path\n\ndef win_to_wsl(p: str) -> str:\n    m = re.match(r'^([A-Za-z]):[\\\\/](.*)$', p)\n    if m:\n        drive = m.group(1).lower()\n        rest = m.group(2).replace('\\\\', '/')\n        return f'/mnt/{drive}/{rest}'\n    return p\n\ndef wsl_to_win(p: str) -> str:\n    m = re.match(r'^/mnt/([a-z])/(.*)$', p)\n    if m:\n        drive = m.group(1).upper()\n        rest = m.group(2).replace('/', '\\\\')\n        return f'{drive}:\\\\{rest}'\n    return p\n\ndef main() -> int:\n    exe_dir = Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent\n    cmdi = exe_dir / 'omni-asr-elan.cmdi'\n    if not cmdi.is_file():\n        sys.stderr.write(f\"ERROR: CMDI file '{cmdi}' not found!\\n\")\n        return 255\n    if '--help' in sys.argv or '-h' in sys.argv:\n        print('Omnilingual-ASR ELAN Recognizer (Windows WSL2 Bridge)')\n        print('Delegates local inference to bundled Linux recognizer via Windows Subsystem for Linux (WSL2).')\n        return 0\n    linux_bin = exe_dir / '_linux_recognizer' / 'omni-asr-elan'\n    if not linux_bin.is_file():\n        print('RESULT: FAILED.', flush=True)\n        sys.stderr.write(f'ERROR: Bundled Linux recognizer not found at {linux_bin}.\\n')\n        return 1\n    if not shutil.which('wsl.exe'):\n        print('RESULT: FAILED.', flush=True)\n        sys.stderr.write('ERROR: Windows Subsystem for Linux (wsl.exe) is required on Windows. Run `wsl --install` in PowerShell and restart.\\n')\n        return 1\n    raw_stdin = sys.stdin.buffer.read().decode('utf-8', errors='replace')\n    # Translate Windows drive paths inside ELAN parameter XML to /mnt/<drive>/...\n    def _repl_xml_path(match):\n        return win_to_wsl(match.group(0))\n    translated_stdin = re.sub(r'[A-Za-z]:[\\\\/][^<>\"\\r\\n]+', _repl_xml_path, raw_stdin)\n    wsl_bin = win_to_wsl(str(linux_bin))\n    translated_args = [win_to_wsl(a) if re.match(r'^[A-Za-z]:[\\\\/]', a) else a for a in sys.argv[1:]]\n    proc = subprocess.Popen(\n        ['wsl.exe', '--', 'bash', '-lc', 'chmod +x \"$0\" 2>/dev/null || true; exec \"$0\" \"$@\"', wsl_bin, *translated_args],\n        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, encoding='utf-8', errors='replace'\n    )\n    assert proc.stdin is not None and proc.stdout is not None\n    proc.stdin.write(translated_stdin)\n    proc.stdin.close()\n    for line in proc.stdout:\n        sys.stdout.write(line)\n        sys.stdout.flush()\n    return proc.wait()\n\nif __name__ == '__main__':\n    sys.exit(main())\n''', encoding='utf-8')"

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

        (
        echo Omnilingual-ASR Local Recognizer for ELAN ^(Windows %WIN_ARCH% via WSL2^)
        echo ====================================================================
        echo.
        echo Because Meta's fairseq2n C++ engine is POSIX-only, this Windows bundle
        echo runs the self-contained Linux recognizer transparently through WSL2.
        echo.
        echo Prerequisite ^(one-time Windows setup^):
        echo   Ensure Windows Subsystem for Linux ^(WSL2^) is enabled with any Linux distro
        echo   ^(if not already installed, run `wsl --install` in PowerShell^).
        echo   No Python, FFmpeg, or packages need to be installed inside WSL!
        echo.
        echo 1. Right-click the downloaded .zip file -> Properties -> check "Unblock" -> OK.
        echo 2. Extract and copy "%PACKAGE_NAME%" into ELAN's "extensions" folder
        echo    ^(typically C:\Program Files\ELAN_6.x\app\extensions\^).
        echo 3. Restart ELAN, open the "Recognizer" tab, and select:
        echo    "Omnilingual-ASR speech recognition".
        ) > "%STAGE_DIR%\INSTALL.txt"

        IF EXIST "%RELEASE_ROOT%\%PACKAGE_NAME%.zip" DEL /F /Q "%RELEASE_ROOT%\%PACKAGE_NAME%.zip"
        powershell -NoProfile -Command ^
            "Compress-Archive -Path '%STAGE_DIR%' -DestinationPath '%RELEASE_ROOT%\%PACKAGE_NAME%.zip' -Force"
        echo Build complete ^(WSL2 bridge mode^): %RELEASE_ROOT%\%PACKAGE_NAME%.zip
        EXIT /B 0
    ) ELSE (
        echo ERROR: Native Windows C++ compilation of fairseq2n failed.
        EXIT /B 1
    )
)

python -m pip install --no-deps "numpy>=2.0,<2.3"
python -c "import torch, fairseq2, omnilingual_asr; print('Core Windows imports OK:', torch.__version__)"
IF ERRORLEVEL 1 EXIT /B 1

python -m pip install ^
    pydub ^
    pympi-ling ^
    safetensors ^
    soundfile ^
    "pyinstaller>=6.10"
IF ERRORLEVEL 1 EXIT /B 1

python -m pip install wordfreq nltk
python -c "import nltk, pathlib; d = pathlib.Path('build/nltk_data'); d.mkdir(parents=True, exist_ok=True); [nltk.download(p, download_dir=str(d), quiet=True) for p in ('averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger', 'names')]"

python -m pip install imageio-ffmpeg
python -c "import imageio_ffmpeg, os, sys; sys.exit(0 if os.path.isfile(imageio_ffmpeg.get_ffmpeg_exe()) else 1)" >NUL 2>&1
IF ERRORLEVEL 1 (
    IF NOT DEFINED BUNDLE_FFMPEG_PATH (
        FOR /F "delims=" %%F IN ('where ffmpeg.exe 2^>NUL') DO (
            SET "BUNDLE_FFMPEG_PATH=%%F"
            GOTO :found_ffmpeg
        )
    )
)
:found_ffmpeg

echo === [4/6] Building executable via PyInstaller ===
IF EXIST "build\omni-asr-elan" RMDIR /S /Q "build\omni-asr-elan"
IF EXIST "dist" RMDIR /S /Q "dist"
pyinstaller --clean --noconfirm "omni-asr-elan.spec"
IF ERRORLEVEL 1 EXIT /B 1

IF EXIST "dist\omni-asr-elan\omni-asr-elan.exe" (
    SET "BIN_EXE=dist\omni-asr-elan\omni-asr-elan.exe"
    SET "META_DEST=dist\omni-asr-elan"
    SET "BUNDLE_IS_DIR=1"
) ELSE (
    SET "BIN_EXE=dist\omni-asr-elan.exe"
    SET "META_DEST=dist"
    SET "BUNDLE_IS_DIR=0"
)

COPY /Y "omni-asr-elan.cmdi" "!META_DEST!\" >NUL
COPY /Y "omni-asr-elan.html" "!META_DEST!\" >NUL

echo === [5/6] Smoke-testing standalone CLI (--help) ===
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

(
echo Omnilingual-ASR Local Recognizer for ELAN ^(Windows %WIN_ARCH%^)
echo ==========================================================
echo.
echo No Python, FFmpeg, or developer tools are needed to use this recognizer.
echo.
echo 1. Before extracting the downloaded .zip file, right-click the .zip file,
echo    choose "Properties", check "Unblock" ^(if shown^), and click OK.
echo.
echo 2. Copy this entire folder ^("%PACKAGE_NAME%"^) into ELAN's "extensions" folder
echo    ^(typically C:\Program Files\ELAN_6.x\app\extensions\^).
echo.
echo 3. Restart ELAN, open the "Recognizer" tab, and select:
echo    "Omnilingual-ASR speech recognition".
) > "%STAGE_DIR%\INSTALL.txt"

IF EXIST "%RELEASE_ROOT%\%PACKAGE_NAME%.zip" DEL /F /Q "%RELEASE_ROOT%\%PACKAGE_NAME%.zip"
powershell -NoProfile -Command ^
    "Compress-Archive -Path '%STAGE_DIR%' -DestinationPath '%RELEASE_ROOT%\%PACKAGE_NAME%.zip' -Force"

echo.
echo Build complete: %RELEASE_ROOT%\%PACKAGE_NAME%.zip
ENDLOCAL
