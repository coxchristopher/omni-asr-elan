@echo off
:: Build a standalone, zero-dependency ELAN recognizer bundle (`omni-asr-elan.exe`)
:: for Windows x64 (Intel/AMD) or Windows arm64 (Snapdragon / Copilot+ PC).

SETLOCAL EnableDelayedExpansion
CD /D "%~dp0"

:: Detect native Windows architecture (AMD64 vs ARM64)
SET "WIN_ARCH=x64"
IF /I "%PROCESSOR_ARCHITECTURE%"=="ARM64" SET "WIN_ARCH=arm64"
IF /I "%TARGET_WIN_ARCH%"=="arm64" SET "WIN_ARCH=arm64"
IF /I "%TARGET_WIN_ARCH%"=="x64" SET "WIN_ARCH=x64"

SET "BUILD_VENV=%CD%\.venv-pyinstaller-build"
SET "PACKAGE_NAME=omni-asr-elan-windows-%WIN_ARCH%"
SET "RELEASE_ROOT=%CD%\release"
SET "STAGE_DIR=%RELEASE_ROOT%\%PACKAGE_NAME%"

echo === [1/6] Creating isolated build venv (Windows %WIN_ARCH%) ===
IF EXIST "%BUILD_VENV%" RMDIR /S /Q "%BUILD_VENV%"

:: Python 3.11 has the broadest prebuilt wheel coverage across both win_amd64
:: and win_arm64 (including official PyTorch CPU win_arm64 wheels).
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
:: Pin torch==2.8.0 where available (win_amd64) so C++17 headers match fairseq2 v0.6.0;
:: fall back to latest CPU wheel on win_arm64 if 2.8.0 has no win_arm64 wheel.
IF NOT "%USE_CUDA%"=="1" (
    python -m pip install "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cpu
    IF ERRORLEVEL 1 (
        echo PyTorch 2.8.0 unavailable for Windows %WIN_ARCH%; falling back to latest CPU wheel...
        python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
        IF ERRORLEVEL 1 EXIT /B 1
        python -m pip install torchaudio --index-url https://download.pytorch.org/whl/cpu
    )
)

python -m pip install "numpy>=2.0,<2.3"

echo === [3/6] Installing omnilingual-asr ===
python -m pip install "omnilingual-asr==0.2.0"
IF ERRORLEVEL 1 (
    echo Prebuilt fairseq2n wheel unavailable on Windows %WIN_ARCH%; attempting source build via CMake/Ninja...
    python -m pip install cmake ninja pybind11
    IF NOT DEFINED FAIRSEQ2_GIT_TAG SET "FAIRSEQ2_GIT_TAG=v0.6.0"
    IF EXIST "%TEMP%\fairseq2_src" RMDIR /S /Q "%TEMP%\fairseq2_src"
    git clone --depth 1 --branch "!FAIRSEQ2_GIT_TAG!" --recurse-submodules https://github.com/facebookresearch/fairseq2.git "%TEMP%\fairseq2_src"
    IF ERRORLEVEL 1 EXIT /B 1

    :: Ensure MSVC cl.exe is available on PATH before configuring CMake
    where cl.exe >NUL 2>&1
    IF ERRORLEVEL 1 (
        SET "VCVARS_BAT="
        SET "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
        IF EXIST "!VSWHERE!" (
            FOR /F "usebackq delims=" %%I IN (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) DO (
                IF EXIST "%%I\VC\Auxiliary\Build\vcvarsall.bat" SET "VCVARS_BAT=%%I\VC\Auxiliary\Build\vcvarsall.bat"
            )
        )
        IF NOT DEFINED VCVARS_BAT (
            FOR %%Y IN (18 2026 2022 2019) DO (
                FOR %%E IN (Enterprise Professional Community BuildTools) DO (
                    IF EXIST "C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Auxiliary\Build\vcvarsall.bat" SET "VCVARS_BAT=C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Auxiliary\Build\vcvarsall.bat"
                    IF EXIST "C:\Program Files (x86)\Microsoft Visual Studio\%%Y\%%E\VC\Auxiliary\Build\vcvarsall.bat" SET "VCVARS_BAT=C:\Program Files (x86)\Microsoft Visual Studio\%%Y\%%E\VC\Auxiliary\Build\vcvarsall.bat"
                )
            )
        )
        IF DEFINED VCVARS_BAT (
            IF /I "%WIN_ARCH%"=="arm64" (
                CALL "!VCVARS_BAT!" arm64
            ) ELSE (
                CALL "!VCVARS_BAT!" x64
            )
        )
    )

    where cl.exe >NUL 2>&1
    IF ERRORLEVEL 1 (
        echo ERROR: MSVC cl.exe was not found on PATH; cannot compile fairseq2n from source on Windows.
        EXIT /B 1
    )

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

    :: Disable FAIRSEQ2N_SUPPORT_IMAGE so libpng/zlib/jpeg_turbo aren't required for ASR,
    :: and enable C++20 in case Win ARM64 fell back to PyTorch >=2.10 headers.
    PUSHD "%TEMP%\fairseq2_src\native"
    cmake -GNinja -B build ^
        -DCMAKE_BUILD_TYPE=Release ^
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ^
        -DCMAKE_CXX_STANDARD=20 ^
        -DCMAKE_MAKE_PROGRAM="!NINJA_EXE!" ^
        -DCMAKE_C_COMPILER=cl ^
        -DCMAKE_CXX_COMPILER=cl ^
        -DFAIRSEQ2N_SUPPORT_IMAGE=OFF ^
        -DFAIRSEQ2N_BUILD_PYTHON_BINDINGS=ON ^
        -DPython3_EXECUTABLE="%BUILD_VENV%\Scripts\python.exe" ^
        !CMAKE_TOOLCHAIN_ARG! !VCPKG_TRIPLET_ARG!
    cmake --build build
    IF ERRORLEVEL 1 (
        POPD
        echo ERROR: Native Windows C++ compilation of fairseq2n failed.
        EXIT /B 1
    )
    CD python
    python -m pip install . --no-build-isolation --no-deps
    IF ERRORLEVEL 1 (
        POPD
        EXIT /B 1
    )
    POPD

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

    python -m pip install "%TEMP%\fairseq2_src" --no-deps
    python -m pip install "omnilingual-asr==0.2.0" --no-deps
    python -m pip install pyarrow polars pandas numba kenlm soundfile safetensors sentencepiece einops omegaconf PyYAML retrying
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

:: Install imageio-ffmpeg if a wheel exists for this architecture; otherwise use
:: a pre-staged BUNDLE_FFMPEG_PATH or system ffmpeg.exe.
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
IF EXIST "build" RMDIR /S /Q "build"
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

:: Copy CMDI/HTML alongside the built .exe BEFORE running the --help smoke test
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
