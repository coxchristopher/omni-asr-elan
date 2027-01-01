#!/usr/bin/env bash
#
# Build a standalone, zero-dependency ELAN recognizer bundle (`omni-asr-elan`)
# for macOS (arm64 or Intel x64) or Linux (x64 or arm64) using PyInstaller.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

RAW_OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
RAW_ARCH="$(uname -m)"

case "$RAW_OS" in
    darwin) OS_LABEL="macos" ;;
    linux)  OS_LABEL="linux" ;;
    *)      OS_LABEL="$RAW_OS" ;;
esac

case "$RAW_ARCH" in
    arm64|aarch64) ARCH_LABEL="arm64" ;;
    x86_64|amd64)  ARCH_LABEL="x64" ;;
    *)             ARCH_LABEL="$RAW_ARCH" ;;
esac

# Note: omnilingual-asr 0.2.x pins fairseq2<=0.6.0 and Python >=3.10,<3.13
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
BUILD_VENV="$SCRIPT_DIR/.venv-pyinstaller-build"
PACKAGE_NAME="omni-asr-elan-${OS_LABEL}-${ARCH_LABEL}"
RELEASE_ROOT="$SCRIPT_DIR/release"
STAGE_DIR="$RELEASE_ROOT/$PACKAGE_NAME"

echo "=== [1/6] Checking build-host prerequisites ($OS_LABEL / $ARCH_LABEL) ==="

# On Intel macOS (macos-x64), PyPI dropped official PyTorch x86_64 wheels after
# torch 2.2.2 and Homebrew dropped Intel bottles in Sept 2026, whereas
# conda-forge (`osx-64`) provides prebuilt binaries for PyTorch 2.8.0,
# torchaudio 2.8.0, oneTBB (`tbb-devel`), `libsndfile`, `numba`, `pyarrow`, and `sentencepiece`.
USE_CONDA_OSX64=0
if [ "$OS_LABEL" = "macos" ] && [ "$ARCH_LABEL" = "x64" ]; then
    USE_CONDA_OSX64=1
fi

if [ "$USE_CONDA_OSX64" -eq 0 ]; then
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
        for cand in python3.12 python3.11 python3.10 python3; do
            if command -v "$cand" >/dev/null 2>&1; then
                PYTHON_BIN="$cand"
                break
            fi
        done
    fi
    echo "Using Python: $($PYTHON_BIN --version) ($(uname -m))"

    if [ "$OS_LABEL" = "macos" ]; then
        BREW_PREFIX="$(brew --prefix)"
        if [ ! -f "$BREW_PREFIX/lib/libsndfile.dylib" ]; then
            echo "Installing libsndfile via Homebrew ($ARCH_LABEL)..."
            HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK=1 \
                brew install libsndfile
        fi
    elif [ "$OS_LABEL" = "linux" ]; then
        if ! ldconfig -p 2>/dev/null | grep -q "libsndfile.so"; then
            echo "ERROR: libsndfile is missing on build host. Install libsndfile1-dev, ffmpeg, cmake, ninja-build."
            exit 1
        fi
    fi
fi

echo "=== [2/6] Creating isolated build environment ==="
rm -rf "$BUILD_VENV"

if [ "$USE_CONDA_OSX64" -eq 1 ]; then
    echo "Bootstrapping isolated conda-forge osx-64 environment for Intel macOS..."
    MINIFORGE_DIR="$SCRIPT_DIR/build/_miniforge_osx64"
    rm -rf "$MINIFORGE_DIR"
    mkdir -p "$SCRIPT_DIR/build"
    curl -fsSL https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-x86_64.sh \
        -o "$SCRIPT_DIR/build/miniforge.sh"
    bash "$SCRIPT_DIR/build/miniforge.sh" -b -p "$MINIFORGE_DIR"
    rm -f "$SCRIPT_DIR/build/miniforge.sh"

    CONDA_SUBDIR=osx-64 "$MINIFORGE_DIR/bin/conda" create -y -p "$BUILD_VENV" \
        -c conda-forge --override-channels \
        "python=3.11" \
        "pytorch=2.8.0" \
        "torchaudio=2.8.0" \
        "libsndfile" \
        "tbb>=2021.8" \
        "tbb-devel>=2021.8" \
        "numpy>=2.0,<2.3" \
        "pyarrow>=20.0.0" \
        "numba" \
        "pandas" \
        "sentencepiece" \
        "cmake" \
        "ninja" \
        "pybind11" \
        "pip" \
        "setuptools" \
        "wheel"

    export PATH="$BUILD_VENV/bin:$PATH"
    export CMAKE_PREFIX_PATH="$BUILD_VENV"
    # Keep CONDA_PREFIX unset so fairseq2n's CMakeLists.txt compiles directly
    # with Xcode's native AppleClang (`/usr/bin/clang++`).
    unset CONDA_PREFIX || true
    unset CONDA_DEFAULT_ENV || true
    echo "Using Conda Python: $(python --version) ($(uname -m))"
    python -c "import torch, torchaudio; print('Conda osx-64 PyTorch/torchaudio:', torch.__version__, torchaudio.__version__)"
else
    "$PYTHON_BIN" -m venv "$BUILD_VENV"
    # shellcheck disable=SC1091
    source "$BUILD_VENV/bin/activate"
    python -m pip install --upgrade pip wheel setuptools packaging
fi

# Install the architecture-appropriate PyTorch 2.8.0 wheel BEFORE omnilingual-asr:
# - linux-x64: prebuilt fairseq2n==0.6 requires PyTorch 2.8.0+cu128.
# - linux-arm64: compile fairseq2n v0.6.0 against PyTorch 2.8.0+cpu.
# - macos-arm64: prebuilt fairseq2n==0.6 pairs with PyTorch 2.8.0 on PyPI.
# - macos-x64: PyTorch 2.8.0 + torchaudio 2.8.0 are pre-installed in $BUILD_VENV via conda-forge.
LINUX_USED_CU128=0
if [ "$OS_LABEL" = "linux" ]; then
    if [ "$ARCH_LABEL" = "x64" ]; then
        python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
        LINUX_USED_CU128=1
    else
        python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
    fi
elif [ "$OS_LABEL" = "macos" ] && [ "$ARCH_LABEL" = "arm64" ]; then
    python -m pip install "torch==2.8.0"
fi

echo "=== [3/6] Installing omnilingual-asr (with fairseq2n source fallback if needed) ==="
if [ "$USE_CONDA_OSX64" -eq 1 ] || ! python -m pip install "omnilingual-asr==0.2.0"; then
    echo "Prebuilt fairseq2n wheel unavailable for ${OS_LABEL}-${ARCH_LABEL}; building fairseq2n from source..."
    if [ "$USE_CONDA_OSX64" -eq 0 ]; then
        python -m pip install cmake ninja wheel setuptools pybind11
        if [ "$ARCH_LABEL" = "x64" ]; then
            python -m pip install tbb tbb-devel || true
        fi
        if ! python -c "import torch" >/dev/null 2>&1; then
            if [ "$OS_LABEL" = "linux" ] && [ "$ARCH_LABEL" != "x64" ]; then
                python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
            else
                python -m pip install "torch==2.8.0" || python -m pip install torch
            fi
        fi
        python -m pip install "numpy>=2.0,<2.3" || python -m pip install numpy
    fi

    FS2_TAG="${FAIRSEQ2_GIT_TAG:-v0.6.0}"
    TMP_FS2="$(mktemp -d)"
    git clone --depth 1 --branch "$FS2_TAG" --recurse-submodules \
        https://github.com/facebookresearch/fairseq2.git "$TMP_FS2/fairseq2"

    (
        cd "$TMP_FS2/fairseq2/native"
        unset CONDA_PREFIX || true
        unset CONDA_DEFAULT_ENV || true
        export CMAKE_POLICY_VERSION_MINIMUM=3.5
        VENDORED_ZIP_INC="$TMP_FS2/fairseq2/native/third-party/zip/src"
        VENDORED_PROTOBUF_INC="$TMP_FS2/fairseq2/native/third-party/sentencepiece/third_party/protobuf-lite"
        VENDORED_FMT_INC="$TMP_FS2/fairseq2/native/third-party/fmt/include"
        VENDORED_INC_FLAGS="-I${VENDORED_PROTOBUF_INC} -I${VENDORED_FMT_INC} -I${VENDORED_ZIP_INC}"

        EXTRA_CMAKE_ARGS=()
        if [ -n "${CMAKE_PREFIX_PATH:-}" ]; then
            EXTRA_CMAKE_ARGS+=("-DCMAKE_PREFIX_PATH=${CMAKE_PREFIX_PATH}")
        fi
        if [ "$OS_LABEL" = "macos" ]; then
            EXTRA_CMAKE_ARGS+=(
                "-DCMAKE_C_COMPILER=/usr/bin/clang"
                "-DCMAKE_CXX_COMPILER=/usr/bin/clang++"
            )
        fi
        cmake -GNinja -B build \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
            -DCMAKE_C_FLAGS="${VENDORED_INC_FLAGS}" \
            -DCMAKE_CXX_FLAGS="${VENDORED_INC_FLAGS}" \
            -DFAIRSEQ2N_SUPPORT_IMAGE=OFF \
            -DFAIRSEQ2N_BUILD_PYTHON_BINDINGS=ON \
            -DPython3_EXECUTABLE="$(command -v python)" \
            ${EXTRA_CMAKE_ARGS[@]+"${EXTRA_CMAKE_ARGS[@]}"}
        cmake --build build
        cd python
        python -m pip install . --no-build-isolation --no-deps
    )

    python -m pip install \
        "blobfile~=3.0.0" \
        "editdistance~=0.8" \
        "huggingface_hub~=0.32" \
        "importlib_metadata~=7.0" \
        "importlib_resources~=6.4" \
        "mypy-extensions~=1.0" \
        "packaging~=24.1" \
        "psutil~=5.9" \
        "retrying~=1.3.4" \
        "rich~=13.7" \
        "ruamel.yaml~=0.18" \
        "sacrebleu~=2.4" \
        "safetensors~=0.6" \
        "tiktoken~=0.7" \
        "torcheval~=0.0.6" \
        "tqdm~=4.62" \
        "typing_extensions~=4.12" \
        "xxhash~=3.5"

    python -m pip install "$TMP_FS2/fairseq2" --no-deps
    rm -rf "$TMP_FS2"

    python -m pip install "omnilingual-asr==0.2.0" --no-deps
    if [ "$USE_CONDA_OSX64" -eq 1 ]; then
        python -m pip install \
            "polars>=1.29.0" \
            kenlm \
            soundfile \
            safetensors \
            einops \
            omegaconf \
            PyYAML \
            retrying
    else
        python -m pip install \
            "pyarrow>=20.0.0" \
            "polars>=1.29.0" \
            numba \
            pandas \
            kenlm \
            soundfile \
            safetensors \
            sentencepiece \
            einops \
            omegaconf \
            PyYAML \
            retrying
    fi
fi

# Align torchaudio ABI with the installed torch version where PyPI/PyTorch wheels exist
TORCH_VER="$(python -c "import torch; print(torch.__version__.split('+')[0])")"
if [ "$OS_LABEL" = "linux" ]; then
    if [ "$LINUX_USED_CU128" -eq 1 ]; then
        python -m pip install --no-deps "torchaudio==${TORCH_VER}" --index-url https://download.pytorch.org/whl/cu128
    else
        python -m pip install --no-deps "torchaudio==${TORCH_VER}" --index-url https://download.pytorch.org/whl/cpu
    fi
elif [ "$USE_CONDA_OSX64" -eq 0 ]; then
    python -m pip install --no-deps "torchaudio==${TORCH_VER}"
fi

if [ "$USE_CONDA_OSX64" -eq 0 ]; then
    python -m pip install --no-deps "numpy>=2.0,<2.3"
fi

python -c "import torch, torchaudio, fairseq2, omnilingual_asr; print('Imports OK:', torch.__version__, torchaudio.__version__)"

python -m pip install \
    pydub \
    pympi-ling \
    safetensors \
    soundfile \
    "pyinstaller>=6.10"

python -m pip install wordfreq nltk
python -c "
import nltk, pathlib
d = pathlib.Path('build/nltk_data')
d.mkdir(parents=True, exist_ok=True)
for pkg in ('averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger', 'names'):
    nltk.download(pkg, download_dir=str(d), quiet=True)
"

python -m pip install imageio-ffmpeg || true
if [ -z "${BUNDLE_FFMPEG_PATH:-}" ] && command -v ffmpeg >/dev/null 2>&1; then
    if ! python -c "import imageio_ffmpeg, os, sys; sys.exit(0 if os.path.isfile(imageio_ffmpeg.get_ffmpeg_exe()) else 1)" >/dev/null 2>&1; then
        export BUNDLE_FFMPEG_PATH="$(command -v ffmpeg)"
    fi
fi

echo "=== [4/6] Building executable via PyInstaller ==="
rm -rf "$SCRIPT_DIR/build/omni-asr-elan" "$SCRIPT_DIR/dist"
if [ "$OS_LABEL" = "macos" ]; then
    if [ "$ARCH_LABEL" = "arm64" ]; then
        export PYINSTALLER_TARGET_ARCH="arm64"
    elif [ "$ARCH_LABEL" = "x64" ]; then
        export PYINSTALLER_TARGET_ARCH="x86_64"
    fi
fi

PYINSTALLER_MODE="${PYINSTALLER_MODE:-onedir}"
export PYINSTALLER_MODE

pyinstaller --clean --noconfirm "$SCRIPT_DIR/omni-asr-elan.spec"

if [ -d "$SCRIPT_DIR/dist/omni-asr-elan" ]; then
    BIN_PATH="$SCRIPT_DIR/dist/omni-asr-elan/omni-asr-elan"
    META_DEST="$SCRIPT_DIR/dist/omni-asr-elan"
    BUNDLE_IS_DIR=1
else
    BIN_PATH="$SCRIPT_DIR/dist/omni-asr-elan"
    META_DEST="$SCRIPT_DIR/dist"
    BUNDLE_IS_DIR=0
fi
chmod +x "$BIN_PATH"

if [ "$OS_LABEL" = "macos" ]; then
    SIGN_ID="${MACOS_CODESIGN_IDENTITY:--}"
    echo "Signing macOS ($ARCH_LABEL) bundle inside-out with identity: $SIGN_ID"
    if [ "$BUNDLE_IS_DIR" -eq 1 ]; then
        # 1. Remove any stale/partial _CodeSignature folders copied from Python.framework
        find "$SCRIPT_DIR/dist/omni-asr-elan" -name "_CodeSignature" -type d -prune -exec rm -rf {} + || true
        # 2. Sign all standalone Mach-O shared libraries, extensions, and bundled helper binaries (e.g. ffmpeg)
        find "$SCRIPT_DIR/dist/omni-asr-elan" -type f \( -name "*.dylib" -o -name "*.so" -o -name "ffmpeg" \) -print0 | \
            xargs -0 -I {} codesign --force --sign "$SIGN_ID" "{}"
        # 3. Sign reconstructed .framework bundles (PyInstaller 6 POSIX builds leave Python.framework unsigned as a bundle!)
        find "$SCRIPT_DIR/dist/omni-asr-elan" -name "*.framework" -type d -prune -print0 | \
            xargs -0 -I {} codesign --force --deep --sign "$SIGN_ID" "{}"
    fi
    # 4. Finally sign the top-level main executable and verify framework + executable signatures
    codesign --force --sign "$SIGN_ID" "$BIN_PATH"
    if [ "$BUNDLE_IS_DIR" -eq 1 ]; then
        find "$SCRIPT_DIR/dist/omni-asr-elan" -name "*.framework" -type d -prune -exec codesign --verify --deep --strict --verbose=2 {} \;
    fi
    codesign --verify --strict --verbose=2 "$BIN_PATH"
    lipo -info "$BIN_PATH" || true
fi

# Copy ELAN metadata alongside the built executable BEFORE smoke-testing
cp "$SCRIPT_DIR/omni-asr-elan.cmdi" "$META_DEST/"
cp "$SCRIPT_DIR/omni-asr-elan.html" "$META_DEST/"

echo "=== [5/6] Smoke-testing standalone CLI (--help) ==="
set +e
SMOKE_OUT="$("$BIN_PATH" --help 2>&1)"
SMOKE_RC=$?
set -e
if [ "$SMOKE_RC" -ne 0 ]; then
    echo "ERROR: Smoke test exited with code $SMOKE_RC:"
    echo "$SMOKE_OUT"
    exit "$SMOKE_RC"
fi
echo "Smoke test passed."

echo "=== [6/6] Packaging distributable ELAN extension archive ==="
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

if [ "$BUNDLE_IS_DIR" -eq 1 ]; then
    cp -a "$SCRIPT_DIR/dist/omni-asr-elan/." "$STAGE_DIR/"
else
    cp "$SCRIPT_DIR/dist/omni-asr-elan" "$STAGE_DIR/"
fi
cp "$SCRIPT_DIR/omni-asr-elan.cmdi" "$STAGE_DIR/"
cp "$SCRIPT_DIR/omni-asr-elan.html" "$STAGE_DIR/"

if [ "$OS_LABEL" = "macos" ]; then
    cat > "$STAGE_DIR/unlock-macos.command" <<'EOF'
#!/bin/bash
DIR="$(cd "$(dirname "$0")" && pwd)"
echo "Removing macOS download quarantine attribute from: $DIR"
xattr -cr "$DIR"
echo "Done! You can now close this window and restart ELAN."
EOF
    chmod +x "$STAGE_DIR/unlock-macos.command"
fi

cat > "$STAGE_DIR/INSTALL.txt" <<EOF
Omnilingual-ASR Local Recognizer for ELAN (${OS_LABEL} - ${ARCH_LABEL})
===============================================================

No Python, FFmpeg, or developer tools are needed to use this recognizer.

1. Copy this entire folder ("${PACKAGE_NAME}") into ELAN's "extensions" folder:
   - macOS: ~/Library/Preferences/ELAN/extensions/
            (or ELAN.app -> Show Package Contents -> Contents/app/extensions/)
   - Linux: <ELAN installation folder>/app/extensions/

2. (macOS only - first launch after downloading via browser):
   Run the following command once in Terminal (or right-click -> Open "unlock-macos.command"):
       xattr -cr ~/Library/Preferences/ELAN/extensions/${PACKAGE_NAME}

3. Restart ELAN, open the "Recognizer" tab, and select:
   "Omnilingual-ASR speech recognition".
EOF

mkdir -p "$RELEASE_ROOT"
(
    cd "$RELEASE_ROOT"
    rm -f "${PACKAGE_NAME}.zip"
    zip -ry "${PACKAGE_NAME}.zip" "$PACKAGE_NAME"
)

echo "Build complete: $RELEASE_ROOT/${PACKAGE_NAME}.zip"
