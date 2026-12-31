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
        echo "Installing libsndfile & ffmpeg via Homebrew ($ARCH_LABEL)..."
        brew install libsndfile ffmpeg cmake ninja
    fi
elif [ "$OS_LABEL" = "linux" ]; then
    if ! ldconfig -p 2>/dev/null | grep -q "libsndfile.so"; then
        echo "ERROR: libsndfile is missing on build host. Install libsndfile1-dev, ffmpeg, cmake, ninja-build."
        exit 1
    fi
fi

echo "=== [2/6] Creating isolated build virtual environment ==="
rm -rf "$BUILD_VENV"
"$PYTHON_BIN" -m venv "$BUILD_VENV"
# shellcheck disable=SC1091
source "$BUILD_VENV/bin/activate"

python -m pip install --upgrade pip wheel setuptools packaging

# On Linux, fairseq2n==0.6 expects the CUDA 12.8 build of PyTorch 2.8.0.
LINUX_USED_CU128=0
if [ "$OS_LABEL" = "linux" ]; then
    if python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128; then
        LINUX_USED_CU128=1
    else
        python -m pip install torch
    fi
fi

echo "=== [3/6] Installing omnilingual-asr (with fairseq2n source fallback if needed) ==="
if ! python -m pip install omnilingual-asr; then
    echo "Prebuilt fairseq2n wheel unavailable for ${OS_LABEL}-${ARCH_LABEL}; building fairseq2n from source..."
    python -m pip install cmake ninja wheel setuptools pybind11
    if [ "$OS_LABEL" = "linux" ]; then
        if python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128; then
            LINUX_USED_CU128=1
        else
            python -m pip install torch
        fi
    else
        python -m pip install torch
    fi
    FS2_TAG="${FAIRSEQ2_GIT_TAG:-v0.6.0}"
    TMP_FS2="$(mktemp -d)"
    git clone --depth 1 --branch "$FS2_TAG" --recurse-submodules \
        https://github.com/facebookresearch/fairseq2.git "$TMP_FS2/fairseq2"

    # Optional: avoid Torch's NumPy warning during CMake configuration
    python -m pip install "numpy<2.3" || python -m pip install numpy

    (
        cd "$TMP_FS2/fairseq2/native"
        export CMAKE_POLICY_VERSION_MINIMUM=3.5
        cmake -GNinja -B build \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
            -DFAIRSEQ2N_BUILD_PYTHON_BINDINGS=ON \
            -DPython3_EXECUTABLE="$(command -v python)"
        cmake --build build
        cd python
        python -m pip install . --no-build-isolation --no-deps
    )

    python -m pip install "$TMP_FS2/fairseq2" --no-deps
    rm -rf "$TMP_FS2"

    # Install omnilingual-asr and its pure-Python/standard dependencies
    python -m pip install omnilingual-asr || python -m pip install omnilingual-asr --no-deps
    python -m pip install pyarrow soundfile safetensors sentencepiece einops omegaconf PyYAML retrying
fi

# Align torchaudio ABI with the installed torch version (e.g., 2.8.0) and
# ensure NumPy 2.x is installed for pyarrow 27+ before running PyInstaller.
TORCH_VER="$(python -c "import torch; print(torch.__version__.split('+')[0])")"
if [ "$OS_LABEL" = "linux" ]; then
    python -m pip install --no-deps "torchaudio==${TORCH_VER}" --index-url https://download.pytorch.org/whl/cu128 || true
else
    python -m pip install --no-deps "torchaudio==${TORCH_VER}" || true
fi
python -m pip install --no-deps "numpy>=2.0,<2.3" || true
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

# imageio-ffmpeg provides a static ffmpeg wheel on most platforms; fall back to
# the build host's ffmpeg binary if imageio-ffmpeg has no wheel for this arch.
python -m pip install imageio-ffmpeg || true
if [ -z "${BUNDLE_FFMPEG_PATH:-}" ] && command -v ffmpeg >/dev/null 2>&1; then
    # Only use host ffmpeg if imageio_ffmpeg isn't importable
    if ! python -c "import imageio_ffmpeg; imageio_ffmpeg.get_ffmpeg_exe()" >/dev/null 2>&1; then
        export BUNDLE_FFMPEG_PATH="$(command -v ffmpeg)"
    fi
fi

echo "=== [4/6] Building executable via PyInstaller ==="
rm -rf "$SCRIPT_DIR/build" "$SCRIPT_DIR/dist"
if [ "$OS_LABEL" = "macos" ]; then
    if [ "$ARCH_LABEL" = "arm64" ]; then
        export PYINSTALLER_TARGET_ARCH="arm64"
    elif [ "$ARCH_LABEL" = "x64" ]; then
        export PYINSTALLER_TARGET_ARCH="x86_64"
    fi
fi

# CUDA 12.8 bundles routinely exceed PyInstaller's 4 GiB one-file CArchive limit.
PYINSTALLER_MODE="${PYINSTALLER_MODE:-}"
if [ -z "$PYINSTALLER_MODE" ]; then
    if [ "$OS_LABEL" = "linux" ] && [ "$ARCH_LABEL" = "x64" ] && [ "$LINUX_USED_CU128" -eq 1 ]; then
        PYINSTALLER_MODE="onedir"
    else
        PYINSTALLER_MODE="onefile"
    fi
fi
export PYINSTALLER_MODE

EXTRA_PYI_ARGS=()
if [ -n "${PYINSTALLER_EXCLUDES:-}" ]; then
    for mod in ${PYINSTALLER_EXCLUDES}; do
        EXTRA_PYI_ARGS+=(--exclude-module "$mod")
    done
fi

pyinstaller --clean --noconfirm "${EXTRA_PYI_ARGS[@]}" "$SCRIPT_DIR/omni-asr-elan.spec"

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

# Copy ELAN metadata alongside the built executable before smoke-testing
cp "$SCRIPT_DIR/omni-asr-elan.cmdi" "$META_DEST/"
cp "$SCRIPT_DIR/omni-asr-elan.html" "$META_DEST/"

if [ "$OS_LABEL" = "macos" ]; then
    SIGN_ID="${MACOS_CODESIGN_IDENTITY:--}"
    echo "Signing macOS ($ARCH_LABEL) binary with identity: $SIGN_ID"
    codesign --force --deep --sign "$SIGN_ID" "$BIN_PATH"
    lipo -info "$BIN_PATH" || true
fi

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

echo "=== [6/6] Packaging distributable ELAN extension archive ==="
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

if [ "$BUNDLE_IS_DIR" -eq 1 ]; then
    cp -R "$SCRIPT_DIR/dist/omni-asr-elan/." "$STAGE_DIR/"
else
    cp "$SCRIPT_DIR/dist/omni-asr-elan" "$STAGE_DIR/"
fi
cp "$SCRIPT_DIR/omni-asr-elan.cmdi" "$STAGE_DIR/"
cp "$SCRIPT_DIR/omni-asr-elan.html" "$STAGE_DIR/"

cat > "$STAGE_DIR/INSTALL.txt" <<EOF
Omnilingual-ASR Local Recognizer for ELAN (${OS_LABEL} - ${ARCH_LABEL})
===============================================================

No Python, FFmpeg, or developer tools are needed to use this recognizer.

1. Copy this entire folder ("${PACKAGE_NAME}") into ELAN's "extensions" folder:
   - macOS: Right-click ELAN.app in Applications -> "Show Package Contents"
            -> Contents/app/extensions/
   - Linux: <ELAN installation folder>/app/extensions/

2. (macOS only - first launch after downloading):
   If macOS displays an unverified developer prompt, open System Settings ->
   Privacy & Security -> click "Allow Anyway" (or run: xattr -cr /path/to/${PACKAGE_NAME}).

3. Restart ELAN, open the "Recognizer" tab, and select:
   "Omnilingual-ASR speech recognition".
EOF

mkdir -p "$RELEASE_ROOT"
(
    cd "$RELEASE_ROOT"
    rm -f "${PACKAGE_NAME}.zip"
    zip -r "${PACKAGE_NAME}.zip" "$PACKAGE_NAME"
)

echo "Build complete: $RELEASE_ROOT/${PACKAGE_NAME}.zip"
