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
        echo "Installing libsndfile via Homebrew ($ARCH_LABEL)..."
        # Avoid upgrading unrelated formulae or compiling ffmpeg/cmake from source
        # on Intel macOS (imageio-ffmpeg and pip cmake/ninja provide prebuilt binaries).
        HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK=1 \
            brew install libsndfile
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

# Install the architecture-appropriate PyTorch 2.8.0 wheel BEFORE omnilingual-asr:
# - linux-x64: prebuilt fairseq2n==0.6 requires PyTorch 2.8.0+cu128.
# - linux-arm64: no prebuilt fairseq2n==0.6 wheel; compile fairseq2n v0.6.0 against
#   PyTorch 2.8.0+cpu (PyTorch 2.10+ headers require C++20 and break fairseq2 v0.6 C++17).
# - macos-arm64: prebuilt fairseq2n==0.6 pairs with PyTorch 2.8.0 on PyPI.
# - macos-x64: PyTorch's last official Intel macOS PyPI wheel is 2.2.2.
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
if ! python -m pip install "omnilingual-asr==0.2.0"; then
    echo "Prebuilt fairseq2n wheel unavailable for ${OS_LABEL}-${ARCH_LABEL}; building fairseq2n from source..."
    python -m pip install cmake ninja wheel setuptools pybind11

    if ! python -c "import torch" >/dev/null 2>&1; then
        if [ "$OS_LABEL" = "linux" ] && [ "$ARCH_LABEL" != "x64" ]; then
            python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
        else
            python -m pip install "torch==2.8.0" || python -m pip install torch
        fi
    fi

    python -m pip install "numpy>=2.0,<2.3" || python -m pip install numpy

    FS2_TAG="${FAIRSEQ2_GIT_TAG:-v0.6.0}"
    TMP_FS2="$(mktemp -d)"
    git clone --depth 1 --branch "$FS2_TAG" --recurse-submodules \
        https://github.com/facebookresearch/fairseq2.git "$TMP_FS2/fairseq2"

    (
        cd "$TMP_FS2/fairseq2/native"
        export CMAKE_POLICY_VERSION_MINIMUM=3.5
        # Disable FAIRSEQ2N_SUPPORT_IMAGE so audio-only builds don't compile
        # vendored libpng / libjpeg-turbo.
        cmake -GNinja -B build \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
            -DFAIRSEQ2N_SUPPORT_IMAGE=OFF \
            -DFAIRSEQ2N_BUILD_PYTHON_BINDINGS=ON \
            -DPython3_EXECUTABLE="$(command -v python)"
        cmake --build build
        cd python
        python -m pip install . --no-build-isolation --no-deps
    )

    # Install fairseq2's runtime Python dependencies (matching fairseq2 v0.6.0 metadata)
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

    # Install omnilingual-asr and its runtime dependencies without re-triggering fairseq2n resolution
    python -m pip install "omnilingual-asr==0.2.0" --no-deps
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

# Align torchaudio ABI with the installed torch version (e.g., 2.8.0) and
# ensure NumPy 2.x is installed for pyarrow 20+ before running PyInstaller.
TORCH_VER="$(python -c "import torch; print(torch.__version__.split('+')[0])")"
if [ "$OS_LABEL" = "linux" ]; then
    if [ "$LINUX_USED_CU128" -eq 1 ]; then
        python -m pip install --no-deps "torchaudio==${TORCH_VER}" --index-url https://download.pytorch.org/whl/cu128
    else
        python -m pip install --no-deps "torchaudio==${TORCH_VER}" --index-url https://download.pytorch.org/whl/cpu
    fi
else
    python -m pip install --no-deps "torchaudio==${TORCH_VER}"
fi

python -m pip install --no-deps "numpy>=2.0,<2.3"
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

# imageio-ffmpeg provides a static ffmpeg wheel on macOS (arm64 + x86_64) and Linux (x64 + aarch64);
# fall back to the build host's ffmpeg binary only if imageio-ffmpeg has no binary for this arch.
python -m pip install imageio-ffmpeg || true
if [ -z "${BUNDLE_FFMPEG_PATH:-}" ] && command -v ffmpeg >/dev/null 2>&1; then
    if ! python -c "import imageio_ffmpeg, os, sys; sys.exit(0 if os.path.isfile(imageio_ffmpeg.get_ffmpeg_exe()) else 1)" >/dev/null 2>&1; then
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

# CUDA 12.8 bundles exceed PyInstaller's 4 GiB one-file CArchive limit, so
# omni-asr-elan.spec reads PYINSTALLER_MODE="onedir" to emit a COLLECT directory.
PYINSTALLER_MODE="${PYINSTALLER_MODE:-}"
if [ -z "$PYINSTALLER_MODE" ]; then
    if [ "$OS_LABEL" = "linux" ] && [ "$LINUX_USED_CU128" -eq 1 ]; then
        PYINSTALLER_MODE="onedir"
    else
        PYINSTALLER_MODE="onefile"
    fi
fi
export PYINSTALLER_MODE

# Note: PyInstaller forbids CLI flags like --exclude-module when given a .spec file;
# omni-asr-elan.spec reads PYINSTALLER_EXCLUDES from the environment instead.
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
    echo "Signing macOS ($ARCH_LABEL) binary with identity: $SIGN_ID"
    if [ "$BUNDLE_IS_DIR" -eq 1 ]; then
        codesign --force --deep --sign "$SIGN_ID" "$SCRIPT_DIR/dist/omni-asr-elan"
    else
        codesign --force --deep --sign "$SIGN_ID" "$BIN_PATH"
    fi
    lipo -info "$BIN_PATH" || true
fi

# Copy ELAN metadata alongside the built executable BEFORE smoke-testing
# (`omni-asr-elan` validates that `omni-asr-elan.cmdi` exists next to the binary).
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
    # -y preserves internal symlinks (critical for PyInstaller onedir bundles with .so/.dylib symlinks)
    zip -ry "${PACKAGE_NAME}.zip" "$PACKAGE_NAME"
)

echo "Build complete: $RELEASE_ROOT/${PACKAGE_NAME}.zip"
