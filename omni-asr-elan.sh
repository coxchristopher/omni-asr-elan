#!/bin/bash
#
# Set locale and PATH environment variables needed by ELAN local recognizers on
# macOS and Linux before activating the virtual environment and running the
# Omnilingual-ASR recognizer.

set -e

# Always execute relative to this recognizer's own directory.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Optional custom directory containing `ffmpeg` (if installed outside standard
# system/Homebrew locations):
export FFMPEG_DIR="${FFMPEG_DIR:-$HOME/.unix}"

export LC_ALL="en_US.UTF-8"
export LANG="en_US.UTF-8"
export PYTHONIOENCODING="utf-8"
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$FFMPEG_DIR:$PATH"

# Help macOS Python/soundfile locate Homebrew's libsndfile dylib when launched
# from ELAN's stripped GUI environment.
if [ "$(uname -s)" = "Darwin" ]; then
    for BREW_LIB in "/opt/homebrew/lib" "/usr/local/lib"; do
        if [ -d "$BREW_LIB" ]; then
            export DYLD_FALLBACK_LIBRARY_PATH="${BREW_LIB}${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
        fi
    done
fi

# Activate the local virtual environment and forward any CLI arguments ("$@")
# so this wrapper works both inside ELAN (via stdin) and from a terminal.
source "./venv-omni-asr-elan/bin/activate"
exec python3 "./omni-asr-elan.py" "$@"
