#!/usr/bin/env python3
"""Native Windows ELAN CMDI Recognizer Bridge for Omnilingual-ASR via WSL2.

Compiled to `omni-asr-elan.exe` on Windows (x64 and ARM64) via PyInstaller.
Translates Windows drive paths (`C:\\...` -> `/mnt/c/...`) in CLI arguments,
ELAN XML parameter files, and stdin streams, unpacks the bundled standalone
Linux recognizer archive (`_linux_recognizer/payload.tar.gz`) once into WSL2's
native ext4 cache (`~/.cache/omni-asr-elan/`), and streams ELAN progress/tier
output transparently back to ELAN on Windows.
"""

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\x00-\x1f\x22\x3c\x3e\r\n]+")


def win_to_wsl(p: str) -> str:
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return p


def translate_text_win_to_wsl(text: str) -> str:
    return WIN_PATH_RE.sub(lambda m: win_to_wsl(m.group(0)), text)


def main() -> int:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
    else:
        exe_dir = Path(__file__).resolve().parent

    cmdi = exe_dir / "omni-asr-elan.cmdi"
    if not cmdi.is_file():
        sys.stderr.write(f"ERROR: CMDI file '{cmdi}' not found!\n")
        return 255

    if "--help" in sys.argv or "-h" in sys.argv:
        print("Omnilingual-ASR Local Recognizer for ELAN (Windows WSL2 Edition)")
        print("Usage: Invoked automatically by ELAN via omni-asr-elan.cmdi, or pass --help.")
        return 0

    if not shutil.which("wsl.exe"):
        print("RESULT: FAILED.", flush=True)
        sys.stderr.write(
            "ERROR: Windows Subsystem for Linux (WSL2) is not installed.\n"
            "Open PowerShell as Administrator, run:  wsl --install\n"
            "Then restart Windows and run the recognizer again.\n"
        )
        return 1

    payload_tgz = exe_dir / "_linux_recognizer" / "payload.tar.gz"
    direct_bin = exe_dir / "_linux_recognizer" / "omni-asr-elan"
    if not payload_tgz.is_file() and not direct_bin.is_file():
        print("RESULT: FAILED.", flush=True)
        sys.stderr.write(
            f"ERROR: Bundled Linux recognizer payload not found under '{exe_dir / '_linux_recognizer'}'.\n"
        )
        return 1

    # Translate CLI args and any XML parameter files passed on the command line
    translated_args = []
    temp_files = []
    for arg in sys.argv[1:]:
        if re.match(r"^[A-Za-z]:[\\/]", arg):
            p = Path(arg)
            if p.is_file() and p.suffix.lower() in (".xml", ".txt", ".cmdi"):
                try:
                    orig = p.read_text(encoding="utf-8")
                    conv = translate_text_win_to_wsl(orig)
                    if conv != orig:
                        tmp_p = p.with_suffix(p.suffix + ".wsl.tmp")
                        tmp_p.write_text(conv, encoding="utf-8")
                        temp_files.append(tmp_p)
                        translated_args.append(win_to_wsl(str(tmp_p)))
                        continue
                except Exception:
                    pass
            translated_args.append(win_to_wsl(arg))
        else:
            translated_args.append(arg)

    raw_stdin = ""
    if not sys.stdin.isatty():
        raw_stdin = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    translated_stdin = translate_text_win_to_wsl(raw_stdin)

    if payload_tgz.is_file():
        st = payload_tgz.stat()
        tag = hashlib.sha256(f"{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
        wsl_tgz = win_to_wsl(str(payload_tgz))
        # Unpack once into WSL2 native ext4 cache so Linux .so symlinks and permissions work
        boot_script = (
            "set -e; "
            f'CACHE_DIR="$HOME/.cache/omni-asr-elan/rt-{tag}"; '
            'if [ ! -x "$CACHE_DIR/omni-asr-elan" ]; then '
            '  rm -rf "$CACHE_DIR.tmp" "$CACHE_DIR"; '
            '  mkdir -p "$CACHE_DIR.tmp"; '
            '  tar -xzf "$0" -C "$CACHE_DIR.tmp" --strip-components=1; '
            '  chmod +x "$CACHE_DIR.tmp/omni-asr-elan"; '
            '  mv "$CACHE_DIR.tmp" "$CACHE_DIR"; '
            "fi; "
            'exec "$CACHE_DIR/omni-asr-elan" "$@"'
        )
        wsl_cmd = ["wsl.exe", "--", "bash", "-c", boot_script, wsl_tgz, *translated_args]
    else:
        wsl_bin = win_to_wsl(str(direct_bin))
        boot_script = 'chmod +x "$0" 2>/dev/null || true; exec "$0" "$@"'
        wsl_cmd = ["wsl.exe", "--", "bash", "-c", boot_script, wsl_bin, *translated_args]

    try:
        proc = subprocess.Popen(
            wsl_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdin is not None and proc.stdout is not None
        if translated_stdin:
            proc.stdin.write(translated_stdin)
        proc.stdin.close()
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        return proc.wait()
    finally:
        for tf in temp_files:
            try:
                tf.unlink(missing_ok=True)
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
