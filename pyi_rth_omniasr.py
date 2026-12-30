# -*- coding: utf-8 -*-
# PyInstaller runtime hook for omni-asr-elan

import os
import platform
import sys

# 1. Force UTF-8 encoding on stdin/stdout/stderr when spawned by ELAN's JVM
#    (replaces LC_ALL / PYTHONIOENCODING from wrapper scripts).
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

for stream_name in ("stdin", "stdout", "stderr"):
    stream = getattr(sys, stream_name, None)
    if stream is not None and hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

# 2. Ensure dynamic loaders (ctypes / cffi / fairseq2n) can locate bundled
#    native shared libraries (such as libsndfile) extracted into sys._MEIPASS.
meipass = getattr(sys, "_MEIPASS", None)
if meipass:
    os.environ["PATH"] = meipass + os.pathsep + os.environ.get("PATH", "")
    sys_name = platform.system()
    if sys_name == "Darwin":
        prev = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
        os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = (
            f"{meipass}:{prev}" if prev else meipass
        )
    elif sys_name == "Linux":
        prev = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = (
            f"{meipass}:{prev}" if prev else meipass
        )
    elif sys_name == "Windows" and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(meipass)
        except OSError:
            pass
