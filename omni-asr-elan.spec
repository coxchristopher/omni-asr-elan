# -*- mode: python ; coding: utf-8 -*-
#
# PyInstaller spec file to build a self-contained executable or directory bundle
# (`omni-asr-elan` on macOS/Linux, `omni-asr-elan.exe` on Windows).
#
# Supports environment variable `PYINSTALLER_MODE`:
#   - "onefile" (default on CPU builds < 4 GiB)
#   - "onedir"  (required on Linux CUDA builds where NVIDIA libs exceed 4 GiB)

import ctypes.util
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import sys

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

block_cipher = None
IS_WIN = platform.system() == "Windows"
IS_MAC = platform.system() == "Darwin"
IS_LINUX = platform.system() == "Linux"

PYINSTALLER_MODE = os.environ.get("PYINSTALLER_MODE", "onefile").strip().lower()
IS_ONEDIR = PYINSTALLER_MODE == "onedir"
print(f"[spec] Packaging mode: {'onedir' if IS_ONEDIR else 'onefile'}")

datas = []
binaries = []
hiddenimports = [
    "pydub",
    "pympi",
    "pympi.Elan",
    "numpy",
    "safetensors",
    "safetensors.torch",
]

# ---------------------------------------------------------------------------
# 1. Collect complete packages (code, YAML asset cards, C++/CUDA extensions,
#    and importlib.metadata entry points required by fairseq2 plugins).
# ---------------------------------------------------------------------------
CORE_PACKAGES = [
    "omnilingual_asr",
    "fairseq2",
    "fairseq2n",
    "torchaudio",
]

for pkg in CORE_PACKAGES:
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_bins
        hiddenimports += pkg_hidden
    except Exception as exc:
        print(f"[spec] Note collecting '{pkg}': {exc}")

# Optional / supporting packages that may hold native libs or data files.
OPTIONAL_PACKAGES = [
    "soundfile",
    "_soundfile_data",
    "sentencepiece",
    "safetensors",
    "pympi",
    "einops",
    "omegaconf",
    "yaml",
    "pyarrow",
    "kenlm",
    "wordfreq",
    "langcodes",
    "language_data",
    "tbb",
    "tcmlib",
]

for pkg in OPTIONAL_PACKAGES:
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception:
        pass

# Explicitly locate oneTBB shared libraries (libtbb / tbb12.dll) installed by
# pip (`tbb`), conda-forge, Homebrew, apt, or vcpkg so fairseq2n loads cleanly
# on target machines without oneTBB installed.
tbb_search_dirs = [
    Path(sys.prefix) / "lib",
    Path(sys.exec_prefix) / "lib",
    Path(sys.prefix) / "Library" / "bin",
    Path(sys.prefix) / "bin",
]
if IS_LINUX:
    tbb_search_dirs += [
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/lib/aarch64-linux-gnu"),
    ]
elif IS_MAC:
    tbb_search_dirs += [
        Path("/opt/homebrew/lib"),
        Path("/usr/local/lib"),
    ]
elif IS_WIN:
    vcpkg_root = os.environ.get("VCPKG_INSTALLATION_ROOT", "")
    vcpkg_triplet = os.environ.get("VCPKG_TARGET_TRIPLET", "x64-windows")
    if vcpkg_root:
        tbb_search_dirs.append(Path(vcpkg_root) / "installed" / vcpkg_triplet / "bin")

if IS_WIN:
    tbb_patterns = ("tbb*.dll", "sndfile*.dll", "libiconv*.dll", "iconv*.dll", "dl.dll")
elif IS_MAC:
    tbb_patterns = ("libtbb*.dylib", "libhwloc*.dylib")
else:
    tbb_patterns = ("libtbb.so*", "libtbbmalloc.so*", "libhwloc.so*")

bundled_extra_libs = set()
for lib_dir in tbb_search_dirs:
    if lib_dir.is_dir():
        for pattern in tbb_patterns:
            for cand in lib_dir.glob(pattern):
                if cand.name not in bundled_extra_libs and cand.exists():
                    real_cand = os.path.realpath(str(cand))
                    if os.path.isfile(real_cand):
                        binaries.append((real_cand, "."))
                        bundled_extra_libs.add(cand.name)
                        print(f"[spec] Bundling native dependency: {real_cand}")

# Collect PyTorch libraries and submodules (excluding heavy unused test suites).
torch_datas, torch_bins, torch_hidden = collect_all(
    "torch",
    exclude_datas=["**/test/**", "**/tests/**"],
)
datas += torch_datas
binaries += torch_bins
hiddenimports += torch_hidden

# Filter out deprecated/non-existent torch.distributed._shard* hidden imports
# that PyInstaller's older hook scanner flags as ERRORs on PyTorch 2.6+.
BAD_HIDDEN_PREFIXES = (
    "torch.distributed._shard.checkpoint.",
    "torch.distributed._sharded_tensor.",
    "torch.distributed._sharding_spec.",
    "torch.testing.",
)
hiddenimports = [
    h for h in hiddenimports if not h.startswith(BAD_HIDDEN_PREFIXES)
]

# Copy distribution metadata so fairseq2's `importlib.metadata.entry_points()`
# plugin loader discovers `omnilingual-asr` and all its dependencies.
METADATA_DISTS = [
    "omnilingual-asr",
    "fairseq2",
    "fairseq2n",
    "torch",
    "torchaudio",
    "safetensors",
    "soundfile",
    "pydub",
    "pympi-ling",
    "numpy",
    "pyarrow",
    "packaging",
    "PyYAML",
    "ruamel.yaml",
    "omegaconf",
    "sentencepiece",
    "wordfreq",
    "langcodes",
    "nltk",
]

installed_dists = {
    dist.metadata["Name"].lower(): dist.metadata["Name"]
    for dist in importlib.metadata.distributions()
    if dist.metadata.get("Name")
}

for dist_name in METADATA_DISTS:
    key = dist_name.lower()
    if key in installed_dists:
        try:
            datas += copy_metadata(installed_dists[key], recursive=True)
        except TypeError:
            datas += copy_metadata(installed_dists[key])
        except Exception as exc:
            print(f"[spec] Metadata note for '{dist_name}': {exc}")

# ---------------------------------------------------------------------------
# 2. Bundle a static `ffmpeg` executable into the root of _MEIPASS so target
#    machines do not need ffmpeg installed.
# ---------------------------------------------------------------------------
ffmpeg_src = os.environ.get("BUNDLE_FFMPEG_PATH", "").strip()
if not ffmpeg_src:
    try:
        import imageio_ffmpeg
        ffmpeg_src = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_src = ""
if not ffmpeg_src or not os.path.isfile(ffmpeg_src):
    ffmpeg_src = shutil.which("ffmpeg") or ""

if not ffmpeg_src or not os.path.isfile(ffmpeg_src):
    raise SystemExit(
        "ERROR: Could not find an ffmpeg binary to bundle! "
        "Install `imageio-ffmpeg` (`pip install imageio-ffmpeg`) or set "
        "BUNDLE_FFMPEG_PATH=/path/to/ffmpeg before running PyInstaller."
    )

ffmpeg_dest_name = "ffmpeg.exe" if IS_WIN else "ffmpeg"
staging_dir = Path("build") / "_staged_bins"
staging_dir.mkdir(parents=True, exist_ok=True)
staged_ffmpeg = staging_dir / ffmpeg_dest_name
shutil.copy2(ffmpeg_src, staged_ffmpeg)
if not IS_WIN:
    staged_ffmpeg.chmod(0o755)

binaries.append((str(staged_ffmpeg), "."))
print(f"[spec] Bundling ffmpeg from: {ffmpeg_src}")

# ---------------------------------------------------------------------------
# 3. Explicitly bundle `libsndfile` on macOS / Linux if present on the build
#    machine (Windows bundles it via _soundfile_data / vcpkg search above).
# ---------------------------------------------------------------------------
if IS_MAC or IS_LINUX:
    snd_candidates = []
    found_snd = ctypes.util.find_library("sndfile")
    if found_snd and os.path.isfile(found_snd):
        snd_candidates.append(found_snd)

    search_roots = (
        [str(Path(sys.prefix) / "lib"), "/opt/homebrew/lib", "/usr/local/lib"]
        if IS_MAC
        else [
            str(Path(sys.prefix) / "lib"),
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
            "/usr/lib64",
            "/usr/lib",
        ]
    )
    patterns = (
        ["libsndfile.1.dylib", "libsndfile.dylib"]
        if IS_MAC
        else ["libsndfile.so.1", "libsndfile.so"]
    )
    for root in search_roots:
        for pat in patterns:
            cand = os.path.join(root, pat)
            if os.path.exists(cand):
                snd_candidates.append(os.path.realpath(cand))

    if snd_candidates:
        real_snd = snd_candidates[0]
        binaries.append((real_snd, "."))
        print(f"[spec] Bundling libsndfile from: {real_snd}")

# ---------------------------------------------------------------------------
# 4. Build console executable (--onefile or --onedir).
#    NOTE: console=True is REQUIRED on Windows so stdin/stdout pipes work
#    when ELAN spawns the recognizer and when users run `--help` in a shell.
# ---------------------------------------------------------------------------
excludes = [
    "tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "tensorboard",
]

extra_env_excludes = os.environ.get("PYINSTALLER_EXCLUDES", "").split()
for mod in extra_env_excludes:
    if mod and mod not in excludes:
        excludes.append(mod)

staged_nltk = Path("build") / "nltk_data"
if staged_nltk.is_dir():
    datas.append((str(staged_nltk), "nltk_data"))
    print(f"[spec] Bundling offline NLTK data from: {staged_nltk}")

a = Analysis(
    ["omni-asr-elan.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=["pyi_rth_omniasr.py"],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe_name = os.environ.get("PYINSTALLER_EXE_NAME", "omni-asr-elan").strip() or "omni-asr-elan"
target_arch = os.environ.get("PYINSTALLER_TARGET_ARCH", "").strip() or None
codesign_id = os.environ.get("MACOS_CODESIGN_IDENTITY", None) or None

if IS_ONEDIR:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=exe_name,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=True,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=target_arch,
        codesign_identity=codesign_id,
        entitlements_file=None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.zipfiles,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name=exe_name,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.zipfiles,
        a.datas,
        [],
        name=exe_name,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=True,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=target_arch,
        codesign_identity=codesign_id,
        entitlements_file=None,
    )
