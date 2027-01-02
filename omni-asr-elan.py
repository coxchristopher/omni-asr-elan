#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Apply a fine-tuned (or base) Omnilingual-ASR checkpoint to the annotations
# on one or more tiers in an ELAN transcript, returning the model's predicted
# transcriptions either:
#
#   - as an AVATecH XML tier file (when run inside ELAN as a local recognizer,
#     or on the CLI when `--output-tier` is specified), or
#
#   - directly inside the ELAN `.eaf` transcript (updating existing tiers in
#     place while preserving ANNOTATION_IDs and dependent child tiers, or
#     creating/updating target tiers via `--target-tier` /
#     `--target-tier-template`).
#
# Works both when run directly under Python 3 and when compiled into a
# standalone executable/folder bundle via PyInstaller.
#
# Optional post-processing features (controlled via CMDI or CLI flags):
#
#   1. Enclosing contiguous sequences of English words in matching tags
#      (e.g., `[e]...[/e]` or `«...»`), keeping boundary pause markers outside.
#
#   2. Restoring English proper-noun and first-person 'I' capitalization using
#      an offline POS-tagger + gazetteer + optional `custom_proper_nouns.txt`.
#
#   3. Inserting user-specified short (roughly syllable-scaled, e.g. `[.]`) and
#      long (e.g. `[..]`) pause markers within utterances using CTC frame-level
#      token alignments (for omniASR_CTC_* models) or speech-rate-adaptive
#      acoustic silence + syllable alignment (for omniASR_LLM_* models).
#
# Offline / turnkey bundling:
#
#   - Place `default.pt` next to the executable/script to use it automatically
#     when `checkpoint` is left empty.
#
#   - Optionally place `tokenizer.model` (or `default.model`) next to the
#     executable/script for offline tokenizer loading.
#
#   - Optionally place `custom_proper_nouns.txt` (one proper name or multi-word
#     place name per line) next to the executable/script to customize proper
#     noun capitalization for local community/place names.
#
# Multi-tier CLI examples:
#
#   # Transcribe two tiers in place inside recording.eaf (creates
#   # recording.eaf.bak):
#   ./omni-asr-elan \
#       --source recording.wav \
#       --input-tier Speaker1 \
#       --input-tier Speaker2 \
#       recording.eaf
#
#   # Transcribe all tiers whose name matches a regex (or linguistic type),
#   # storing results in "{tier}-ASR" tiers in a separate output .eaf:
#   ./omni-asr-elan \
#       --input-tier-regex "^SPK[0-9]+$" \
#       --target-tier-template "{tier}-ASR" \
#       --english-open-tag "[e]" --english-close-tag "[/e]" \
#       --capitalize-english ProperNouns \
#       --short-pause-marker "[.]" --long-pause-marker "[..]" \
#       --output-eaf recording_asr.eaf \
#       recording.eaf
#
#   # Default in-place update: transcribe two specific tiers directly inside
#   # recording.eaf (automatically creates recording.eaf.bak first, and auto-
#   # detects recording.wav from the EAF header if --source is omitted):
#   ./omni-asr-elan \
#       --input-tier "Speaker1-Utterances" \
#       --input-tier "Speaker2-Utterances" \
#       --english-open-tag "[e]" --english-close-tag "[/e]" \
#       --capitalize-english ProperNouns \
#       --short-pause-marker "[.]" --long-pause-marker "[..]" \
#       recording.eaf
#
#   # Match all tiers of linguistic type "utterance" (or matching a regex) and
#   # write predictions into new/existing "{tier}-ASR" tiers in a new .eaf
#   # copy:
#   ./omni-asr-elan \
#       --source recording.wav \
#       --input-tier-type "utterance" \
#       --target-tier-template "{tier}-ASR" \
#       --output-eaf recording_transcribed.eaf \
#       recording.eaf
#
#   # Match tiers by name regex and update an existing associated/parallel tier
#   # for each speaker in place without creating a .bak file:
#   ./omni-asr-elan \
#       --input-tier-regex "^SPK[0-9]+-Seg$" \
#       --target-tier-template "{tier}-OmniASR" \
#       --no-backup \
#       recording.eaf

import html
import logging
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import urllib.parse
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import torch


def get_app_dir():
    """Return the directory containing the executable (when frozen by
    PyInstaller) or the directory containing omni-asr-elan.py."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def get_bundled_resource_dir():
    """Return PyInstaller's _MEIPASS directory if frozen, otherwise app dir."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return get_app_dir()


def find_ffmpeg_executable():
    """Locate ffmpeg in (1) PyInstaller's unpacked bundle (_MEIPASS),
    (2) the recognizer's own directory, (3) imageio_ffmpeg, or (4) system PATH."""
    exe_name = "ffmpeg.exe" if platform.system() == "Windows" else "ffmpeg"

    search_dirs = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        search_dirs.append(sys._MEIPASS)
        search_dirs.append(os.path.join(sys._MEIPASS, "bin"))
    search_dirs.append(get_app_dir())

    for d in search_dirs:
        candidate = os.path.join(d, exe_name)
        if os.path.isfile(candidate):
            if (
                platform.system() != "Windows"
                and not os.access(candidate, os.X_OK)
            ):
                try:
                    os.chmod(candidate, 0o755)
                except OSError:
                    pass
            return candidate

    try:
        import imageio_ffmpeg
        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and os.path.isfile(bundled):
            return bundled
    except Exception:
        pass

    return shutil.which("ffmpeg")


# Point pydub at our bundled ffmpeg while suppressing pydub's import-time
# RuntimeWarning on machines without a system-wide ffmpeg in PATH.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    from pydub import AudioSegment

_FFMPEG_BIN = find_ffmpeg_executable()
if _FFMPEG_BIN:
    AudioSegment.converter = _FFMPEG_BIN


# Default checkpoint filename looked up next to the executable / script.
DEFAULT_CHECKPOINT_FILENAME = "default.pt"
CUSTOM_PROPER_NOUNS_FILENAME = "custom_proper_nouns.txt"

# Sample rate expected by Omnilingual-ASR / Wav2Vec2 encoders (Hz).
TARGET_SAMPLE_RATE = 16000

# Minimum duration of annotations to apply ASR to (in milliseconds).
MIN_ANNOTATION_DUR_MS = 100

# Standard Omnilingual-ASR CTC and non-Unlimited LLM pipelines reject single
# clips >= 40 seconds. Annotations longer than MAX_CLIP_DUR_MS are split into
# chunks near low-energy boundaries and concatenated.
MAX_CLIP_DUR_MS = 38000
CHUNK_SEARCH_WINDOW_MS = 3000
CHUNK_RMS_FRAME_MS = 50

# Pause-estimation constants (scaled relative to local articulated syllable rate).
DEFAULT_SEC_PER_SYLLABLE = 0.22
MIN_SEC_PER_SYLLABLE = 0.13
MAX_SEC_PER_SYLLABLE = 0.48
SHORT_PAUSE_SYLLABLE_MULT = 1.55
LONG_PAUSE_SYLLABLE_MULT = 3.10


# Map official Omnilingual-ASR model cards to (family, arch, default_tokenizer).
MODEL_CARD_SPECS = {
    # v2 CTC models
    "omniASR_CTC_300M_v2": ("wav2vec2_asr", "300m_v2", "omniASR_tokenizer_written_v2"),
    "omniASR_CTC_1B_v2":   ("wav2vec2_asr", "1b_v2",   "omniASR_tokenizer_written_v2"),
    "omniASR_CTC_3B_v2":   ("wav2vec2_asr", "3b_v2",   "omniASR_tokenizer_written_v2"),
    "omniASR_CTC_7B_v2":   ("wav2vec2_asr", "7b_v2",   "omniASR_tokenizer_written_v2"),
    # v2 LLM models
    "omniASR_LLM_300M_v2": ("wav2vec2_llama", "300m_v2", "omniASR_tokenizer_written_v2"),
    "omniASR_LLM_1B_v2":   ("wav2vec2_llama", "1b_v2",   "omniASR_tokenizer_written_v2"),
    "omniASR_LLM_3B_v2":   ("wav2vec2_llama", "3b_v2",   "omniASR_tokenizer_written_v2"),
    "omniASR_LLM_7B_v2":   ("wav2vec2_llama", "7b_v2",   "omniASR_tokenizer_written_v2"),
    # v2 Unlimited-length LLM models
    "omniASR_LLM_Unlimited_300M_v2": ("wav2vec2_llama", "300m_unlimited_v2", "omniASR_tokenizer_written_v2"),
    "omniASR_LLM_Unlimited_1B_v2":   ("wav2vec2_llama", "1b_unlimited_v2",   "omniASR_tokenizer_written_v2"),
    "omniASR_LLM_Unlimited_3B_v2":   ("wav2vec2_llama", "3b_unlimited_v2",   "omniASR_tokenizer_written_v2"),
    "omniASR_LLM_Unlimited_7B_v2":   ("wav2vec2_llama", "7b_unlimited_v2",   "omniASR_tokenizer_written_v2"),
    # v1 CTC models
    "omniASR_CTC_300M": ("wav2vec2_asr", "300m", "omniASR_tokenizer_v1"),
    "omniASR_CTC_1B":   ("wav2vec2_asr", "1b",   "omniASR_tokenizer_v1"),
    "omniASR_CTC_3B":   ("wav2vec2_asr", "3b",   "omniASR_tokenizer_v1"),
    "omniASR_CTC_7B":   ("wav2vec2_asr", "7b",   "omniASR_tokenizer_v1"),
    # v1 LLM models
    "omniASR_LLM_300M": ("wav2vec2_llama", "300m", "omniASR_tokenizer_v1"),
    "omniASR_LLM_1B":   ("wav2vec2_llama", "1b",   "omniASR_tokenizer_v1"),
    "omniASR_LLM_3B":   ("wav2vec2_llama", "3b",   "omniASR_tokenizer_v1"),
    "omniASR_LLM_7B":   ("wav2vec2_llama", "7b",   "omniASR_tokenizer_v7"),
}


# ===========================================================================
# Checkpoint & Model Pipeline Loading
# ===========================================================================

def get_default_checkpoint_path():
    """Return the path to `default.pt` if placed in the recognizer folder
    alongside the executable/script (or empty string if not bundled)."""
    app_dir = Path(get_app_dir())
    candidates = [
        app_dir / DEFAULT_CHECKPOINT_FILENAME,
        app_dir / "checkpoints" / DEFAULT_CHECKPOINT_FILENAME,
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand.resolve())
    return ""


def find_local_tokenizer_file(ckpt_path=None, default_tokenizer_name=""):
    """Search for a bundled SentencePiece `.model` tokenizer file next to the
    checkpoint or in the recognizer's application directory."""
    search_dirs = []
    if ckpt_path is not None:
        p = Path(ckpt_path)
        ckpt_dir = p if p.is_dir() else p.parent
        search_dirs.append(ckpt_dir)
        if ckpt_dir.parent != ckpt_dir:
            search_dirs.append(ckpt_dir.parent)

    app_dir = Path(get_app_dir())
    if app_dir not in search_dirs:
        search_dirs.append(app_dir)

    explicit_names = []
    if default_tokenizer_name:
        explicit_names.append(f"{default_tokenizer_name}.model")
    explicit_names.extend([
        "tokenizer.model",
        "default.model",
        "omniASR_tokenizer_written_v2.model",
        "omniASR_tokenizer_v1.model",
        "omniASR_tokenizer_v7.model",
        "omniASR_tokenizer.model",
    ])

    for d in search_dirs:
        if not d.is_dir():
            continue
        for fname in explicit_names:
            cand = d / fname
            if cand.is_file():
                return cand.resolve()
        wildcard_matches = sorted(d.glob("*tokenizer*.model"))
        if wildcard_matches:
            return wildcard_matches[0].resolve()

    return None


def select_device_and_dtype(requested_device="auto"):
    """Choose the PyTorch device and floating-point dtype for inference."""
    req = (requested_device or "auto").strip().lower()

    if req in ("auto", "cuda"):
        if torch.cuda.is_available() and torch.backends.cuda.is_built():
            if torch.cuda.is_bf16_supported():
                return torch.device("cuda"), torch.bfloat16
            return torch.device("cuda"), torch.float16
        if req == "cuda":
            print(
                "WARNING: CUDA requested but unavailable; falling back to CPU.",
                file=sys.stderr,
                flush=True,
            )
            return torch.device("cpu"), torch.float32

    if req in ("auto", "mps"):
        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and torch.backends.mps.is_built()
            and platform.machine() in ("arm64", "aarch64")
        ):
            if req == "mps":
                return torch.device("mps"), torch.float32
        elif req == "mps":
            print(
                "WARNING: MPS requested but unavailable; falling back to CPU.",
                file=sys.stderr,
                flush=True,
            )

    return torch.device("cpu"), torch.float32


def resolve_checkpoint_target(raw_path):
    """Normalize a user-supplied file or directory path into the path format
    expected by fairseq2's `hub.load_custom_model()`."""
    p = Path(raw_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path '{p}' does not exist.")

    if p.is_dir():
        model_subdir = p / "model"
        if model_subdir.is_dir():
            return model_subdir
        if not (p / "pp_00").is_dir() and not (p / "model.yaml").is_file():
            pt_files = sorted(p.glob("*.pt"))
            if len(pt_files) == 1:
                return pt_files[0]
        return p

    if p.name in ("model.yaml", "config.yaml"):
        if (p.parent / "pp_00").is_dir():
            return p.parent

    for ancestor in p.parents:
        if (ancestor / "pp_00").is_dir() and re.match(
            r"^(pp_\d+|tp_\d+|sdp_\d+\.pt)$", p.name
        ):
            return ancestor

    return p


def _get_model_hub(family):
    """Retrieve the fairseq2 model hub accessor for CTC or LLM OmniASR models."""
    if family == "wav2vec2_asr":
        try:
            from fairseq2.models.wav2vec2.asr import get_wav2vec2_asr_model_hub
            return get_wav2vec2_asr_model_hub()
        except ImportError:
            from fairseq2.models.wav2vec2.asr.hub import get_wav2vec2_asr_model_hub
            return get_wav2vec2_asr_model_hub()
    elif family == "wav2vec2_llama":
        from omnilingual_asr.models.wav2vec2_llama import (
            get_wav2vec2_llama_model_hub,
        )
        return get_wav2vec2_llama_model_hub()
    else:
        raise ValueError(f"Unsupported Omnilingual-ASR model family: '{family}'")


def _try_load_local_tokenizer_file(local_model_file, default_tokenizer_name):
    """Instantiate an Omnilingual-ASR / fairseq2 tokenizer directly from a
    local SentencePiece `.model` file without downloading remote assets."""
    loader_attempts = [
        (
            "omnilingual_asr.models.wav2vec2_llama.tokenizer",
            "load_omniasr_tokenizer",
        ),
        (
            "fairseq2.models.nllb.tokenizer",
            "CharTokenizer",
        ),
        (
            "fairseq2.data.tokenizers.char_tokenizer",
            "load_char_tokenizer",
        ),
    ]
    for mod_name, attr_name in loader_attempts:
        try:
            mod = __import__(mod_name, fromlist=[attr_name])
            fn_or_cls = getattr(mod, attr_name)
            return fn_or_cls(local_model_file)
        except Exception:
            pass

    try:
        from fairseq2.data.tokenizers import get_tokenizer_hub
        tok_hub = get_tokenizer_hub()
        if hasattr(tok_hub, "load_custom_tokenizer"):
            return tok_hub.load_custom_tokenizer(
                local_model_file, default_tokenizer_name
            )
    except Exception:
        pass

    try:
        from fairseq2.assets import AssetCard, get_asset_store
        try:
            from fairseq2.data.tokenizers.hub import load_tokenizer
        except ImportError:
            from omnilingual_asr.models.inference.pipeline import load_tokenizer

        store = get_asset_store()
        base_card = store.retrieve_card(default_tokenizer_name)
        raw_meta = dict(base_card.metadata)
        local_uri = local_model_file.as_uri()
        raw_meta["tokenizer"] = local_uri
        if "uri" in raw_meta:
            raw_meta["uri"] = local_uri
        local_card = AssetCard(name=base_card.name, metadata=raw_meta)
        return load_tokenizer(local_card)
    except Exception:
        return None


def _load_omni_tokenizer(base_model_card, default_tokenizer_name, ckpt_path=None):
    """Load the matching Omnilingual-ASR tokenizer from a bundled local `.model`
    file if available, falling back to fairseq2's asset hub."""
    local_tok_file = find_local_tokenizer_file(
        ckpt_path=ckpt_path,
        default_tokenizer_name=default_tokenizer_name,
    )
    if local_tok_file is not None:
        tok = _try_load_local_tokenizer_file(
            local_tok_file, default_tokenizer_name
        )
        if tok is not None:
            return tok

    try:
        from fairseq2.data.tokenizers.hub import load_tokenizer
    except ImportError:
        from omnilingual_asr.models.inference.pipeline import load_tokenizer

    candidates = [
        default_tokenizer_name,
        base_model_card,
        "omniASR_tokenizer_written_v2" if "_v2" in base_model_card else "omniASR_tokenizer",
        "omniASR_tokenizer_v1",
    ]
    seen = set()
    last_err = None
    for name in candidates:
        if not name or name in seen:
            continue
        seen.add(name)
        try:
            return load_tokenizer(name)
        except Exception as err:
            last_err = err

    raise RuntimeError(
        f"Could not load Omnilingual-ASR tokenizer for '{base_model_card}': {last_err}"
    )


def _build_uninitialized_model(hub, family, config, base_model_card, device, dtype):
    """Construct an uninitialized model skeleton from `config` without
    downloading pretrained base weights from the internet."""
    if config is not None:
        if hasattr(hub, "create_model"):
            try:
                return hub.create_model(config, device=device, dtype=dtype)
            except TypeError:
                return hub.create_model(config).to(device=device, dtype=dtype)
            except Exception:
                pass

        if family == "wav2vec2_asr":
            for mod_path in (
                "fairseq2.models.wav2vec2.asr.factory",
                "fairseq2.models.wav2vec2.asr",
            ):
                try:
                    mod = __import__(
                        mod_path, fromlist=["create_wav2vec2_asr_model"]
                    )
                    fn = getattr(mod, "create_wav2vec2_asr_model")
                    try:
                        return fn(config, device=device, dtype=dtype)
                    except TypeError:
                        return fn(config).to(device=device, dtype=dtype)
                except Exception:
                    pass
        elif family == "wav2vec2_llama":
            for mod_path in (
                "omnilingual_asr.models.wav2vec2_llama.factory",
                "omnilingual_asr.models.wav2vec2_llama",
            ):
                try:
                    mod = __import__(
                        mod_path, fromlist=["create_wav2vec2_llama_model"]
                    )
                    fn = getattr(mod, "create_wav2vec2_llama_model")
                    try:
                        return fn(config, device=device, dtype=dtype)
                    except TypeError:
                        return fn(config).to(device=device, dtype=dtype)
                except Exception:
                    pass

    from fairseq2.models.hub import load_model
    return load_model(base_model_card, device=device, dtype=dtype)


def _load_custom_weights_into_model(
    hub, family, base_model_card, arch, ckpt_target, device, dtype
):
    """Load a fine-tuned Omnilingual-ASR checkpoint using fairseq2's model hub,
    with offline fallback support for raw PyTorch state_dict or safetensors."""
    config = None
    if hasattr(hub, "get_model_config"):
        try:
            config = hub.get_model_config(base_model_card)
        except Exception:
            config = None
    if config is None and hasattr(hub, "get_arch_config"):
        config = hub.get_arch_config(arch)

    if config is not None and hasattr(hub, "load_custom_model"):
        try:
            return hub.load_custom_model(
                ckpt_target,
                config,
                device=device,
                dtype=dtype,
            )
        except TypeError:
            model = hub.load_custom_model(ckpt_target, config)
            return model.to(device=device, dtype=dtype)
        except Exception as primary_err:
            if ckpt_target.is_dir():
                raise primary_err
            manual_fallback_err = primary_err
    else:
        manual_fallback_err = None

    model = _build_uninitialized_model(
        hub=hub,
        family=family,
        config=config,
        base_model_card=base_model_card,
        device=device,
        dtype=dtype,
    )

    if ckpt_target.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        state_dict = load_file(str(ckpt_target), device=str(device))
    else:
        try:
            raw_obj = torch.load(
                str(ckpt_target), map_location=device, weights_only=True
            )
        except TypeError:
            raw_obj = torch.load(str(ckpt_target), map_location=device)
        except Exception:
            raw_obj = torch.load(
                str(ckpt_target), map_location=device, weights_only=False
            )

        if (
            isinstance(raw_obj, dict)
            and "model" in raw_obj
            and isinstance(raw_obj["model"], dict)
        ):
            state_dict = raw_obj["model"]
        elif isinstance(raw_obj, dict):
            state_dict = raw_obj
        else:
            if manual_fallback_err is not None:
                raise manual_fallback_err
            raise RuntimeError(
                f"Unrecognized checkpoint format in '{ckpt_target}'."
            )

    missing, _ = model.load_state_dict(state_dict, strict=False)
    if missing and len(missing) == len(list(model.state_dict().keys())):
        if manual_fallback_err is not None:
            raise manual_fallback_err
        raise RuntimeError(
            f"Checkpoint '{ckpt_target}' keys did not match '{base_model_card}'."
        )
    model.eval()
    return model


def load_omniasr_pipeline(
    base_model_card, checkpoint_path, requested_device="auto"
):
    """Initialize `ASRInferencePipeline` using explicit checkpoint, `default.pt`,
    or official base model card."""
    logging.getLogger(
        "torch.distributed.elastic.multiprocessing.redirects"
    ).setLevel(logging.ERROR)

    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    device, dtype = select_device_and_dtype(requested_device)

    if base_model_card not in MODEL_CARD_SPECS:
        raise ValueError(
            f"Unknown base_model '{base_model_card}'. Supported cards: "
            f"{', '.join(MODEL_CARD_SPECS.keys())}"
        )

    family, arch, default_tok = MODEL_CARD_SPECS[base_model_card]
    effective_ckpt = (checkpoint_path or "").strip() or get_default_checkpoint_path()

    if not effective_ckpt:
        try:
            pipeline = ASRInferencePipeline(
                model_card=base_model_card,
                device=device,
                dtype=dtype,
            )
        except TypeError:
            pipeline = ASRInferencePipeline(
                model_card=base_model_card,
                device=str(device),
            )
        return pipeline, family, "unlimited" in arch

    ckpt_target = resolve_checkpoint_target(effective_ckpt)
    hub = _get_model_hub(family)
    model = _load_custom_weights_into_model(
        hub=hub,
        family=family,
        base_model_card=base_model_card,
        arch=arch,
        ckpt_target=ckpt_target,
        device=device,
        dtype=dtype,
    )
    model.eval()

    tokenizer = _load_omni_tokenizer(
        base_model_card=base_model_card,
        default_tokenizer_name=default_tok,
        ckpt_path=ckpt_target,
    )

    try:
        pipeline = ASRInferencePipeline(
            model_card=None,
            model=model,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
        )
    except TypeError:
        pipeline = ASRInferencePipeline(
            model_card=None,
            model=model,
            tokenizer=tokenizer,
            device=str(device),
        )

    return pipeline, family, "unlimited" in arch


# ===========================================================================
# Word-Level Timestamps & Syllable-Scaled Pause Marker Insertion
# ===========================================================================

def _strip_combining_marks(text):
    """Strip Unicode combining diacritics (tone, nasal hooks, length marks) so
    decomposed vowel+tone sequences count as a single vowel nucleus."""
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _count_single_word_syllables(word):
    """Estimate spoken syllable count of a word. Uses English orthographic
    heuristics only for likely English words, and clean vowel-nucleus counting
    (preserving decomposed/composed tone & nasal diacritics) otherwise."""
    raw = word.strip()
    if not raw:
        return 0

    # Normalize and strip combining accents/hooks so e.g. 'a\u0301' or 'i\u0328\u0301'
    # collapses cleanly to its base vowel letter instead of splitting clusters.
    folded = _strip_combining_marks(raw.lower())
    # Treat glottal stops / ejectives (', ’, ʼ, ʔ) as consonant boundaries so
    # V'V counts as two syllables rather than one diphthong cluster.
    folded_glottal = re.sub(r"['’ʼʔ]", " ' ", folded)

    has_non_ascii = bool(re.search(r"[^\x00-\x7f]", raw))
    has_indigenous_orth = has_non_ascii or ("'" in raw[:-2] if len(raw) > 2 else False)

    if has_indigenous_orth or _NLP_HELPER.is_english_token(raw) != "yes":
        vowel_clusters = re.findall(r"[aeiouy]+", folded_glottal)
        if vowel_clusters:
            return max(1, len(vowel_clusters))
        # Syllabic nasals/liquids if no orthographic vowel is present
        return 1 if re.search(r"[a-z]", folded) else 0

    w_ascii = re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "", folded)
    w = w_ascii
    if not w or not re.search(r"[a-z]", w):
        return 0

    extra = 0
    if w in ("can't", "won't", "don't", "ain't", "shan't"):
        return 1
    if w.endswith("n't") and len(w) > 3:
        w = w[:-3]
        if w and w[-1] not in "aeiouy":
            extra += 1
    elif w.endswith("'s") and len(w) > 2:
        stem = w[:-2]
        if stem.endswith(("s", "z", "x", "ch", "sh", "ge", "ce", "se", "ze")):
            extra += 1
        w = stem
    elif w.endswith("'ll") and len(w) > 3:
        stem = w[:-3]
        if stem and stem[-1] not in "aeiouy":
            extra += 1
        w = stem
    elif w.endswith(("'ve", "'re", "'d", "'m")):
        w = re.sub(r"'(?:ve|re|d|m)$", "", w)

    w = re.sub(r"[^a-z]", "", w)
    if not w:
        return max(1, extra)
    if len(w) <= 3:
        return max(1, 1 + extra)

    vowel_groups = re.findall(r"[aeiouy]+", w)
    count = len(vowel_groups)

    if w.endswith("e"):
        if w.endswith("le") and len(w) > 2 and w[-3] not in "aeiouy":
            pass
        elif w.endswith(("ee", "oe", "ye")):
            pass
        else:
            count -= 1

    if w.endswith("es") and len(w) > 3:
        stem = w[:-2]
        if not stem.endswith(("s", "z", "x", "ch", "sh", "g", "c")):
            count -= 1

    if w.endswith("ed") and len(w) > 3:
        stem = w[:-2]
        if stem.endswith(("t", "d")):
            pass
        elif stem.endswith("l") and len(stem) > 1 and stem[-2] not in "aeiouy":
            pass
        else:
            count -= 1

    if w.endswith("ely") and len(w) > 4 and w[-4] not in "aeiouy":
        count -= 1

    if re.search(r"(?:ci|ti)ally$", w):
        count += 1

    w_no_shun = re.sub(r"(?:ti|si|ci|gi)(?:on|al|an|ous|ent|ence|ate)", "", w)
    count += len(re.findall(r"(?:ia|io|iu|ua|uo|eo)", w_no_shun))
    if re.search(r"(?:^|[^cgl])ea(?:l|t|ct|r$|$)", w):
        count += 1
    if w.endswith("ism"):
        count += 1

    return max(1, count + extra)


def count_syllables(word):
    """Estimate spoken syllables in an orthographic word."""
    w = word.strip()
    if not w or (w.startswith("[") and w.endswith("]")):
        return 0
    if "-" in w:
        parts = [p for p in w.split("-") if p]
        if parts:
            return max(1, sum(_count_single_word_syllables(p) for p in parts))
    return _count_single_word_syllables(w)


def estimate_recording_noise_floor(converted_audio):
    """Estimate the recording's background RMS noise floor (in normalized
    float32 amplitude) across up to 10 minutes of the audio file so tightly
    trimmed speech annotations do not mistake soft consonants for room silence."""
    total_ms = len(converted_audio)
    if total_ms < 200:
        return 0.0

    # Sample up to 60 evenly spaced 2-second windows across the recording
    win_ms = min(2000, total_ms)
    n_wins = min(60, max(1, total_ms // win_ms))
    step_ms = max(1, (total_ms - win_ms) // max(1, n_wins - 1)) if n_wins > 1 else 0

    frame_samples = int(0.02 * TARGET_SAMPLE_RATE)
    rms_chunks = []
    for i in range(n_wins):
        start_ms = min(total_ms - win_ms, i * step_ms)
        arr = clip_to_float32_numpy(converted_audio[start_ms : start_ms + win_ms])
        nf = len(arr) // frame_samples
        if nf > 0:
            frames = arr[: nf * frame_samples].reshape(nf, frame_samples)
            rms_chunks.append(np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12))

    if not rms_chunks:
        return 0.0

    all_rms = np.concatenate(rms_chunks)
    # 8th percentile captures typical inter-utterance background room tone
    return float(np.percentile(all_rms, 8))


def _compute_utterance_silence_mask(waveform_np, recording_noise_floor=0.0):
    """Return `(frame_rms, silence_thresh, is_voiced)` on 20 ms frames using a
    dB-domain threshold anchored to the utterance's vowel peaks (-26 dB) and
    the recording's background noise floor."""
    frame_len = int(0.02 * TARGET_SAMPLE_RATE)
    n_frames = max(1, len(waveform_np) // frame_len)
    trimmed = waveform_np[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)

    # Smooth with a 3-frame (60 ms) moving window so single-frame glottal/stop
    # release transients do not shatter or prematurely cut voiced islands.
    if n_frames >= 3:
        padded = np.pad(rms, (1, 1), mode="edge")
        rms_smooth = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]
    else:
        rms_smooth = rms

    p90 = float(np.percentile(rms_smooth, 90))
    if p90 <= 1e-5:
        return rms_smooth, 0.0, np.zeros(n_frames, dtype=bool)

    # -26 dB below 90th-percentile vowel peak (~0.05x linear RMS).
    peak_rel_thresh = p90 * 0.05

    # Only use the clip's own low percentile if the clip clearly contains a
    # bimodal speech-vs-noise floor (p10 >22 dB below p90).
    p10 = float(np.percentile(rms_smooth, 10))
    local_floor = (p10 * 1.6) if (p10 < p90 * 0.08) else 0.0
    global_floor = (
        min(recording_noise_floor * 2.2, p90 * 0.10)
        if recording_noise_floor > 0.0
        else 0.0
    )

    silence_thresh = max(peak_rel_thresh, local_floor, global_floor)
    is_voiced = rms_smooth >= silence_thresh

    # Add 1-frame (20 ms) onset/offset collar around voiced regions so soft
    # fricatives, aspirates, and nasal onsets are not shaved into pause time.
    if n_frames >= 3 and np.any(is_voiced):
        dilated = is_voiced.copy()
        dilated[1:] |= is_voiced[:-1]
        dilated[:-1] |= is_voiced[1:]
        is_voiced = dilated

    return rms_smooth, silence_thresh, is_voiced


def _extract_ctc_word_timestamps(pipeline, waveform_np, decoded_text):
    """Extract frame-level CTC argmax word timestamps (in seconds) directly
    from `pipeline.model` and `pipeline.tokenizer` for `omniASR_CTC_*` models."""
    words = decoded_text.strip().split()
    if not words:
        return []

    model = getattr(pipeline, "model", None)
    tokenizer = getattr(pipeline, "tokenizer", None)
    if model is None or tokenizer is None:
        return None

    try:
        param = next(model.parameters())
        device = param.device
        dtype = param.dtype
        total_dur_sec = float(len(waveform_np)) / float(TARGET_SAMPLE_RATE)
        if total_dur_sec <= 0.0:
            return None

        wav_t = torch.from_numpy(waveform_np).to(device=device, dtype=torch.float32)
        if wav_t.numel() > 1:
            std = wav_t.std()
            if std > 1e-6:
                wav_t = (wav_t - wav_t.mean()) / std
        wav_t = wav_t.to(dtype=dtype).unsqueeze(0)

        logits = None
        with torch.inference_mode():
            try:
                from fairseq2.nn import BatchLayout
                layout = BatchLayout(wav_t.shape, seq_lens=[wav_t.shape[1]], device=device)
                out = model(wav_t, layout)
                logits = getattr(out, "logits", out[0] if isinstance(out, tuple) else out)
            except Exception:
                pass

            if logits is None:
                try:
                    from fairseq2.models.sequence import SequenceBatch
                    batch = SequenceBatch(seqs=wav_t, padding_mask=None)
                    out = model(batch)
                    logits = getattr(out, "logits", out[0] if isinstance(out, tuple) else out)
                except Exception:
                    pass

            if logits is None and all(
                hasattr(model, attr)
                for attr in ("encoder_frontend", "encoder", "final_proj")
            ):
                try:
                    from fairseq2.nn import BatchLayout
                    layout = BatchLayout(wav_t.shape, seq_lens=[wav_t.shape[1]], device=device)
                    seqs, layout = model.encoder_frontend(wav_t, layout)
                    seqs, layout = model.encoder(seqs, layout)
                    logits = model.final_proj(seqs)
                except Exception:
                    pass

        if logits is None or logits.ndim != 3:
            return None

        pred_ids = torch.argmax(logits[0], dim=-1).detach().cpu().tolist()
        num_frames = len(pred_ids)
        if num_frames == 0:
            return None

        frame_dur = total_dur_sec / float(num_frames)

        vocab_info = getattr(tokenizer, "vocab_info", None) or getattr(
            model, "target_vocab_info", None
        )
        special_ids = {0}
        for attr in ("pad_idx", "bos_idx", "eos_idx", "unk_idx"):
            val = getattr(vocab_info, attr, None) if vocab_info is not None else None
            if val is not None:
                special_ids.add(int(val))

        decoder = (
            tokenizer.create_decoder()
            if hasattr(tokenizer, "create_decoder")
            else None
        )

        def decode_single_token(tok_id):
            if decoder is not None:
                try:
                    t_tensor = torch.tensor([tok_id], dtype=torch.int64)
                    return str(decoder(t_tensor))
                except Exception:
                    pass
            if hasattr(tokenizer, "model") and hasattr(tokenizer.model, "id_to_piece"):
                return tokenizer.model.id_to_piece(tok_id)
            return ""

        collapsed_tokens = []
        i = 0
        while i < num_frames:
            tid = pred_ids[i]
            j = i + 1
            while j < num_frames and pred_ids[j] == tid:
                j += 1
            if tid not in special_ids:
                if hasattr(tokenizer, "index_to_token"):
                    try:
                        piece = tokenizer.index_to_token(tid)
                    except Exception:
                        piece = decode_single_token(tid)
                else:
                    piece = decode_single_token(tid)
                collapsed_tokens.append({
                    "id": tid,
                    "piece": piece,
                    "start": i * frame_dur,
                    "end": j * frame_dur,
                })
            i = j

        if not collapsed_tokens:
            return None

        aligned_words = []
        cur_chars = []
        cur_start = None
        cur_end = None

        for tok in collapsed_tokens:
            piece = tok["piece"]
            if not piece:
                continue

            starts_new_word = piece.startswith(("▁", " ", "|"))
            clean_piece = piece.replace("▁", " ").replace("|", " ")

            if clean_piece.strip() == "":
                if cur_chars:
                    aligned_words.append({
                        "text": "".join(cur_chars).strip(),
                        "start": cur_start,
                        "end": cur_end,
                    })
                    cur_chars = []
                    cur_start = None
                    cur_end = None
                continue

            if starts_new_word and cur_chars:
                aligned_words.append({
                    "text": "".join(cur_chars).strip(),
                    "start": cur_start,
                    "end": cur_end,
                })
                cur_chars = []
                cur_start = None
                cur_end = None

            parts = clean_piece.split(" ")
            for p_idx, part in enumerate(parts):
                if p_idx > 0 and cur_chars:
                    aligned_words.append({
                        "text": "".join(cur_chars).strip(),
                        "start": cur_start,
                        "end": cur_end,
                    })
                    cur_chars = []
                    cur_start = None
                    cur_end = None
                if part:
                    if cur_start is None:
                        cur_start = tok["start"]
                    cur_end = tok["end"]
                    cur_chars.append(part)

        if cur_chars:
            aligned_words.append({
                "text": "".join(cur_chars).strip(),
                "start": cur_start,
                "end": cur_end,
            })

        aligned_words = [w for w in aligned_words if w["text"]]
        if not aligned_words:
            return None

        if len(aligned_words) == len(words):
            for aw, surf in zip(aligned_words, words):
                aw["text"] = surf
        return aligned_words
    except Exception:
        return None


def _estimate_acoustic_word_timestamps(
    waveform_np,
    decoded_text,
    recording_noise_floor=0.0,
    pause_scale=1.0,
):
    """Speech-rate-adaptive timestamp & pause estimator for autoregressive LLM
    checkpoints (`omniASR_LLM_*`) where CTC frame alignments do not exist."""
    words = decoded_text.strip().split()
    if not words:
        return []

    total_samples = len(waveform_np)
    total_dur = float(total_samples) / float(TARGET_SAMPLE_RATE)
    if total_dur <= 0.05 or len(words) == 1:
        return [{"text": w, "start": 0.0, "end": total_dur} for w in words]

    rms, silence_thresh, is_voiced = _compute_utterance_silence_mask(
        waveform_np, recording_noise_floor=recording_noise_floor
    )
    n_frames = len(rms)
    if silence_thresh <= 0.0 or not np.any(is_voiced):
        return [{"text": w, "start": 0.0, "end": total_dur} for w in words]

    # Trim leading/trailing silence before estimating preliminary speech rate
    voiced_idxs = np.flatnonzero(is_voiced)
    active_span_sec = max(
        0.04, float(voiced_idxs[-1] - voiced_idxs[0] + 1) * 0.02
    )
    syl_weights = [max(1, count_syllables(w)) for w in words]
    total_syl = float(sum(syl_weights))

    # Pass 1: Preliminary syllable rate from raw voiced frames (resistant to
    # consonant-closure fragmentation).
    raw_voiced_sec = max(0.04, float(np.sum(is_voiced)) * 0.02)
    prelim_sec_per_syl = max(
        MIN_SEC_PER_SYLLABLE,
        min(
            MAX_SEC_PER_SYLLABLE,
            0.5 * (raw_voiced_sec / total_syl)
            + 0.5 * min(active_span_sec / total_syl, MAX_SEC_PER_SYLLABLE),
        ),
    )

    # Bridge consonant/ejective/glottal closures shorter than 0.90x a syllable
    # (scaled by pause_scale, with a 130 ms physiological minimum for geminates/stops).
    min_true_pause_sec = max(
        0.13, 0.90 * prelim_sec_per_syl * float(pause_scale or 1.0)
    )
    max_closure_frames = max(6, int(round(min_true_pause_sec / 0.02)))

    idx = 0
    while idx < n_frames:
        if not is_voiced[idx]:
            j = idx + 1
            while j < n_frames and not is_voiced[j]:
                j += 1
            if idx > 0 and j < n_frames and (j - idx) <= max_closure_frames:
                is_voiced[idx:j] = True
            idx = j
        else:
            idx += 1

    islands = []
    idx = 0
    while idx < n_frames:
        if is_voiced[idx]:
            j = idx + 1
            while j < n_frames and is_voiced[j]:
                j += 1
            islands.append((idx * 0.02, j * 0.02, float(np.sum(rms[idx:j]))))
            idx = j
        else:
            idx += 1

    if not islands:
        return [{"text": w, "start": 0.0, "end": total_dur} for w in words]

    island_durs = [max(0.02, end - start) for start, end, _ in islands]
    total_voiced_dur = float(sum(island_durs))

    cum_word_fracs = np.cumsum(syl_weights) / total_syl
    cum_island_fracs = np.cumsum(island_durs) / total_voiced_dur

    island_buckets = [[] for _ in islands]
    for w_idx, w_frac in enumerate(cum_word_fracs):
        prev_frac = 0.0 if w_idx == 0 else cum_word_fracs[w_idx - 1]
        mid_frac = 0.5 * (prev_frac + w_frac)
        target_island = int(
            np.searchsorted(cum_island_fracs, mid_frac, side="left")
        )
        target_island = min(len(islands) - 1, max(0, target_island))
        island_buckets[target_island].append(w_idx)

    aligned = []
    for (isl_start, isl_end, _), bucket in zip(islands, island_buckets):
        if not bucket:
            continue
        b_syls = [syl_weights[i] for i in bucket]
        b_tot = float(sum(b_syls))
        cursor = isl_start
        isl_span = max(0.02, isl_end - isl_start)
        for i_pos, w_idx in enumerate(bucket):
            dur = isl_span * (b_syls[i_pos] / b_tot)
            aligned.append({
                "text": words[w_idx],
                "start": cursor,
                "end": cursor + dur,
            })
            cursor += dur

    return aligned


def _gap_is_acoustically_quiet(
    waveform_np, gap_start_sec, gap_end_sec, silence_thresh, p90_rms
):
    """Verify that a candidate inter-word gap contains a genuine drop in
    acoustic energy (prevents CTC token-spike gaps during continuous voicing
    or low-contrast consonant transitions from triggering false pause markers)."""
    if waveform_np is None or len(waveform_np) == 0 or p90_rms <= 1e-6:
        return True

    s_idx = max(0, int(round(gap_start_sec * TARGET_SAMPLE_RATE)))
    e_idx = min(len(waveform_np), int(round(gap_end_sec * TARGET_SAMPLE_RATE)))
    if e_idx - s_idx < int(0.04 * TARGET_SAMPLE_RATE):
        return False

    seg = waveform_np[s_idx:e_idx]
    frame_len = int(0.02 * TARGET_SAMPLE_RATE)
    nf = len(seg) // frame_len
    if nf <= 0:
        seg_rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        return seg_rms <= max(silence_thresh * 1.35, p90_rms * 0.08)

    frames = seg[: nf * frame_len].reshape(nf, frame_len)
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    # Require at least 65% of the gap's frames to be quiet and the median energy
    # of the gap to sit well below active speech (-22 dB vs p90).
    quiet_ceil = max(silence_thresh * 1.25, p90_rms * 0.07)
    frac_quiet = float(np.mean(f_rms <= quiet_ceil))
    median_rms = float(np.median(f_rms))
    return frac_quiet >= 0.65 and median_rms <= max(
        silence_thresh * 1.15, p90_rms * 0.08
    )


def build_token_stream_with_pauses(
    raw_text,
    aligned_words=None,
    short_pause_marker="",
    long_pause_marker="",
    waveform_np=None,
    recording_noise_floor=0.0,
    pause_scale=1.0,
):
    """Build an ordered stream of `("word", str)` and `("pause", str)` items,
    inserting `short_pause_marker` and/or `long_pause_marker` at inter-word
    gaps that are both acoustically quiet and long relative to the utterance's
    articulated syllable rate."""
    clean_text = (raw_text or "").strip()
    if not clean_text:
        return []

    want_pauses = bool(short_pause_marker or long_pause_marker)
    if not want_pauses or not aligned_words or len(aligned_words) < 2:
        return [("word", w) for w in clean_text.split()]

    total_speech_dur = 0.0
    total_syllables = 0
    for w in aligned_words:
        dur = float(w["end"]) - float(w["start"])
        syls = count_syllables(w["text"])
        if dur > 0.0 and syls > 0:
            total_speech_dur += dur
            total_syllables += syls

    if total_syllables > 0 and total_speech_dur > 0.0:
        sec_per_syl = max(
            MIN_SEC_PER_SYLLABLE,
            min(MAX_SEC_PER_SYLLABLE, total_speech_dur / float(total_syllables)),
        )
    else:
        sec_per_syl = DEFAULT_SEC_PER_SYLLABLE

    scale = max(0.5, float(pause_scale or 1.0))
    short_min = SHORT_PAUSE_SYLLABLE_MULT * sec_per_syl * scale
    long_min = LONG_PAUSE_SYLLABLE_MULT * sec_per_syl * scale

    silence_thresh = 0.0
    p90_rms = 0.0
    if waveform_np is not None and len(waveform_np) > 0:
        rms_arr, silence_thresh, _ = _compute_utterance_silence_mask(
            waveform_np, recording_noise_floor=recording_noise_floor
        )
        if len(rms_arr) > 0:
            p90_rms = float(np.percentile(rms_arr, 90))

    stream = []
    for idx, w in enumerate(aligned_words):
        if idx > 0:
            prev_end = float(aligned_words[idx - 1]["end"])
            cur_start = float(w["start"])
            gap = cur_start - prev_end
            if gap >= short_min and _gap_is_acoustically_quiet(
                waveform_np, prev_end, cur_start, silence_thresh, p90_rms
            ):
                if long_pause_marker and gap >= long_min:
                    stream.append(("pause", long_pause_marker))
                elif short_pause_marker:
                    stream.append(("pause", short_pause_marker))
        stream.append(("word", w["text"]))

    return stream


# ===========================================================================
# English Span Detection, Proper-Noun Capitalization & Tagging
# ===========================================================================

_NON_ENGLISH_CHAR_RE = re.compile(
    r"[^A-Za-z0-9'’.,!?;:\-\"()\[\]/]"
)

_UNAMBIGUOUS_SHORT_EN = {
    "i", "i'm", "i'd", "i'll", "i've",
    "my", "me", "we", "us", "he", "it", "am", "is",
    "be", "do", "go", "so", "up", "at", "by", "of", "on", "or", "to", "if",
}
_CONTEXT_ONLY_SHORT_EN = {"a", "an", "in", "no", "oh", "ok", "uh", "um"}

_ALWAYS_CAPITALIZED_SINGLE = {
    "i": "I", "i'm": "I'm", "i've": "I've", "i'll": "I'll", "i'd": "I'd",
    "monday": "Monday", "mondays": "Mondays",
    "tuesday": "Tuesday", "tuesdays": "Tuesdays",
    "wednesday": "Wednesday", "wednesdays": "Wednesdays",
    "thursday": "Thursday", "thursdays": "Thursdays",
    "friday": "Friday", "fridays": "Fridays",
    "saturday": "Saturday", "saturdays": "Saturdays",
    "sunday": "Sunday", "sundays": "Sundays",
    "january": "January", "february": "February", "april": "April",
    "june": "June", "july": "July", "september": "September",
    "october": "October", "november": "November", "december": "December",
    "christmas": "Christmas", "easter": "Easter", "halloween": "Halloween",
    "thanksgiving": "Thanksgiving", "god": "God", "jesus": "Jesus",
    "bible": "Bible",
    "mr": "Mr", "mr.": "Mr.", "mrs": "Mrs", "mrs.": "Mrs.",
    "ms": "Ms", "ms.": "Ms.", "dr": "Dr", "dr.": "Dr.",
    "english": "English", "french": "French", "spanish": "Spanish",
    "german": "German", "cree": "Cree", "blackfoot": "Blackfoot",
    "stoney": "Stoney", "nakoda": "Nakoda", "dene": "Dene",
    "navajo": "Navajo", "apache": "Apache", "ojibwe": "Ojibwe",
    "inuktitut": "Inuktitut", "michif": "Michif", "tsuut'ina": "Tsuut'ina",
    "sarcee": "Sarcee", "sarsi": "Sarsi",
    "canada": "Canada", "canadian": "Canadian", "canadians": "Canadians",
    "america": "America", "american": "American", "americans": "Americans",
    "alberta": "Alberta", "albertan": "Albertan",
    "saskatchewan": "Saskatchewan", "manitoba": "Manitoba",
    "ontario": "Ontario", "quebec": "Quebec", "yukon": "Yukon",
    "nunavut": "Nunavut",
    "calgary": "Calgary", "edmonton": "Edmonton", "ottawa": "Ottawa",
    "toronto": "Toronto", "vancouver": "Vancouver", "winnipeg": "Winnipeg",
    "montreal": "Montreal", "regina": "Regina", "saskatoon": "Saskatoon",
    "lethbridge": "Lethbridge", "banff": "Banff", "canmore": "Canmore",
    "redwood": "Redwood", "bragg": "Bragg", "okotoks": "Okotoks",
    "cochrane": "Cochrane", "airdrie": "Airdrie",
    "montana": "Montana", "washington": "Washington", "california": "California",
    "texas": "Texas", "alaska": "Alaska", "arizona": "Arizona",
    "europe": "Europe", "european": "European",
    "africa": "Africa", "african": "African",
    "asia": "Asia", "asian": "Asian",
    "mexico": "Mexico", "mexican": "Mexican",
    "london": "London", "paris": "Paris",
}

_BUILTIN_MULTIWORD_PROPER = {
    ("british", "columbia"): ("British", "Columbia"),
    ("nova", "scotia"): ("Nova", "Scotia"),
    ("new", "brunswick"): ("New", "Brunswick"),
    ("new", "york"): ("New", "York"),
    ("new", "mexico"): ("New", "Mexico"),
    ("united", "states"): ("United", "States"),
    ("north", "america"): ("North", "America"),
    ("south", "america"): ("South", "America"),
    ("red", "deer"): ("Red", "Deer"),
    ("medicine", "hat"): ("Medicine", "Hat"),
    ("fort", "mcmurray"): ("Fort", "McMurray"),
    ("bragg", "creek"): ("Bragg", "Creek"),
    ("moose", "jaw"): ("Moose", "Jaw"),
    ("prince", "albert"): ("Prince", "Albert"),
    ("thunder", "bay"): ("Thunder", "Bay"),
    ("first", "nation"): ("First", "Nation"),
    ("first", "nations"): ("First", "Nations"),
}

_NEVER_PROPER_ALONE = {
    "yeah", "yep", "nope", "okay", "ok", "uh", "um", "hmm", "hm", "mhm",
    "oh", "ah", "eh", "hey", "hi", "hello", "bye", "well", "like", "just",
    "really", "maybe", "gonna", "wanna", "gotta", "kinda", "sorta", "cause",
    "cuz", "bout", "aint", "ain't", "dont", "don't", "cant", "can't",
    "wont", "won't", "didnt", "didn't", "doesnt", "doesn't", "isnt", "isn't",
    "wasnt", "wasn't", "arent", "aren't", "werent", "weren't", "hadnt",
    "hasnt", "havent", "wouldnt", "couldnt", "shouldnt", "lets", "let's",
    "thats", "that's", "whats", "what's", "heres", "here's", "theres",
    "there's", "whos", "who's", "hes", "he's", "shes", "she's", "its", "it's",
    "theyre", "they're", "weve", "we've", "youre", "you're", "yall", "y'all",
    "mom", "dad", "grandma", "grandpa", "auntie", "uncle", "bro", "sis",
    "today", "tomorrow", "yesterday", "tonight", "morning", "afternoon",
    "evening", "night", "winter", "spring", "summer", "fall", "autumn",
    "north", "south", "east", "west",
}


class _EnglishNlpHelper:
    """Lazy-initialized offline helper for English word detection (`wordfreq`)
    and proper-noun restoration (`nltk` POS tagger + `names` gazetteer +
    optional user `custom_proper_nouns.txt`)."""

    def __init__(self):
        self._initialized = False
        self._zipf_fn = None
        self._nltk_pos_tag = None
        self._known_names = set()
        self._custom_single = {}
        self._custom_multi = {}

    def ensure_loaded(self):
        if self._initialized:
            return
        self._initialized = True

        try:
            from wordfreq import zipf_frequency
            self._zipf_fn = zipf_frequency
        except Exception:
            self._zipf_fn = None

        try:
            import nltk
            for base_dir in (get_bundled_resource_dir(), get_app_dir()):
                cand_nltk = os.path.join(base_dir, "nltk_data")
                if os.path.isdir(cand_nltk) and cand_nltk not in nltk.data.path:
                    nltk.data.path.insert(0, cand_nltk)

            try:
                from nltk.corpus import names as nltk_names
                for fn in ("male.txt", "female.txt"):
                    for n in nltk_names.words(fn):
                        clean_n = n.strip().lower()
                        if len(clean_n) >= 2:
                            self._known_names.add(clean_n)
            except Exception:
                pass

            try:
                nltk.pos_tag(["hello", "world"])
                self._nltk_pos_tag = nltk.pos_tag
            except LookupError:
                self._nltk_pos_tag = None
        except Exception:
            self._nltk_pos_tag = None

        custom_path = os.path.join(get_app_dir(), CUSTOM_PROPER_NOUNS_FILENAME)
        if os.path.isfile(custom_path):
            try:
                with open(custom_path, "r", encoding="utf-8") as cf:
                    for raw_line in cf:
                        entry = raw_line.split("#", 1)[0].strip()
                        if not entry:
                            continue
                        parts = entry.split()
                        if len(parts) == 1:
                            self._custom_single[parts[0].lower()] = parts[0]
                        else:
                            key = tuple(p.lower() for p in parts)
                            self._custom_multi[key] = tuple(parts)
            except OSError:
                pass

    def english_zipf(self, word_lower):
        self.ensure_loaded()
        if self._zipf_fn is not None:
            try:
                return float(self._zipf_fn(word_lower, "en"))
            except Exception:
                return 0.0
        return 0.0

    def is_english_token(self, raw_token):
        self.ensure_loaded()
        stripped = raw_token.strip(".,!?;:\"'“”‘’()[]{}")
        if not stripped:
            return "ambiguous"

        if _NON_ENGLISH_CHAR_RE.search(stripped):
            return "no"

        if stripped.isdigit():
            return "ambiguous"

        low = stripped.lower().replace("’", "'")

        if low in self._custom_single or low in _ALWAYS_CAPITALIZED_SINGLE:
            return "yes"

        if "'" in low:
            if re.search(
                r"(?:n't|'s|'m|'re|'ve|'ll|'d|'clock)$", low
            ) or low in ("o'clock", "y'all", "ma'am"):
                stem = re.sub(r"(?:n't|'s|'m|'re|'ve|'ll|'d)$", "", low)
                if not stem or self.english_zipf(low) >= 2.5 or self.english_zipf(stem) >= 2.8:
                    return "yes"
            return "no"

        if len(low) <= 2:
            if low in _UNAMBIGUOUS_SHORT_EN:
                return "yes"
            if low in _CONTEXT_ONLY_SHORT_EN:
                return "ambiguous"
            return "no"

        z = self.english_zipf(low)
        if z >= 2.65:
            return "yes"

        if "-" in low:
            subparts = [p for p in low.split("-") if p]
            if len(subparts) >= 2 and all(
                self.english_zipf(p) >= 2.8 or p in _UNAMBIGUOUS_SHORT_EN
                for p in subparts
            ):
                return "yes"

        if len(low) >= 4 and low in self._known_names and z >= 2.0:
            return "yes"

        return "no"

    def restore_english_capitalization(
        self, word_tokens, capitalize_sentence_initial=False
    ):
        self.ensure_loaded()
        if not word_tokens:
            return []

        parsed = []
        for tok in word_tokens:
            m = re.match(r"^([^A-Za-z0-9']*)(.*?)([^A-Za-z0-9']*)$", tok)
            if m:
                lead, core, trail = m.group(1), m.group(2), m.group(3)
            else:
                lead, core, trail = "", tok, ""
            parsed.append([lead, core, trail])

        all_multi = {}
        all_multi.update(_BUILTIN_MULTIWORD_PROPER)
        all_multi.update(self._custom_multi)
        if all_multi:
            max_ngram = max(len(k) for k in all_multi)
            n_toks = len(parsed)
            idx = 0
            while idx < n_toks:
                matched_len = 0
                for span_len in range(min(max_ngram, n_toks - idx), 1, -1):
                    key = tuple(
                        parsed[idx + offset][1].lower().replace("’", "'")
                        for offset in range(span_len)
                    )
                    if key in all_multi:
                        repl = all_multi[key]
                        for offset in range(span_len):
                            parsed[idx + offset][1] = repl[offset]
                        matched_len = span_len
                        break
                idx += matched_len if matched_len else 1

        pos_tags_low = None
        pos_tags_titled = None
        if self._nltk_pos_tag is not None:
            clean_cores = [
                p[1].replace("’", "'") if p[1] else "." for p in parsed
            ]
            try:
                pos_tags_low = [tag for _, tag in self._nltk_pos_tag(clean_cores)]
                probed = []
                for idx_c, c in enumerate(clean_cores):
                    cl = c.lower()
                    if cl == "i" or cl.startswith("i'"):
                        probed.append("I" + c[1:])
                    elif (
                        idx_c > 0
                        and cl not in _NEVER_PROPER_ALONE
                        and (
                            cl in self._known_names
                            or self.english_zipf(cl) < 4.3
                        )
                        and cl.isalpha()
                    ):
                        probed.append(c.capitalize())
                    else:
                        probed.append(c)
                pos_tags_titled = [tag for _, tag in self._nltk_pos_tag(probed)]
            except Exception:
                pos_tags_low = None
                pos_tags_titled = None

        _TITLE_TRIGGERS = {
            "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "dr", "dr.",
            "uncle", "aunt", "auntie", "cousin", "chief", "elder",
            "father", "sister", "brother", "king", "queen", "prince",
            "princess", "president", "prime", "lake", "mount", "mt", "mt.",
            "fort", "ft", "ft.", "camp", "port", "saint", "st", "st.",
            "river", "creek", "valley", "county",
        }
        _MONTH_AMBIGUOUS = {"may", "march", "august"}
        _DATE_PREPS = {
            "in", "on", "by", "last", "next", "this", "every",
            "until", "since", "during", "late", "early", "mid",
        }

        for idx, (lead, core, trail) in enumerate(parsed):
            if not core:
                continue
            low = core.lower().replace("’", "'")

            poss_suffix = ""
            base_low = low
            if low.endswith("'s") and low not in (
                "it's", "that's", "what's", "let's", "who's",
                "he's", "she's", "there's", "here's",
            ):
                base_low = low[:-2]
                poss_suffix = core[-2:]

            if core[0].isupper():
                continue

            if base_low in self._custom_single:
                parsed[idx][1] = self._custom_single[base_low] + poss_suffix
                continue

            if base_low in _ALWAYS_CAPITALIZED_SINGLE:
                parsed[idx][1] = _ALWAYS_CAPITALIZED_SINGLE[base_low] + poss_suffix
                continue

            if base_low in _NEVER_PROPER_ALONE:
                continue

            prev_low = (
                parsed[idx - 1][1].lower().replace("’", "'") if idx > 0 else ""
            )

            if base_low in _MONTH_AMBIGUOUS:
                next_low = (
                    parsed[idx + 1][1].lower()
                    if idx + 1 < len(parsed)
                    else ""
                )
                if prev_low in _DATE_PREPS or re.match(r"^\d+(?:st|nd|rd|th)?$", next_low):
                    parsed[idx][1] = base_low.capitalize() + poss_suffix
                    continue

            if prev_low in _TITLE_TRIGGERS and (
                base_low in self._known_names or self.english_zipf(base_low) < 4.6
            ):
                parsed[idx][1] = base_low.capitalize() + poss_suffix
                if prev_low in ("lake", "mount", "fort", "port", "saint", "st", "st.", "chief"):
                    parsed[idx - 1][1] = parsed[idx - 1][1].capitalize()
                continue

            tag_low = pos_tags_low[idx] if pos_tags_low else ""
            tag_tit = pos_tags_titled[idx] if pos_tags_titled else ""
            z = self.english_zipf(base_low)

            if tag_low in ("NNP", "NNPS"):
                parsed[idx][1] = base_low.capitalize() + poss_suffix
                continue

            if tag_tit in ("NNP", "NNPS"):
                if base_low in self._known_names and z < 4.5:
                    parsed[idx][1] = base_low.capitalize() + poss_suffix
                    continue
                if 1.8 <= z < 3.3 and base_low.isalpha() and len(base_low) >= 4:
                    parsed[idx][1] = base_low.capitalize() + poss_suffix
                    continue

        if capitalize_sentence_initial:
            for item in parsed:
                if item[1] and item[1][0].isalpha():
                    item[1] = item[1][0].upper() + item[1][1:]
                    break

        return [f"{lead}{core}{trail}" for lead, core, trail in parsed]


_NLP_HELPER = _EnglishNlpHelper()


def postprocess_utterance(
    token_stream,
    english_open_tag="",
    english_close_tag="",
    capitalize_mode="Off",
    language_hint="",
):
    """Apply optional English capitalization and matching English span tags to a
    stream of `("word", text)` and `("pause", marker)` items."""
    if not token_stream:
        return ""

    use_tags = bool(english_open_tag or english_close_tag)
    cap_mode = (capitalize_mode or "Off").strip()
    use_cap = cap_mode in ("ProperNouns", "SentencesAndProperNouns")

    if not use_tags and not use_cap:
        return " ".join(val for _, val in token_stream).strip()

    force_all_english = (
        language_hint.strip().lower().startswith("eng_")
        and not use_tags
    )

    word_indices = [i for i, (kind, _) in enumerate(token_stream) if kind == "word"]
    if not word_indices:
        return " ".join(val for _, val in token_stream).strip()

    word_statuses = []
    for i in word_indices:
        tok_text = token_stream[i][1]
        if force_all_english:
            word_statuses.append("yes")
        else:
            word_statuses.append(_NLP_HELPER.is_english_token(tok_text))

    resolved_en = [s == "yes" for s in word_statuses]
    for w_pos, status in enumerate(word_statuses):
        if status == "ambiguous":
            left_en = resolved_en[w_pos - 1] if w_pos > 0 else False
            right_en = (
                word_statuses[w_pos + 1] == "yes"
                if w_pos + 1 < len(word_statuses)
                else False
            )
            if right_en or (left_en and right_en):
                resolved_en[w_pos] = True
            elif token_stream[word_indices[w_pos]][1].isdigit() and left_en:
                resolved_en[w_pos] = True

    item_is_en = [False] * len(token_stream)
    for w_pos, stream_idx in enumerate(word_indices):
        item_is_en[stream_idx] = resolved_en[w_pos]

    stream_mut = [list(item) for item in token_stream]
    if use_cap:
        first_word_stream_idx = word_indices[0]
        w_pos = 0
        while w_pos < len(word_indices):
            if resolved_en[w_pos]:
                run_end = w_pos + 1
                while run_end < len(word_indices) and resolved_en[run_end]:
                    run_end += 1
                run_stream_idxs = word_indices[w_pos:run_end]
                run_words = [stream_mut[s_i][1] for s_i in run_stream_idxs]
                cap_first = (
                    cap_mode == "SentencesAndProperNouns"
                    and run_stream_idxs[0] == first_word_stream_idx
                )
                capped = _NLP_HELPER.restore_english_capitalization(
                    run_words, capitalize_sentence_initial=cap_first
                )
                for s_i, new_w in zip(run_stream_idxs, capped):
                    stream_mut[s_i][1] = new_w
                w_pos = run_end
            else:
                if (
                    cap_mode == "SentencesAndProperNouns"
                    and word_indices[w_pos] == first_word_stream_idx
                ):
                    w0 = stream_mut[first_word_stream_idx][1]
                    if w0 and w0[0].isalpha():
                        stream_mut[first_word_stream_idx][1] = (
                            w0[0].upper() + w0[1:]
                        )
                w_pos += 1

    if not use_tags:
        return " ".join(val for _, val in stream_mut).strip()

    output_tokens = []
    n_items = len(stream_mut)
    i = 0
    while i < n_items:
        kind, val = stream_mut[i]
        if kind == "word" and item_is_en[i]:
            span_pieces = [val]
            j = i + 1
            while j < n_items:
                if stream_mut[j][0] == "word" and item_is_en[j]:
                    span_pieces.append(stream_mut[j][1])
                    j += 1
                elif stream_mut[j][0] == "pause":
                    k = j
                    while k < n_items and stream_mut[k][0] == "pause":
                        k += 1
                    if k < n_items and stream_mut[k][0] == "word" and item_is_en[k]:
                        while j < k:
                            span_pieces.append(stream_mut[j][1])
                            j += 1
                    else:
                        break
                else:
                    break

            en_text = " ".join(span_pieces)
            output_tokens.append(f"{english_open_tag}{en_text}{english_close_tag}")
            i = j
        else:
            output_tokens.append(val)
            i += 1

    return " ".join(output_tokens).strip()


# ===========================================================================
# Audio, AVATecH XML, and Direct Multi-Tier ELAN (.eaf) Read/Write Utilities
# ===========================================================================

def convert_source_audio(source_path):
    """Use bundled or system ffmpeg to convert `source_path` to a temporary
    16-bit mono 16 kHz WAV and load it into a pydub AudioSegment."""
    ffmpeg = find_ffmpeg_executable()
    if not ffmpeg:
        print(
            "ERROR: 'ffmpeg' executable not found (neither bundled nor in PATH)!",
            flush=True,
        )
        sys.exit(-1)

    if not os.path.isfile(source_path):
        print(f"ERROR: Input audio file '{source_path}' not found!", flush=True)
        sys.exit(-1)

    fd, tmp_wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        ret = subprocess.call(
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-v", "0",
                "-i", source_path,
                "-ac", "1",
                "-ar", str(TARGET_SAMPLE_RATE),
                "-sample_fmt", "s16",
                "-acodec", "pcm_s16le",
                tmp_wav_path,
            ],
            stdin=subprocess.DEVNULL,
        )
        if ret != 0:
            print(
                f"ERROR: ffmpeg exited with code {ret} while converting '{source_path}'.",
                flush=True,
            )
            sys.exit(-1)
        return AudioSegment.from_file(tmp_wav_path, format="wav")
    finally:
        if os.path.exists(tmp_wav_path):
            try:
                os.remove(tmp_wav_path)
            except OSError:
                pass


def clip_to_float32_numpy(clip):
    """Convert a mono 16-bit pydub AudioSegment clip into a 1-D float32 NumPy
    array normalized to [-1.0, 1.0]."""
    samples = clip.get_array_of_samples()
    return np.array(samples, dtype=np.float32) / float(
        np.iinfo(samples.typecode).max
    )


def split_long_clip(clip, max_dur_ms=MAX_CLIP_DUR_MS):
    """Split a pydub AudioSegment longer than `max_dur_ms` into sub-clips at
    local minimum-energy (quiet) points so every sub-clip stays below 40s."""
    total_ms = len(clip)
    if total_ms <= max_dur_ms:
        return [clip]

    sub_clips = []
    cursor = 0
    while cursor < total_ms:
        remaining = total_ms - cursor
        if remaining <= max_dur_ms:
            sub_clips.append(clip[cursor:total_ms])
            break

        target_cut = cursor + max_dur_ms
        win_start = max(
            cursor + MIN_ANNOTATION_DUR_MS,
            target_cut - CHUNK_SEARCH_WINDOW_MS,
        )
        win_end = min(total_ms - MIN_ANNOTATION_DUR_MS, target_cut)

        best_cut = target_cut
        best_rms = None
        for pos in range(win_start, win_end, CHUNK_RMS_FRAME_MS):
            frame_end = min(win_end, pos + CHUNK_RMS_FRAME_MS)
            if frame_end <= pos:
                continue
            rms = clip[pos:frame_end].rms
            if best_rms is None or rms < best_rms:
                best_rms = rms
                best_cut = (pos + frame_end) // 2

        sub_clips.append(clip[cursor:best_cut])
        cursor = best_cut

    return [c for c in sub_clips if len(c) >= MIN_ANNOTATION_DUR_MS]


def read_input_tier_xml(tier_xml_path):
    """Read annotation spans (start_ms, end_ms, value) from an AVATecH XML tier."""
    if not tier_xml_path or not os.path.isfile(tier_xml_path):
        print(f"ERROR: Input tier file '{tier_xml_path}' not found!", flush=True)
        sys.exit(-1)

    annotations = []
    try:
        tree = ET.parse(tier_xml_path)
        root = tree.getroot()
        for span in root.iter():
            if span.tag.split("}")[-1] != "span":
                continue
            start_raw = span.attrib.get("start")
            end_raw = span.attrib.get("end")
            if start_raw is None or end_raw is None:
                continue

            start_ms = int(round(float(start_raw) * 1000.0))
            end_ms = int(round(float(end_raw) * 1000.0))

            val_text = ""
            for child in span:
                if child.tag.split("}")[-1] == "v" and child.text:
                    val_text = child.text
                    break

            annotations.append({
                "annotation_id": None,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "value": val_text,
                "output": "",
            })
    except ET.ParseError:
        with open(tier_xml_path, "r", encoding="utf-8") as f:
            for line in f:
                match = re.search(
                    r'<span\s+start="(.*?)"\s+end="(.*?)"><v>(.*?)</v>', line
                )
                if match:
                    annotations.append({
                        "annotation_id": None,
                        "start_ms": int(round(float(match.group(1)) * 1000.0)),
                        "end_ms": int(round(float(match.group(2)) * 1000.0)),
                        "value": html.unescape(match.group(3)),
                        "output": "",
                    })

    return annotations


def write_output_tier_xml(output_tier_path, tier_results):
    """Write recognized annotations in AVATecH XML format.
    - When `tier_results` has 1 tier, writes standard `<TIER columns="...">`
      expected by ELAN's single-output-tier recognizer spec.
    - When `tier_results` has >1 tiers (CLI multi-tier XML export), writes
      `<TIERS><TIER columns="...">...</TIER>...</TIERS>`."""
    with open(output_tier_path, "w", encoding="utf-8") as out_f:
        out_f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        if len(tier_results) == 1:
            _, anns = tier_results[0]
            out_f.write(
                '<TIER xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
                'xsi:noNamespaceSchemaLocation="file:avatech-tier.xsd" '
                'columns="Omni-ASR-ELAN-Output">\n'
            )
            for a in anns:
                escaped_text = html.escape(a.get("output", "") or "", quote=False)
                out_f.write(
                    f'    <span start="{a["start_ms"]}" end="{a["end_ms"]}">'
                    f"<v>{escaped_text}</v></span>\n"
                )
            out_f.write("</TIER>\n")
        else:
            out_f.write(
                '<TIERS xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
                'xsi:noNamespaceSchemaLocation="file:avatech-tiers.xsd">\n'
            )
            for tier_name, anns in tier_results:
                col_name = html.escape(tier_name, quote=True)
                out_f.write(f'  <TIER columns="{col_name}">\n')
                for a in anns:
                    escaped_text = html.escape(
                        a.get("output", "") or "", quote=False
                    )
                    out_f.write(
                        f'    <span start="{a["start_ms"]}" end="{a["end_ms"]}">'
                        f"<v>{escaped_text}</v></span>\n"
                    )
                out_f.write("  </TIER>\n")
            out_f.write("</TIERS>\n")


def infer_media_from_eaf(eaf_path):
    """Attempt to locate a primary audio/video media file referenced inside an
    ELAN `.eaf` `<MEDIA_DESCRIPTOR>` block when `--source` is omitted on CLI."""
    try:
        tree = ET.parse(eaf_path)
        root = tree.getroot()
    except Exception:
        return ""

    eaf_dir = os.path.dirname(os.path.abspath(eaf_path))
    candidates = []

    for md in root.findall(".//MEDIA_DESCRIPTOR"):
        # Prefer EXTRACTED_FROM or wav files first, then RELATIVE_MEDIA_URL, then MEDIA_URL
        for attr in ("RELATIVE_MEDIA_URL", "MEDIA_URL"):
            raw_url = md.attrib.get(attr, "").strip()
            if not raw_url:
                continue
            if raw_url.startswith("file:"):
                parsed = urllib.parse.urlparse(raw_url)
                local_p = urllib.parse.unquote(parsed.path)
                # Handle Windows file:///C:/... paths
                if (
                    platform.system() == "Windows"
                    and re.match(r"^/[A-Za-z]:/", local_p)
                ):
                    local_p = local_p[1:]
            else:
                local_p = raw_url

            if not os.path.isabs(local_p):
                local_p = os.path.normpath(os.path.join(eaf_dir, local_p))

            mime = md.attrib.get("MIME_TYPE", "").lower()
            is_wav = local_p.lower().endswith(".wav") or "wav" in mime
            candidates.append((0 if is_wav else 1, local_p))

            # Also check basename in the same directory as the .eaf (common when
            # transcripts have been moved across computers).
            same_dir_p = os.path.join(eaf_dir, os.path.basename(local_p))
            if same_dir_p != local_p:
                candidates.append((0 if is_wav else 1, same_dir_p))

    candidates.sort(key=lambda item: item[0])
    for _, cand_path in candidates:
        if os.path.isfile(cand_path):
            return cand_path
    return ""


class ElanTranscriptDocument:
    """Direct XML-backed ELAN `.eaf` reader/writer that supports:
      - Selecting multiple tiers by exact name, regex, linguistic type, or
        linguistic-type regex.
      - Resolving start/end timestamps (in ms) for both time-aligned tiers
        (`ALIGNABLE_ANNOTATION`, including `Time_Subdivision` chains) and
        reference tiers (`REF_ANNOTATION` inheriting time bounds from ancestor
        annotations).
      - Updating existing tiers in place **without** changing `ANNOTATION_ID`s
        or `TIME_SLOT_ID`s (so dependent child tiers do not break), as well as
        creating or updating separate target tiers."""

    def __init__(self, eaf_path):
        if not os.path.isfile(eaf_path):
            raise FileNotFoundError(f"ELAN transcript '{eaf_path}' not found.")
        self.eaf_path = os.path.abspath(eaf_path)
        self.tree = ET.parse(self.eaf_path)
        self.root = self.tree.getroot()
        self._index_document()

    def _index_document(self):
        # 1. Time slots: TIME_SLOT_ID -> int ms (or None if unaligned)
        self.time_slots = {}
        self.time_order_elem = self.root.find("TIME_ORDER")
        if self.time_order_elem is not None:
            for ts in self.time_order_elem.findall("TIME_SLOT"):
                ts_id = ts.attrib.get("TIME_SLOT_ID", "")
                ts_val = ts.attrib.get("TIME_VALUE")
                self.time_slots[ts_id] = int(ts_val) if ts_val is not None else None

        # 2. Linguistic types: LINGUISTIC_TYPE_ID -> dict of attributes
        self.ling_types = {}
        for lt in self.root.findall("LINGUISTIC_TYPE"):
            lt_id = lt.attrib.get("LINGUISTIC_TYPE_ID", "")
            if lt_id:
                self.ling_types[lt_id] = dict(lt.attrib)

        # 3. Tiers and annotations
        self.tiers = {}          # TIER_ID -> <TIER> Element
        self.tier_order = []     # TIER_IDs in document order
        self.ann_by_id = {}      # ANNOTATION_ID -> info dict
        self.max_ann_num = 0
        self.max_ts_num = 0

        for ts_id in self.time_slots:
            m = re.match(r"^ts(\d+)$", ts_id)
            if m:
                self.max_ts_num = max(self.max_ts_num, int(m.group(1)))

        for tier_elem in self.root.findall("TIER"):
            tid = tier_elem.attrib.get("TIER_ID", "")
            if not tid:
                continue
            self.tiers[tid] = tier_elem
            self.tier_order.append(tid)

            # Collect alignable annotations on this tier (and interpolate any
            # unaligned internal Time_Subdivision slots linearly).
            tier_alignables = []
            for ann_wrapper in tier_elem.findall("ANNOTATION"):
                al = ann_wrapper.find("ALIGNABLE_ANNOTATION")
                if al is not None:
                    aid = al.attrib.get("ANNOTATION_ID", "")
                    m = re.match(r"^a(\d+)$", aid)
                    if m:
                        self.max_ann_num = max(self.max_ann_num, int(m.group(1)))
                    ts1 = al.attrib.get("TIME_SLOT_REF1", "")
                    ts2 = al.attrib.get("TIME_SLOT_REF2", "")
                    val_el = al.find("ANNOTATION_VALUE")
                    info = {
                        "id": aid,
                        "tier_id": tid,
                        "kind": "alignable",
                        "elem": al,
                        "val_elem": val_el,
                        "ts1": ts1,
                        "ts2": ts2,
                        "start_ms": self.time_slots.get(ts1),
                        "end_ms": self.time_slots.get(ts2),
                        "ref_id": None,
                    }
                    self.ann_by_id[aid] = info
                    tier_alignables.append(info)
                else:
                    rf = ann_wrapper.find("REF_ANNOTATION")
                    if rf is not None:
                        aid = rf.attrib.get("ANNOTATION_ID", "")
                        m = re.match(r"^a(\d+)$", aid)
                        if m:
                            self.max_ann_num = max(self.max_ann_num, int(m.group(1)))
                        val_el = rf.find("ANNOTATION_VALUE")
                        info = {
                            "id": aid,
                            "tier_id": tid,
                            "kind": "ref",
                            "elem": rf,
                            "val_elem": val_el,
                            "ref_id": rf.attrib.get("ANNOTATION_REF", ""),
                            "prev_id": rf.attrib.get("PREVIOUS_ANNOTATION", ""),
                            "start_ms": None,
                            "end_ms": None,
                        }
                        self.ann_by_id[aid] = info

            # Interpolate unaligned Time_Subdivision slots if present
            i = 0
            while i < len(tier_alignables):
                if (
                    tier_alignables[i]["start_ms"] is not None
                    and tier_alignables[i]["end_ms"] is None
                ):
                    j = i
                    while (
                        j < len(tier_alignables)
                        and tier_alignables[j]["end_ms"] is None
                    ):
                        j += 1
                    if j < len(tier_alignables) and tier_alignables[j]["end_ms"] is not None:
                        span_start = tier_alignables[i]["start_ms"]
                        span_end = tier_alignables[j]["end_ms"]
                        count = j - i + 1
                        step = (span_end - span_start) / float(count)
                        for k in range(count):
                            tier_alignables[i + k]["start_ms"] = int(
                                round(span_start + k * step)
                            )
                            tier_alignables[i + k]["end_ms"] = int(
                                round(span_start + (k + 1) * step)
                            )
                        i = j + 1
                        continue
                i += 1

        # Resolve timestamps for REF_ANNOTATIONs (Symbolic_Association and
        # Symbolic_Subdivision chains) from their parent annotations.
        children_by_parent = {}
        for info in self.ann_by_id.values():
            if info["kind"] == "ref" and info["ref_id"]:
                children_by_parent.setdefault((info["tier_id"], info["ref_id"]), []).append(info)

        def resolve_bounds(aid, depth=0):
            if depth > 32 or aid not in self.ann_by_id:
                return None, None
            inf = self.ann_by_id[aid]
            if inf["start_ms"] is not None and inf["end_ms"] is not None:
                return inf["start_ms"], inf["end_ms"]
            if inf["kind"] == "ref" and inf["ref_id"]:
                p_start, p_end = resolve_bounds(inf["ref_id"], depth + 1)
                if p_start is None or p_end is None:
                    return None, None
                siblings = children_by_parent.get((inf["tier_id"], inf["ref_id"]), [inf])
                if len(siblings) <= 1:
                    inf["start_ms"], inf["end_ms"] = p_start, p_end
                else:
                    # Order Symbolic_Subdivision chain via PREVIOUS_ANNOTATION
                    ordered = []
                    by_prev = {s.get("prev_id", ""): s for s in siblings}
                    cur = by_prev.get("", siblings[0])
                    seen_ids = set()
                    while cur and cur["id"] not in seen_ids:
                        ordered.append(cur)
                        seen_ids.add(cur["id"])
                        cur = by_prev.get(cur["id"])
                    for s in siblings:
                        if s["id"] not in seen_ids:
                            ordered.append(s)
                    step = (p_end - p_start) / float(len(ordered))
                    for idx_s, s in enumerate(ordered):
                        s["start_ms"] = int(round(p_start + idx_s * step))
                        s["end_ms"] = int(round(p_start + (idx_s + 1) * step))
                return inf["start_ms"], inf["end_ms"]
            return None, None

        for aid in list(self.ann_by_id.keys()):
            resolve_bounds(aid)

    def _next_ann_id(self):
        self.max_ann_num += 1
        while f"a{self.max_ann_num}" in self.ann_by_id:
            self.max_ann_num += 1
        return f"a{self.max_ann_num}"

    def _next_ts_id(self, time_ms):
        if self.time_order_elem is None:
            self.time_order_elem = ET.Element("TIME_ORDER")
            self.root.insert(0, self.time_order_elem)
        self.max_ts_num += 1
        while f"ts{self.max_ts_num}" in self.time_slots:
            self.max_ts_num += 1
        ts_id = f"ts{self.max_ts_num}"
        ET.SubElement(
            self.time_order_elem,
            "TIME_SLOT",
            {"TIME_SLOT_ID": ts_id, "TIME_VALUE": str(int(round(time_ms)))},
        )
        self.time_slots[ts_id] = int(round(time_ms))
        return ts_id

    def select_tiers(
        self,
        exact_names=None,
        name_regex=None,
        exact_types=None,
        type_regex=None,
    ):
        """Return matching TIER_IDs in document order (deduplicated)."""
        exact_names = [n for n in (exact_names or []) if n]
        exact_types = set(t for t in (exact_types or []) if t)
        compiled_name_re = re.compile(name_regex) if name_regex else None
        compiled_type_re = re.compile(type_regex) if type_regex else None

        # Verify explicitly requested tier names exist
        missing_names = [n for n in exact_names if n not in self.tiers]
        if missing_names:
            raise ValueError(
                f"Tier(s) not found in '{self.eaf_path}': {', '.join(missing_names)}. "
                f"Available tiers: {', '.join(self.tier_order) or '(none)'}"
            )

        available_types = {
            self.tiers[t].attrib.get("LINGUISTIC_TYPE_REF", "")
            for t in self.tier_order
        }
        missing_types = [t for t in exact_types if t not in available_types]
        if missing_types:
            raise ValueError(
                f"Tier linguistic type(s) not found in '{self.eaf_path}': "
                f"{', '.join(sorted(missing_types))}. "
                f"Available types on tiers: {', '.join(sorted(t for t in available_types if t)) or '(none)'}"
            )

        exact_name_set = set(exact_names)
        matched = []
        for tid in self.tier_order:
            tier_el = self.tiers[tid]
            lt_ref = tier_el.attrib.get("LINGUISTIC_TYPE_REF", "")
            is_match = (
                (tid in exact_name_set)
                or (compiled_name_re is not None and bool(compiled_name_re.search(tid)))
                or (lt_ref in exact_types)
                or (compiled_type_re is not None and bool(compiled_type_re.search(lt_ref)))
            )
            if is_match:
                matched.append(tid)
        return matched

    def extract_annotations_for_tier(self, tier_id):
        """Return list of annotation dicts (`annotation_id`, `start_ms`,
        `end_ms`, `value`, `output`) for `tier_id`."""
        tier_el = self.tiers[tier_id]
        anns = []
        for ann_wrapper in tier_el.findall("ANNOTATION"):
            child = ann_wrapper.find("ALIGNABLE_ANNOTATION")
            if child is None:
                child = ann_wrapper.find("REF_ANNOTATION")
            if child is None:
                continue
            aid = child.attrib.get("ANNOTATION_ID", "")
            info = self.ann_by_id.get(aid)
            if not info or info["start_ms"] is None or info["end_ms"] is None:
                continue
            val_el = info["val_elem"]
            text_val = (val_el.text or "") if val_el is not None else ""
            anns.append({
                "annotation_id": aid,
                "start_ms": int(info["start_ms"]),
                "end_ms": int(info["end_ms"]),
                "value": text_val,
                "output": "",
            })
        return anns

    def _ensure_default_time_alignable_type(self, preferred_type_name=""):
        """Find or create a top-level time-alignable LINGUISTIC_TYPE for newly
        created independent target tiers."""
        if preferred_type_name:
            if preferred_type_name in self.ling_types:
                return preferred_type_name
            ET.SubElement(
                self.root,
                "LINGUISTIC_TYPE",
                {
                    "GRAPHIC_REFERENCES": "false",
                    "LINGUISTIC_TYPE_ID": preferred_type_name,
                    "TIME_ALIGNABLE": "true",
                },
            )
            self.ling_types[preferred_type_name] = {
                "LINGUISTIC_TYPE_ID": preferred_type_name,
                "TIME_ALIGNABLE": "true",
            }
            return preferred_type_name

        for lt_id, attrs in self.ling_types.items():
            if (
                attrs.get("TIME_ALIGNABLE", "true").lower() == "true"
                and not attrs.get("CONSTRAINTS")
            ):
                return lt_id

        new_lt = "default-lt"
        ET.SubElement(
            self.root,
            "LINGUISTIC_TYPE",
            {
                "GRAPHIC_REFERENCES": "false",
                "LINGUISTIC_TYPE_ID": new_lt,
                "TIME_ALIGNABLE": "true",
            },
        )
        self.ling_types[new_lt] = {"LINGUISTIC_TYPE_ID": new_lt, "TIME_ALIGNABLE": "true"}
        return new_lt

    def apply_predictions_to_tier(
        self,
        source_tier_id,
        target_tier_id,
        annotations,
        target_tier_type="",
        overwrite_target_tier=False,
    ):
        """Store `annotations` (`output` field) into `target_tier_id`:
          1. In-place (`target_tier_id == source_tier_id`): updates every
             `<ANNOTATION_VALUE>` directly by `ANNOTATION_ID`, keeping all IDs,
             time slots, and dependent child tiers untouched.
          2. Existing `Symbolic_Association` child tier of `source_tier_id`:
             updates existing `REF_ANNOTATION`s referencing `source_tier_id` in
             place and appends `REF_ANNOTATION`s for any unannotated parent spans.
          3. Existing independent time-aligned tier: updates annotations with
             matching `(start_ms, end_ms)` in place; if `overwrite_target_tier`
             is True (or target tier is empty), replaces its annotations with
             aligned copies of `source_tier_id`'s spans.
          4. Non-existent `target_tier_id`: creates a new tier (either
             `Symbolic_Association` if `target_tier_type` has that constraint,
             or an independent time-aligned tier sharing `source_tier_id`'s
             participant/locale) and populates all predicted annotations."""
        # Case 1: In-place update on the input tier itself
        if target_tier_id == source_tier_id:
            for ann in annotations:
                aid = ann.get("annotation_id")
                info = self.ann_by_id.get(aid) if aid else None
                if info is not None:
                    val_el = info["val_elem"]
                    if val_el is None:
                        val_el = ET.SubElement(info["elem"], "ANNOTATION_VALUE")
                        info["val_elem"] = val_el
                    val_el.text = ann.get("output", "") or ""
            return

        src_tier_el = self.tiers[source_tier_id]
        src_lt_id = src_tier_el.attrib.get("LINGUISTIC_TYPE_REF", "")
        src_lt_attrs = self.ling_types.get(src_lt_id, {})

        # Case 2 & 3: Target tier already exists in the transcript
        if target_tier_id in self.tiers:
            tgt_el = self.tiers[target_tier_id]
            tgt_parent = tgt_el.attrib.get("PARENT_REF", "")
            tgt_lt_id = tgt_el.attrib.get("LINGUISTIC_TYPE_REF", "")
            tgt_constraints = self.ling_types.get(tgt_lt_id, {}).get("CONSTRAINTS", "")

            # 2a. Target is a Symbolic_Association child of source_tier_id
            if (
                tgt_parent == source_tier_id
                and tgt_constraints == "Symbolic_Association"
            ):
                existing_by_ref = {}
                for ann_w in tgt_el.findall("ANNOTATION"):
                    rf = ann_w.find("REF_ANNOTATION")
                    if rf is not None:
                        existing_by_ref[rf.attrib.get("ANNOTATION_REF", "")] = rf

                for ann in annotations:
                    src_aid = ann.get("annotation_id")
                    if not src_aid:
                        continue
                    pred_val = ann.get("output", "") or ""
                    if src_aid in existing_by_ref:
                        rf_el = existing_by_ref[src_aid]
                        val_el = rf_el.find("ANNOTATION_VALUE")
                        if val_el is None:
                            val_el = ET.SubElement(rf_el, "ANNOTATION_VALUE")
                        val_el.text = pred_val
                    else:
                        new_aid = self._next_ann_id()
                        ann_w = ET.SubElement(tgt_el, "ANNOTATION")
                        rf_el = ET.SubElement(
                            ann_w,
                            "REF_ANNOTATION",
                            {"ANNOTATION_ID": new_aid, "ANNOTATION_REF": src_aid},
                        )
                        val_el = ET.SubElement(rf_el, "ANNOTATION_VALUE")
                        val_el.text = pred_val
                        self.ann_by_id[new_aid] = {
                            "id": new_aid,
                            "tier_id": target_tier_id,
                            "kind": "ref",
                            "elem": rf_el,
                            "val_elem": val_el,
                            "ref_id": src_aid,
                            "start_ms": ann["start_ms"],
                            "end_ms": ann["end_ms"],
                        }
                return

            # 2b. Target is an existing time-aligned tier
            existing_wrappers = list(tgt_el.findall("ANNOTATION"))
            if not existing_wrappers or overwrite_target_tier:
                for ann_w in existing_wrappers:
                    tgt_el.remove(ann_w)
                for ann in annotations:
                    ts1 = self._next_ts_id(ann["start_ms"])
                    ts2 = self._next_ts_id(ann["end_ms"])
                    new_aid = self._next_ann_id()
                    ann_w = ET.SubElement(tgt_el, "ANNOTATION")
                    al_el = ET.SubElement(
                        ann_w,
                        "ALIGNABLE_ANNOTATION",
                        {
                            "ANNOTATION_ID": new_aid,
                            "TIME_SLOT_REF1": ts1,
                            "TIME_SLOT_REF2": ts2,
                        },
                    )
                    val_el = ET.SubElement(al_el, "ANNOTATION_VALUE")
                    val_el.text = ann.get("output", "") or ""
                    self.ann_by_id[new_aid] = {
                        "id": new_aid,
                        "tier_id": target_tier_id,
                        "kind": "alignable",
                        "elem": al_el,
                        "val_elem": val_el,
                        "ts1": ts1,
                        "ts2": ts2,
                        "start_ms": ann["start_ms"],
                        "end_ms": ann["end_ms"],
                        "ref_id": None,
                    }
                return

            # Match existing target annotations by (start_ms, end_ms) interval,
            # updating matching intervals in place and inserting missing spans.
            by_interval = {}
            for ann_w in existing_wrappers:
                al = ann_w.find("ALIGNABLE_ANNOTATION")
                if al is None:
                    continue
                aid = al.attrib.get("ANNOTATION_ID", "")
                inf = self.ann_by_id.get(aid)
                if inf and inf["start_ms"] is not None and inf["end_ms"] is not None:
                    by_interval.setdefault(
                        (int(inf["start_ms"]), int(inf["end_ms"])), []
                    ).append(inf)

            for ann in annotations:
                key = (int(ann["start_ms"]), int(ann["end_ms"]))
                pred_val = ann.get("output", "") or ""
                if key in by_interval and by_interval[key]:
                    inf = by_interval[key][0]
                    val_el = inf["val_elem"]
                    if val_el is None:
                        val_el = ET.SubElement(inf["elem"], "ANNOTATION_VALUE")
                        inf["val_elem"] = val_el
                    val_el.text = pred_val
                else:
                    ts1 = self._next_ts_id(ann["start_ms"])
                    ts2 = self._next_ts_id(ann["end_ms"])
                    new_aid = self._next_ann_id()
                    ann_w = ET.SubElement(tgt_el, "ANNOTATION")
                    al_el = ET.SubElement(
                        ann_w,
                        "ALIGNABLE_ANNOTATION",
                        {
                            "ANNOTATION_ID": new_aid,
                            "TIME_SLOT_REF1": ts1,
                            "TIME_SLOT_REF2": ts2,
                        },
                    )
                    val_el = ET.SubElement(al_el, "ANNOTATION_VALUE")
                    val_el.text = pred_val
            return

        # Case 4: Create a brand-new tier in the transcript
        # Determine whether requested `target_tier_type` is Symbolic_Association
        create_as_sym_assoc = False
        if target_tier_type and target_tier_type in self.ling_types:
            chosen_lt = target_tier_type
            if (
                self.ling_types[chosen_lt].get("CONSTRAINTS")
                == "Symbolic_Association"
            ):
                create_as_sym_assoc = True
        elif (
            not target_tier_type
            and not src_lt_attrs.get("CONSTRAINTS")
            and src_lt_id
        ):
            chosen_lt = src_lt_id
        else:
            chosen_lt = self._ensure_default_time_alignable_type(target_tier_type)

        tier_attribs = {
            "LINGUISTIC_TYPE_REF": chosen_lt,
            "TIER_ID": target_tier_id,
        }
        for opt_attr in ("PARTICIPANT", "ANNOTATOR", "DEFAULT_LOCALE", "LANG_REF"):
            if opt_attr in src_tier_el.attrib:
                tier_attribs[opt_attr] = src_tier_el.attrib[opt_attr]
        if create_as_sym_assoc:
            tier_attribs["PARENT_REF"] = source_tier_id

        # Insert new <TIER> immediately after the last existing <TIER> element
        # (before <LINGUISTIC_TYPE>, <LOCALE>, <CONSTRAINT>, etc. per EAF XSD).
        children = list(self.root)
        last_tier_pos = -1
        for idx_c, ch in enumerate(children):
            if ch.tag == "TIER":
                last_tier_pos = idx_c
        new_tier_el = ET.Element("TIER", tier_attribs)
        if last_tier_pos >= 0:
            self.root.insert(last_tier_pos + 1, new_tier_el)
        else:
            self.root.append(new_tier_el)

        self.tiers[target_tier_id] = new_tier_el
        self.tier_order.append(target_tier_id)

        for ann in annotations:
            pred_val = ann.get("output", "") or ""
            new_aid = self._next_ann_id()
            ann_w = ET.SubElement(new_tier_el, "ANNOTATION")
            if create_as_sym_assoc and ann.get("annotation_id"):
                rf_el = ET.SubElement(
                    ann_w,
                    "REF_ANNOTATION",
                    {
                        "ANNOTATION_ID": new_aid,
                        "ANNOTATION_REF": ann["annotation_id"],
                    },
                )
                val_el = ET.SubElement(rf_el, "ANNOTATION_VALUE")
                val_el.text = pred_val
            else:
                ts1 = self._next_ts_id(ann["start_ms"])
                ts2 = self._next_ts_id(ann["end_ms"])
                al_el = ET.SubElement(
                    ann_w,
                    "ALIGNABLE_ANNOTATION",
                    {
                        "ANNOTATION_ID": new_aid,
                        "TIME_SLOT_REF1": ts1,
                        "TIME_SLOT_REF2": ts2,
                    },
                )
                val_el = ET.SubElement(al_el, "ANNOTATION_VALUE")
                val_el.text = pred_val

    def save(self, dest_path, create_backup=True):
        """Write the modified `.eaf` XML cleanly to `dest_path`, creating a
        `.bak` copy first when modifying an existing file in place."""
        dest_abs = os.path.abspath(dest_path)
        if (
            create_backup
            and dest_abs == self.eaf_path
            and os.path.isfile(self.eaf_path)
        ):
            shutil.copy2(self.eaf_path, f"{self.eaf_path}.bak")

        if hasattr(ET, "indent"):
            ET.indent(self.tree, space="    ")

        self.tree.write(
            dest_abs,
            encoding="UTF-8",
            xml_declaration=True,
        )


# ===========================================================================
# Batched Inference & Word Alignment Helpers
# ===========================================================================

def transcribe_batch(pipeline, audio_arrays, language_code=""):
    """Run `pipeline.transcribe()` on a batch of 1-D float32 16 kHz waveforms."""
    audio_inputs = [
        {
            "waveform": torch.from_numpy(arr),
            "sample_rate": TARGET_SAMPLE_RATE,
        }
        for arr in audio_arrays
    ]

    transcribe_kwargs = {"batch_size": len(audio_inputs)}
    if language_code:
        transcribe_kwargs["lang"] = [language_code] * len(audio_inputs)

    with torch.inference_mode():
        try:
            return pipeline.transcribe(audio_inputs, **transcribe_kwargs)
        except TypeError as err:
            if "lang" in transcribe_kwargs and "lang" in str(err):
                transcribe_kwargs.pop("lang", None)
                return pipeline.transcribe(audio_inputs, **transcribe_kwargs)
            raise
        except Exception:
            import wave

            tmp_paths = []
            try:
                for arr in audio_arrays:
                    fd, wav_path = tempfile.mkstemp(suffix=".wav")
                    os.close(fd)
                    tmp_paths.append(wav_path)
                    pcm16 = np.clip(
                        arr * 32767.0, -32768, 32767
                    ).astype(np.int16)
                    with wave.open(wav_path, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(TARGET_SAMPLE_RATE)
                        wf.writeframes(pcm16.tobytes())

                return pipeline.transcribe(tmp_paths, **transcribe_kwargs)
            finally:
                for p in tmp_paths:
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass


def align_utterance_words(
    pipeline,
    family,
    waveform_np,
    decoded_text,
    recording_noise_floor=0.0,
    pause_scale=1.0,
):
    """Obtain word-level timestamps `[start, end]` (in seconds) for `decoded_text`."""
    if not decoded_text or len(decoded_text.split()) < 2:
        return None

    if family == "wav2vec2_asr":
        ctc_words = _extract_ctc_word_timestamps(
            pipeline=pipeline,
            waveform_np=waveform_np,
            decoded_text=decoded_text,
        )
        if ctc_words and len(ctc_words) >= 2:
            return ctc_words

    return _estimate_acoustic_word_timestamps(
        waveform_np,
        decoded_text,
        recording_noise_floor=recording_noise_floor,
        pause_scale=pause_scale,
    )


# ===========================================================================
# Dynamic CMDI-to-Argparse CLI Builder (with Multi-Tier & EAF Output Support)
# ===========================================================================

def build_cli_and_parse():
    """Dynamically parse `omni-asr-elan.cmdi` to build an argparse CLI, extending
    tier selection with repeatable `--input-tier`, `--input-tier-regex`,
    `--input-tier-type`, `--input-tier-type-regex` and direct `.eaf` output."""
    import argparse

    app_dir = get_app_dir()
    if getattr(sys, "frozen", False):
        exe_stem = os.path.splitext(os.path.basename(sys.executable))[0]
    else:
        exe_stem = os.path.splitext(
            os.path.basename(os.path.abspath(__file__))
        )[0]

    cmdi_path = os.path.join(app_dir, f"{exe_stem}.cmdi")
    if not os.path.isfile(cmdi_path):
        cmdi_path = os.path.join(app_dir, "omni-asr-elan.cmdi")

    if not os.path.isfile(cmdi_path):
        print(f"ERROR: CMDI file '{cmdi_path}' not found!", flush=True)
        sys.exit(-1)

    try:
        cmdi_tree = ET.parse(cmdi_path)
        cmdi_root = cmdi_tree.getroot()
    except Exception as err:
        print(
            f"ERROR: Failed to parse CMDI file '{cmdi_path}': {err}",
            flush=True,
        )
        sys.exit(-1)

    recog_elem = next(
        (e for e in cmdi_root.iter() if e.tag.split("}")[-1] == "recognizer"),
        None,
    )
    parser_desc = (
        recog_elem.attrib.get("info", "ELAN Recognizer CLI")
        if recog_elem is not None
        else "ELAN Recognizer CLI"
    )

    parser = argparse.ArgumentParser(
        description=parser_desc,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    def make_range_validator(num_type, min_val, max_val, name):
        def validator(val_str):
            try:
                val = num_type(val_str)
            except ValueError:
                raise argparse.ArgumentTypeError(
                    f"Invalid {num_type.__name__} value: '{val_str}'"
                )
            if min_val is not None and val < min_val:
                raise argparse.ArgumentTypeError(
                    f"'{name}' must be >= {min_val} (received {val})"
                )
            if max_val is not None and val > max_val:
                raise argparse.ArgumentTypeError(
                    f"'{name}' must be <= {max_val} (received {val})"
                )
            return val
        return validator

    target_tags = {"input", "textparam", "numparam", "output"}
    has_tier_inputs = False

    for elem in cmdi_root.iter():
        tag = elem.tag.split("}")[-1]
        if tag not in target_tags:
            continue

        param_name = elem.text.strip() if elem.text else ""
        if not param_name:
            continue

        info = elem.attrib.get("info", "")
        default_val = elem.attrib.get("default", None)
        is_optional = (
            elem.attrib.get("optional", "").strip().lower() == "true"
        )
        elem_type = elem.attrib.get("type", "").strip().lower()

        flags = [f"--{param_name}"]
        if "_" in param_name:
            flags.append(f"--{param_name.replace('_', '-')}")

        # Special CLI handling for CMDI tier inputs, audio source, and XML tier outputs:
        # - `input_tier` becomes repeatable (`action="append"`) and optional on
        #   its own if regex / tier-type selectors are used instead.
        # - `source` becomes optional on CLI so we can auto-detect `<MEDIA_DESCRIPTOR>`
        #   from the `.eaf` file when omitted.
        # - `output_tier` becomes optional on CLI because direct `.eaf` writing
        #   is now the default output mode when `--output-tier` is omitted.
        if tag == "input" and elem_type == "tier":
            has_tier_inputs = True
            parser.add_argument(
                *flags,
                dest=param_name,
                action="append",
                default=[],
                help=(
                    f"{info} (may be specified multiple times; or select tiers "
                    f"via --input-tier-regex / --input-tier-type)"
                ),
            )
            continue

        if tag == "input" and elem_type == "audio":
            parser.add_argument(
                *flags,
                dest=param_name,
                default="",
                required=False,
                help=(
                    f"{info} (if omitted on CLI, auto-detected from the EAF "
                    f"MEDIA_DESCRIPTOR header when available)"
                ),
            )
            continue

        if tag == "output" and elem_type == "tier":
            parser.add_argument(
                *flags,
                dest=param_name,
                default="",
                required=False,
                help=(
                    f"{info} as standalone AVATecH XML (optional on CLI; if "
                    f"omitted, transcriptions are written directly into the "
                    f".eaf transcript)"
                ),
            )
            continue

        arg_kwargs = {
            "dest": param_name,
            "help": info,
        }

        if tag == "numparam":
            num_type = (
                int
                if elem_type in ("int", "integer")
                else float
            )
            min_val = (
                num_type(elem.attrib["min"]) if "min" in elem.attrib else None
            )
            max_val = (
                num_type(elem.attrib["max"]) if "max" in elem.attrib else None
            )
            arg_kwargs["type"] = make_range_validator(
                num_type, min_val, max_val, param_name
            )
            if default_val is not None:
                arg_kwargs["default"] = num_type(default_val)
            else:
                arg_kwargs["required"] = not is_optional

        elif tag == "textparam":
            if "convoc" in elem.attrib:
                arg_kwargs["choices"] = elem.attrib["convoc"].split()
            if default_val is not None:
                arg_kwargs["default"] = default_val
            else:
                arg_kwargs["required"] = not is_optional

        else:
            if default_val is not None:
                arg_kwargs["default"] = default_val
            else:
                arg_kwargs["required"] = not is_optional

        parser.add_argument(*flags, **arg_kwargs)

    # CLI-only multi-tier selection and direct .eaf output options
    tier_group = parser.add_argument_group(
        "Multi-tier selection & direct EAF output options (CLI)"
    )
    tier_group.add_argument(
        "--input_tier_regex",
        "--input-tier-regex",
        dest="input_tier_regex",
        default="",
        help="Regular expression matching input tier names to transcribe",
    )
    tier_group.add_argument(
        "--input_tier_type",
        "--input-tier-type",
        dest="input_tier_type",
        action="append",
        default=[],
        help="ELAN linguistic type (LINGUISTIC_TYPE_REF) of input tiers to "
             "transcribe (may be specified multiple times)",
    )
    tier_group.add_argument(
        "--input_tier_type_regex",
        "--input-tier-type-regex",
        dest="input_tier_type_regex",
        default="",
        help="Regular expression matching ELAN linguistic types of input tiers",
    )
    tier_group.add_argument(
        "--output_eaf",
        "--output-eaf",
        dest="output_eaf",
        default="",
        help="Write updated ELAN transcript to this .eaf path (default when "
             "--output-tier is omitted: update the input .eaf file in place)",
    )
    tier_group.add_argument(
        "--target_tier",
        "--target-tier",
        dest="target_tier",
        default="",
        help="Destination tier name in the .eaf when transcribing a single "
             "input tier (created if missing, updated if existing; default: "
             "replace annotations on the input tier in place)",
    )
    tier_group.add_argument(
        "--target_tier_template",
        "--target-tier-template",
        dest="target_tier_template",
        default="{tier}",
        help="Destination tier naming template in the .eaf using '{tier}' for "
             "each input tier's name (e.g., '{tier}' for in-place replacement "
             "or '{tier}-ASR' to create/update a parallel tier per speaker)",
    )
    tier_group.add_argument(
        "--target_tier_type",
        "--target-tier-type",
        dest="target_tier_type",
        default="",
        help="Optional LINGUISTIC_TYPE_REF to use when creating new target "
             "tiers in the .eaf (defaults to the input tier's type or a "
             "time-alignable default type)",
    )
    tier_group.add_argument(
        "--overwrite_target_tier",
        "--overwrite-target-tier",
        dest="overwrite_target_tier",
        action="store_true",
        default=False,
        help="When writing to a different existing time-aligned tier, clear "
             "all of its existing annotations instead of matching timestamps",
    )
    tier_group.add_argument(
        "--no_backup",
        "--no-backup",
        dest="no_backup",
        action="store_true",
        default=False,
        help="Do not create a .eaf.bak backup file when modifying an .eaf "
             "transcript in place",
    )

    if has_tier_inputs:
        parser.add_argument(
            "eaf_file",
            help="Path to the ELAN transcript (.eaf) containing the input tier(s)",
        )

    args = parser.parse_args()

    # Validate that at least one tier selector was supplied
    has_selector = bool(
        args.input_tier
        or args.input_tier_regex
        or args.input_tier_type
        or args.input_tier_type_regex
    )
    if not has_selector:
        parser.error(
            "At least one tier selector is required: specify --input-tier, "
            "--input-tier-regex, --input-tier-type, or --input-tier-type-regex."
        )

    if args.input_tier_regex:
        try:
            re.compile(args.input_tier_regex)
        except re.error as err:
            parser.error(f"Invalid --input-tier-regex '{args.input_tier_regex}': {err}")

    if args.input_tier_type_regex:
        try:
            re.compile(args.input_tier_type_regex)
        except re.error as err:
            parser.error(
                f"Invalid --input-tier-type-regex '{args.input_tier_type_regex}': {err}"
            )

    if (
        args.target_tier_template
        and args.target_tier_template != "{tier}"
        and "{tier}" not in args.target_tier_template
    ):
        # Allow constant target name only when a single tier is matched
        pass

    return args


def run_transcription_jobs(
    tier_jobs,
    converted_audio,
    pipeline,
    family,
    is_unlimited,
    batch_size,
    effective_lang,
    language_code,
    want_pauses,
    short_pause_marker,
    long_pause_marker,
    english_open_tag,
    english_close_tag,
    capitalize_mode,
    pause_scale=1.0,
):
    """Run batched Omnilingual-ASR inference + pause alignment + English
    post-processing across all `(tier_label, annotations)` items in `tier_jobs`."""
    work_chunks = []  # List of (tier_idx, ann_idx, float32_numpy_waveform)
    chunk_streams = {
        (t_idx, a_idx): []
        for t_idx, (_, anns) in enumerate(tier_jobs)
        for a_idx in range(len(anns))
    }

    recording_noise_floor = (
        estimate_recording_noise_floor(converted_audio) if want_pauses else 0.0
    )

    total_annotations = sum(len(anns) for _, anns in tier_jobs)
    audio_len_ms = len(converted_audio)

    for t_idx, (_, anns) in enumerate(tier_jobs):
        for a_idx, ann in enumerate(anns):
            start_ms = max(0, min(audio_len_ms, ann["start_ms"]))
            end_ms = max(start_ms, min(audio_len_ms, ann["end_ms"]))

            if end_ms - start_ms < MIN_ANNOTATION_DUR_MS:
                ann["output"] = ""
                continue

            clip = converted_audio[start_ms:end_ms]
            sub_clips = [clip] if is_unlimited else split_long_clip(clip)
            for sub in sub_clips:
                waveform = clip_to_float32_numpy(sub)
                if waveform.size > 0:
                    work_chunks.append((t_idx, a_idx, waveform))

    # Precompute cumulative annotation offsets for clear progress messages
    tier_offsets = []
    acc = 0
    for _, anns in tier_jobs:
        tier_offsets.append(acc)
        acc += len(anns)

    total_chunks = len(work_chunks)
    for start_i in range(0, total_chunks, batch_size):
        batch_slice = work_chunks[start_i : start_i + batch_size]
        batch_waveforms = [item[2] for item in batch_slice]

        done_after = min(total_chunks, start_i + len(batch_slice))
        frac = done_after / max(1, total_chunks)
        progress = min(0.99, 0.25 + 0.74 * frac)

        last_t_idx, last_a_idx, _ = batch_slice[-1]
        last_tier_name = tier_jobs[last_t_idx][0]
        global_ann_num = tier_offsets[last_t_idx] + last_a_idx + 1
        tier_prefix = f"[{last_tier_name}] " if len(tier_jobs) > 1 else ""
        print(
            "PROGRESS: %.2f %sProcessing annotation %d of %d"
            % (progress, tier_prefix, global_ann_num, max(1, total_annotations)),
            flush=True,
        )

        preds = transcribe_batch(
            pipeline=pipeline,
            audio_arrays=batch_waveforms,
            language_code=effective_lang,
        )

        for (t_idx, a_idx, wav_np), pred_text in zip(batch_slice, preds):
            cleaned = (pred_text or "").strip()
            if not cleaned:
                continue

            aligned_words = None
            if want_pauses:
                aligned_words = align_utterance_words(
                    pipeline=pipeline,
                    family=family,
                    waveform_np=wav_np,
                    decoded_text=cleaned,
                    recording_noise_floor=recording_noise_floor,
                    pause_scale=pause_scale,
                )

            stream = build_token_stream_with_pauses(
                raw_text=cleaned,
                aligned_words=aligned_words,
                short_pause_marker=short_pause_marker,
                long_pause_marker=long_pause_marker,
                waveform_np=wav_np,
                recording_noise_floor=recording_noise_floor,
                pause_scale=pause_scale,
            )
            if stream:
                chunk_streams[(t_idx, a_idx)].extend(stream)

    for t_idx, (_, anns) in enumerate(tier_jobs):
        for a_idx, ann in enumerate(anns):
            ann["output"] = postprocess_utterance(
                token_stream=chunk_streams[(t_idx, a_idx)],
                english_open_tag=english_open_tag,
                english_close_tag=english_close_tag,
                capitalize_mode=capitalize_mode,
                language_hint=language_code,
            )


def main():
    cli_mode = len(sys.argv) >= 2
    eaf_doc = None
    tier_jobs = []  # List of (tier_name, annotations_list)

    if not cli_mode:
        # -------------------------------------------------------------------
        # Mode A: Invoked inside ELAN as a local recognizer (stdin XML params)
        # -------------------------------------------------------------------
        params = {}
        for line in sys.stdin:
            match = re.search(r'<param name="(.*?)".*?>(.*?)</param>', line)
            if match:
                params[match.group(1)] = match.group(2).strip()

        if not params.get("output_tier"):
            print("ERROR: No output_tier specified!", flush=True)
            sys.exit(-1)
        if not params.get("source"):
            print("ERROR: No source audio file specified!", flush=True)
            sys.exit(-1)
        if not params.get("input_tier"):
            print("ERROR: No input_tier specified!", flush=True)
            sys.exit(-1)

        source_path = html.unescape(params["source"])
        input_tier_path = html.unescape(params["input_tier"])
        output_tier_path = html.unescape(params["output_tier"])
        output_eaf_path = ""
        checkpoint_path = html.unescape(params.get("checkpoint", "")).strip()
        base_model = params.get("base_model", "omniASR_CTC_300M_v2").strip()
        language_code = params.get("language", "").strip()
        requested_device = params.get("device", "auto").strip()

        english_open_tag = html.unescape(params.get("english_open_tag", "")).strip()
        english_close_tag = html.unescape(params.get("english_close_tag", "")).strip()
        capitalize_mode = params.get("capitalize_english", "Off").strip()
        short_pause_marker = html.unescape(params.get("short_pause_marker", "")).strip()
        long_pause_marker = html.unescape(params.get("long_pause_marker", "")).strip()

        try:
            pause_scale = max(0.5, float(params.get("pause_scale", "1.0")))
        except ValueError:
            pause_scale = 1.0

        try:
            batch_size = max(1, int(params.get("batch_size", "4")))
        except ValueError:
            batch_size = 4

        print("PROGRESS: 0.05 Loading annotations on input tier", flush=True)
        tier_jobs = [("ELAN-Input", read_input_tier_xml(input_tier_path))]

    else:
        # -------------------------------------------------------------------
        # Mode B: Invoked from the Command Line (multi-tier + EAF / XML output)
        # -------------------------------------------------------------------
        args = build_cli_and_parse()
        eaf_file = args.eaf_file
        if not os.path.isfile(eaf_file):
            print(f"ERROR: ELAN transcript '{eaf_file}' not found!", flush=True)
            sys.exit(-1)

        print("PROGRESS: 0.05 Loading ELAN transcript and matching tiers", flush=True)
        try:
            eaf_doc = ElanTranscriptDocument(eaf_file)
            matched_tiers = eaf_doc.select_tiers(
                exact_names=args.input_tier,
                name_regex=args.input_tier_regex,
                exact_types=args.input_tier_type,
                type_regex=args.input_tier_type_regex,
            )
        except Exception as err:
            print(f"ERROR: {err}", flush=True)
            sys.exit(-1)

        if not matched_tiers:
            print(
                f"ERROR: No tiers in '{eaf_file}' matched the given tier selector(s). "
                f"Available tiers: {', '.join(eaf_doc.tier_order) or '(none)'}",
                flush=True,
            )
            sys.exit(-1)

        if args.target_tier and len(matched_tiers) > 1:
            print(
                "ERROR: --target-tier cannot be used when multiple input tiers "
                f"are selected ({', '.join(matched_tiers)}). Use "
                "--target-tier-template '{tier}-ASR' (or omit for in-place update).",
                flush=True,
            )
            sys.exit(-1)

        if (
            not args.target_tier
            and len(matched_tiers) > 1
            and "{tier}" not in args.target_tier_template
        ):
            print(
                "ERROR: --target-tier-template must include '{tier}' when "
                "multiple input tiers are selected.",
                flush=True,
            )
            sys.exit(-1)

        source_path = html.unescape(args.source or "").strip()
        if not source_path:
            source_path = infer_media_from_eaf(eaf_file)
            if not source_path:
                print(
                    "ERROR: No --source audio file specified and could not "
                    f"locate a local media file from '{eaf_file}' MEDIA_DESCRIPTOR.",
                    flush=True,
                )
                sys.exit(-1)
            print(f"Using media file from EAF header: {source_path}", flush=True)

        output_tier_path = html.unescape(args.output_tier or "").strip()
        # Write to EAF whenever --output-eaf is given OR --output-tier is omitted
        if args.output_eaf:
            output_eaf_path = html.unescape(args.output_eaf).strip()
        elif not output_tier_path:
            output_eaf_path = eaf_file
        else:
            output_eaf_path = ""

        checkpoint_path = html.unescape(args.checkpoint or "").strip()
        base_model = (args.base_model or "omniASR_CTC_300M_v2").strip()
        language_code = (args.language or "").strip()
        requested_device = (args.device or "auto").strip()
        batch_size = max(1, int(args.batch_size))
        pause_scale = max(0.5, float(getattr(args, "pause_scale", 1.0)))

        english_open_tag = html.unescape(args.english_open_tag or "").strip()
        english_close_tag = html.unescape(args.english_close_tag or "").strip()
        capitalize_mode = (args.capitalize_english or "Off").strip()
        short_pause_marker = html.unescape(args.short_pause_marker or "").strip()
        long_pause_marker = html.unescape(args.long_pause_marker or "").strip()

        for tid in matched_tiers:
            tier_jobs.append((tid, eaf_doc.extract_annotations_for_tier(tid)))

        print(
            f"Matched {len(matched_tiers)} tier(s): {', '.join(matched_tiers)}",
            flush=True,
        )

    want_pauses = bool(short_pause_marker or long_pause_marker)
    total_anns = sum(len(anns) for _, anns in tier_jobs)

    if total_anns > 0:
        # Convert audio once across all selected tiers
        print("PROGRESS: 0.10 Converting source audio", flush=True)
        converted_audio = convert_source_audio(source_path)

        ckpt_label = (
            os.path.basename(checkpoint_path)
            if checkpoint_path
            else (
                DEFAULT_CHECKPOINT_FILENAME
                if get_default_checkpoint_path()
                else "base"
            )
        )
        print(
            f"PROGRESS: 0.18 Loading Omnilingual-ASR ({base_model} / {ckpt_label})",
            flush=True,
        )
        try:
            pipeline, family, is_unlimited = load_omniasr_pipeline(
                base_model_card=base_model,
                checkpoint_path=checkpoint_path,
                requested_device=requested_device,
            )
        except Exception as err:
            print(
                f"ERROR: Failed to load Omnilingual-ASR model: {err}",
                flush=True,
            )
            sys.exit(-1)

        effective_lang = language_code if family == "wav2vec2_llama" else ""
        if language_code and family != "wav2vec2_llama":
            print(
                f"WARNING: Language conditioning ('{language_code}') is only "
                f"used by omniASR_LLM_* models; ignoring for '{base_model}'.",
                file=sys.stderr,
                flush=True,
            )

        if english_open_tag or english_close_tag or capitalize_mode != "Off":
            _NLP_HELPER.ensure_loaded()

        run_transcription_jobs(
            tier_jobs=tier_jobs,
            converted_audio=converted_audio,
            pipeline=pipeline,
            family=family,
            is_unlimited=is_unlimited,
            batch_size=batch_size,
            effective_lang=effective_lang,
            language_code=language_code,
            want_pauses=want_pauses,
            short_pause_marker=short_pause_marker,
            long_pause_marker=long_pause_marker,
            english_open_tag=english_open_tag,
            english_close_tag=english_close_tag,
            capitalize_mode=capitalize_mode,
            pause_scale=pause_scale,
        )

    # Write AVATecH XML tier output if requested (always in ELAN GUI mode;
    # optional on CLI when --output-tier is passed).
    if output_tier_path:
        write_output_tier_xml(output_tier_path, tier_jobs)

    # Write directly into the ELAN .eaf transcript if active on CLI.
    if cli_mode and output_eaf_path and eaf_doc is not None:
        dest_mapping = []
        for src_tid, anns in tier_jobs:
            if args.target_tier:
                dst_tid = args.target_tier
            else:
                dst_tid = args.target_tier_template.format(tier=src_tid)
            eaf_doc.apply_predictions_to_tier(
                source_tier_id=src_tid,
                target_tier_id=dst_tid,
                annotations=anns,
                target_tier_type=args.target_tier_type,
                overwrite_target_tier=args.overwrite_target_tier,
            )
            dest_mapping.append(
                f"{src_tid} (in place)" if dst_tid == src_tid else f"{src_tid} -> {dst_tid}"
            )

        eaf_doc.save(output_eaf_path, create_backup=not args.no_backup)
        print(
            f"Saved transcriptions to '{output_eaf_path}' ({', '.join(dest_mapping)}).",
            flush=True,
        )

    print("RESULT: DONE.", flush=True)


if __name__ == "__main__":
    main()
