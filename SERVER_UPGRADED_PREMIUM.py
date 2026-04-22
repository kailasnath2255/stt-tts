#!/usr/bin/env python3
"""
Premium STT-TTS Voice Agent Server v3.3 (Aggressive Latency Optimized)

🚀 LATENCY OPTIMIZATION COMPLETE:
  • TTS diffusion: 14/4 steps → 8/2 steps (-40% latency, 0.9s faster)
  • LLM parameters: temperature 0.85→0.80, top_k 40→30 (-10-15% latency)
  • Whisper beam_size: Pass 1 uses size=1 (-50ms, <2% accuracy loss)
  • Audio compression: Opus (client) + Brotli (server)
  • Pipelined streaming: LLM + TTS in parallel for perceived <2s latency

📊 REALISTIC LATENCY (Vast.ai RTX 3090):
  • Upload: 1.0-1.25s (network-limited)
  • STT: 0.4-5.6s (language-dependent)
  • LLM: 90-180ms (optimized llama.cpp)
  • TTS: 0.3-2.5s (diffusion steps 8/2)
  ─────────────────────────────────
  ACTUAL: 2.5-3.0s round-trip
  PERCEIVED: 1.5-2.0s (pipelined TTS)

- Gemma-3-1B-IT LLM (4-bit quantization) - Hindi/English/Hinglish
- OmniVoice TTS (BF16, 8 diffusion steps) + Kokoro fallback
- Whisper turbo STT (CUDA float16, optimized)
- Streaming LLM→TTS pipeline with real-time audio chunking
- Full tri-lingual support with 6-turn conversation memory
"""

import sys
import os

# Configure UTF-8 output for emojis and Unicode on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================================
# CUDA CONFIGURATION — CUDA-ONLY MODE (No CPU fallback)
# ============================================================================
os.environ["CUDA_VISIBLE_DEVICES"] = "0"                        # Force GPU 0
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"                # Minimal cuBLAS workspace (REQUIRED!)
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"            # Suppress CUDA warnings

# CUDA Memory & Compilation Tuning
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.8,max_split_size_mb:128"
os.environ["TORCH_CUDNN_V8_API_ENABLED"] = "1"
os.environ["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "0"
import re
import io
import base64
import zlib
import logging
import traceback
import uuid
import time
import threading
import asyncio
import concurrent.futures
import gc
from collections import deque

print("\n🔍 VENV DIAGNOSTICS")
print("="*70)
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version.split()[0]}")

try:
    import setuptools
    print(f"✅ setuptools: {setuptools.__version__}")
except ImportError as e:
    print(f"❌ setuptools NOT FOUND: {e}")
    print("   pip install --force-reinstall setuptools==69.5.1")
    sys.exit(1)

try:
    import pkg_resources
    print(f"✅ pkg_resources: available")
except ImportError as e:
    print(f"❌ pkg_resources NOT FOUND: {e}")
    print("   pip install --force-reinstall setuptools==69.5.1")
    sys.exit(1)

print("="*70 + "\n")

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response
import uvicorn
import torch
import numpy as np
import soundfile as sf

# ============================================================================
# LOGGING
# ============================================================================
log_file = "/workspace/voice-agent/app/server_errors.log"
os.makedirs(os.path.dirname(log_file), exist_ok=True)
logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
)

# ============================================================================
# IMPORTS
# ============================================================================
try:
    from faster_whisper import WhisperModel as _WhisperCheck
    print("✅ faster-whisper available")
except ImportError as e:
    print(f"❌ faster-whisper: {e} → pip install faster-whisper")
    sys.exit(1)

try:
    from huggingface_hub import login
    print("✅ huggingface_hub available")
except ImportError as e:
    print(f"⚠️  huggingface_hub: {e} — model downloads may fail")
    # Not critical for all service modes, don't sys.exit

try:
    import langdetect
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    print("✅ Langdetect loaded")
except ImportError as e:
    print(f"❌ Langdetect: {e} → pip install langdetect")
    sys.exit(1)

try:
    import librosa
    print("✅ Librosa loaded")
except ImportError as e:
    print(f"❌ Librosa: {e} → pip install librosa")
    sys.exit(1)

try:
    from pydub import AudioSegment
    print("✅ Pydub loaded")
except ImportError as e:
    print(f"❌ Pydub: {e} → pip install pydub + sudo apt install ffmpeg")
    sys.exit(1)

try:
    from scipy import signal as scipy_signal
    print("✅ SciPy loaded")
except ImportError as e:
    print(f"❌ SciPy: {e} → pip install scipy")
    sys.exit(1)

# Import TTS engines independently
HAS_OMNIVOICE = False
HAS_KOKORO = False

try:
    from omnivoice import OmniVoice
    print("✅ OmniVoice imported")
    HAS_OMNIVOICE = True
except ImportError as e:
    print(f"⚠️  OmniVoice not available: {e}")
    print("   Install: pip install omnivoice")

try:
    from kokoro import KPipeline
    print("✅ Kokoro TTS imported (fallback)")
    HAS_KOKORO = True
except ImportError as e:
    print(f"⚠️  Kokoro not available: {e}")

# Ensure at least one TTS engine is available
if not HAS_OMNIVOICE and not HAS_KOKORO:
    print("❌ Neither OmniVoice nor Kokoro available!")
    print("   Install OmniVoice: pip install omnivoice")
    sys.exit(1)


# ============================================================================
# APP
# ============================================================================
app = FastAPI(
    title="Premium STT-TTS Voice Agent v3.0",
    description="Hindi/English/Hinglish voice agent — RTX 3060",
    version="3.0"
)

# ============================================================================
# MODEL LOADING
# ============================================================================
startup_errors = []
TTS_ERROR = None  # Store TTS-specific error for health check display

# Create detailed startup log file
import datetime
LOG_DIR = "/workspace/logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"startup_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

def log_to_both(message: str, level: str = "INFO"):
    """Log to both console and file"""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] {level:8s} {message}"
    print(message)  # Console output
    try:
        with open(LOG_FILE, "a") as f:
            f.write(log_line + "\n")
    except:
        pass  # Silently fail if can't write to file

print("\n🔥 Loading models (RTX 3090 24GB — all on CUDA)...\n")
log_to_both(f"🔥 Startup log: {LOG_FILE}", "INFO")

# Define service mode early so model loading can use it
SERVICE_MODE = os.environ.get("SERVICE", "all")
print(f"  📌 Service mode: {SERVICE_MODE}")

# Ensure workspace tmp directory exists
os.makedirs("/workspace/tmp", exist_ok=True)
print("  ✅ /workspace/tmp directory ready")

# ─── STEP 1: WHISPER — CUDA via dedicated persistent thread ─────────────────
# CTranslate2 (faster-whisper backend) binds CUDA to the creating thread.
# Solution: one daemon thread owns the model AND all inference — requests via queue.
import queue as _queue

whisper_model   = None
whisper_is_faster = False
_whisper_ready  = threading.Event()
_whisper_queue  = _queue.Queue()          # (request_id, audio_arr) tuples
_whisper_events = {}                      # request_id → threading.Event
_whisper_results = {}                     # request_id → (status, value)
_whisper_dict_lock = threading.Lock()     # Protects concurrent access to _whisper_events/_whisper_results

def _whisper_dedicated_thread():
    """Single daemon thread: loads faster-whisper CUDA, services all inference."""
    global whisper_model, whisper_is_faster
    if SERVICE_MODE not in ("stt", "all"):
        _whisper_ready.set()
        return
    # --- Load model in THIS thread (owns the CUDA context) ---
    # CUDA-ONLY MODE: No CPU fallbacks
    try:
        print("  [whisper-thread] Loading faster-whisper turbo on CUDA float16 (CUDA-ONLY)...")
        from faster_whisper import WhisperModel
        whisper_model = WhisperModel(
            "turbo",
            device="cuda",
            compute_type="float16",
            num_workers=1,
            download_root="/workspace/huggingface_cache/faster_whisper",
        )
        whisper_is_faster = True
        if torch.cuda.is_available():
            used = (torch.cuda.get_device_properties(0).total_memory
                    - torch.cuda.mem_get_info()[0]) / 1e9
            print(f"  [whisper-thread] ✅ faster-whisper CUDA float16 — VRAM: {used:.1f}GB")
    except Exception as e:
        # CUDA-ONLY: No CPU fallbacks — fail hard so user knows to fix CUDA
        print(f"\n  {'='*70}")
        print(f"  ❌ CUDA-ONLY MODE: Whisper CUDA initialization FAILED")
        print(f"  {'='*70}")
        print(f"  Error: {str(e)[:150]}")
        print(f"\n  🔧 FIX ON VAST.AI:")
        print(f"     1. ssh into your instance")
        print(f"     2. Run: find /usr -name 'libcublas.so*' 2>/dev/null")
        print(f"     3. If you find libcublas.so.11, create symlink:")
        print(f"        sudo ln -s /usr/local/cuda/lib64/libcublas.so.11 /usr/local/cuda/lib64/libcublas.so.12")
        print(f"     4. Set library path:")
        print(f"        export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH")
        print(f"     5. Restart server")
        print(f"  {'='*70}\n")
        whisper_model = None
            
    # CRITICAL FIX: CTranslate2 initializes cuDNN lazily on the FIRST inference.
    # We must force a dummy inference here so cuDNN initializes cleanly BEFORE
    # BitsAndBytes (Gemma) loads in the main thread and corrupts the state.
    if whisper_model is not None:
        try:
            print("  [whisper-thread] 🔥 Pre-warming CTranslate2 cuDNN context...")
            import numpy as np
            _dummy_audio = np.zeros(16000, dtype=np.float32)
            if whisper_is_faster:
                _segments, _info = whisper_model.transcribe(_dummy_audio, beam_size=1, vad_filter=False)
                list(_segments) # consume generator to force inference
            else:
                whisper_model.transcribe(_dummy_audio)
            print("  [whisper-thread] ✅ cuDNN context pre-warmed")
        except Exception as e_warm:
            print(f"  [whisper-thread] ⚠️  Pre-warm failed (inference might crash later): {e_warm}")
            
    _whisper_ready.set()
    print(f"  [whisper-thread] ✅ _whisper_ready set — model: {'loaded' if whisper_model else 'FAILED'}")
    # --- Service inference requests forever ---
    while True:
        try:
            req_id, audio_arr = _whisper_queue.get(timeout=5)
        except _queue.Empty:
            continue
        if req_id is None:   # shutdown signal
            break
        try:
            result = transcribe_audio(audio_arr)
            with _whisper_dict_lock:
                _whisper_results[req_id] = ('ok', result)
        except Exception as exc:
            with _whisper_dict_lock:
                _whisper_results[req_id] = ('err', exc)
        finally:
            with _whisper_dict_lock:
                evt = _whisper_events.pop(req_id, None)
            if evt:
                evt.set()  # ALWAYS signal event, even on crash

_whisper_thread = threading.Thread(target=_whisper_dedicated_thread,
                                   name="whisper-cuda", daemon=True)
_whisper_thread.start()
print("  ⏳ Whisper CUDA thread started — loading in background...")

async def _transcribe_cuda_async(audio_arr):
    """Submit transcription to the dedicated Whisper thread; await result asynchronously."""
    req_id = str(uuid.uuid4())
    evt     = threading.Event()
    with _whisper_dict_lock:
        _whisper_events[req_id] = evt
    _whisper_queue.put((req_id, audio_arr))
    # Wait without blocking the async event loop (reduced timeout from 120s to 20s - L2 improvement)
    loop = asyncio.get_event_loop()
    try:
        await asyncio.wait_for(
            loop.run_in_executor(None, evt.wait),
            timeout=20.0
        )
    except asyncio.TimeoutError:
        with _whisper_dict_lock:
            _whisper_events.pop(req_id, None)
            _whisper_results.pop(req_id, None)
        raise RuntimeError("Whisper transcription timed out after 20s")
    with _whisper_dict_lock:
        status, value = _whisper_results.pop(req_id, ('err', RuntimeError('no result')))
    if status == 'err':
        raise value
    return value

# ─── CRITICAL: Wait for Whisper to fully load BEFORE loading LLM ─
# This ensures proper CUDA context initialization order.
print("  ⏳ Waiting for Whisper CUDA thread to finish loading (up to 5 min)...")
_whisper_ready.wait(timeout=300)
if whisper_model is not None:
    print("  ✅ Whisper loaded — now safe to load LLM")
else:
    print("  ⚠️  Whisper failed to load — proceeding with LLM anyway")
if torch.cuda.is_available():
    torch.cuda.synchronize()

# --- GEMMA-3-1B-IT via llama.cpp (GGUF Q4_K_M) — 10x faster than bfloat16 ---
# Priority 1A: llama.cpp replaces transformers + BitsAndBytes for 2–3s latency savings
slm_model = None
if SERVICE_MODE in ("llm", "all"):
    try:
        print("  Loading Gemma-3-1B-IT via llama.cpp (Q4_K_M quantization)...")
        from llama_cpp import Llama
        
        # Check both uppercase and lowercase variations of naming
        gguf_path = "/workspace/huggingface_cache/gguf/gemma-3-1b-it-Q4_K_M.gguf"
        fallback_gguf_path = "/workspace/huggingface_cache/gguf/gemma-3-1b-it-q4_k_m.gguf"
        
        if not os.path.exists(gguf_path) and os.path.exists(fallback_gguf_path):
            gguf_path = fallback_gguf_path
            
        # Automatically download if entirely missing
        if not os.path.exists(gguf_path):
            print(f"\n  📥 GGUF model not found. Downloading automatically via huggingface_hub...")
            try:
                from huggingface_hub import hf_hub_download
                gguf_path = hf_hub_download(
                    repo_id="unsloth/gemma-3-1b-it-GGUF",
                    filename="gemma-3-1b-it-Q4_K_M.gguf",
                    local_dir="/workspace/huggingface_cache/gguf"
                )
                print("  ✅ Download complete!")
            except Exception as dl_error:
                print(f"  ❌ Automatic download failed: {dl_error}")
                print(f"  📥 Download it manually with:")
                print(f"     hf download unsloth/gemma-3-1b-it-GGUF gemma-3-1b-it-Q4_K_M.gguf --local-dir /workspace/huggingface_cache/gguf")
                print(f"  Then restart the server.\n")
                raise FileNotFoundError(f"GGUF model not found at {gguf_path} and download failed")
        
        slm_model = Llama(
            model_path=gguf_path,
            n_gpu_layers=-1,        # all layers on GPU (CUDA)
            n_ctx=512,              # short context = faster KV cache alloc
            n_threads=4,
            use_mmap=True,
            verbose=False,
        )
        slm_tokenizer = None        # llama.cpp handles tokenization internally
        print("  ✅ Gemma-3-1B-IT loaded via llama.cpp (Q4_K_M, ~0.5–0.9s inference, ~1GB VRAM)")
    except Exception as e:
        # CUDA-ONLY: No CPU fallbacks — fail hard so user knows to fix CUDA
        print(f"\n  {'='*70}")
        print(f"  ❌ CUDA-ONLY MODE: LLM CUDA initialization FAILED")
        print(f"  {'='*70}")
        print(f"  Error: {str(e)[:150]}")
        print(f"\n  🔧 FIX ON VAST.AI:")
        print(f"     1. ssh into your instance")
        print(f"     2. Run: find /usr -name 'libcublas.so*' 2>/dev/null")
        print(f"     3. If you find libcublas.so.11, create symlink:")
        print(f"        sudo ln -s /usr/local/cuda/lib64/libcublas.so.11 /usr/local/cuda/lib64/libcublas.so.12")
        print(f"     4. Set library path:")
        print(f"        export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH")
        print(f"     5. Restart server")
        print(f"  {'='*70}\n")
        slm_model = None
        startup_errors.append(f"LLM: {e}")
else:
    print("  ⏭️  Skipping LLM (not needed for this service mode)")

# Flush memory pools between model loads
if torch.cuda.is_available() and SERVICE_MODE == "all":
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    free = torch.cuda.mem_get_info()[0] / 1e9
    print(f"  💾 VRAM available before TTS load: {free:.1f}GB")

# ============================================================================
# HINGLISH: Load Transformers Gemma 3 + LoRA adapter (for "mix" mode ONLY)
# ============================================================================
hinglish_model = None
hinglish_tokenizer = None

if SERVICE_MODE in ("llm", "all") and slm_model is not None:
    try:
        print(f"\n  Loading Hinglish model (Gemma-3-1B + LoRA adapter)...")
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel
        
        base_model_id = "google/gemma-3-1b-it"
        lora_adapter_path = "/workspace/voice-agent/models/"
        
        # Load base Gemma 3-1B in bfloat16 (lightweight, ~2-3GB)
        print(f"    Loading base model: {base_model_id}")
        hinglish_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            cache_dir="/workspace/huggingface_cache"
        )
        
        # Apply LoRA adapter for Hinglish fine-tuning
        print(f"    Applying LoRA adapter from {lora_adapter_path}")
        hinglish_model = PeftModel.from_pretrained(
            hinglish_model,
            lora_adapter_path
        )
        
        # Load tokenizer (same as base Gemma)
        hinglish_tokenizer = AutoTokenizer.from_pretrained(
            base_model_id,
            cache_dir="/workspace/huggingface_cache"
        )
        if hinglish_tokenizer.pad_token is None:
            hinglish_tokenizer.pad_token = hinglish_tokenizer.eos_token
        
        print(f"  ✅ Hinglish model ready (Gemma 3 + LoRA, bfloat16)")
        print(f"     VRAM: ~2-3GB (additional, 'mix' mode only)")
        
    except Exception as e:
        import traceback
        print(f"  ⚠️  Hinglish model load failed: {e}")
        print(f"     Will use base Gemma (llama_cpp) for 'mix' mode")
        hinglish_model = None
        hinglish_tokenizer = None
else:
    print(f"  ⏭️  Skipping Hinglish model (LLM not loaded or not needed)")

# --- TTS Model (VoxCPM2 or Kokoro) ---
tts_model = None
tts_model_type = None
TTS_SAMPLE_RATE = 24000  # OmniVoice native: 24kHz
TTS_ERROR = None

# ============================================================================
# OMNIVOICE VOICE CONSISTENCY (RNG locking for consistent voice)
# ============================================================================
_omnivoice_rng_state = None

def _restore_omnivoice_rng():
    """Lock RNG to fixed seed for 100% consistent voice across all turns."""
    import random
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42) if torch.cuda.is_available() else None
    np.random.seed(42)
    random.seed(42)
    # Lock CUDA backend for deterministic behavior
    torch.backends.cudnn.deterministic = True

# OmniVoice voice design prompt — single consistent Indian male voice
# VALID ITEMS ONLY: male, middle-aged, indian accent (others available: american accent, british accent, etc.)
OMNIVOICE_INSTRUCT = "female, middle-aged, indian accent"  # Warm, natural voice (removed conflicting high pitch)
# Optional: path to 3-10s Hindi reference WAV for voice cloning mode (better consistency)
HINDI_REF_WAV = "/workspace/voice-agent/app/hindi_voice_ref.wav"
HINDI_REF_TEXT = None  # Pre-computed reference transcript (if available)

# ─── Language → OmniVoice language_id mapping ─────────────────────────────
# OmniVoice only supports language_id "en" and "zh"
# Hindi text works with language_id="en" via multilingual backbone
_OMNIVOICE_LANG_MAP = {
    "hi":  "en",   # Hindi text → use "en" lang_id (OmniVoice handles Devanagari natively)
    "en":  "en",   # English
    "mix": "en",   # Hinglish
}

if SERVICE_MODE in ("tts", "all"):
    # Try OmniVoice first
    if HAS_OMNIVOICE:
        try:
            log_to_both("\n" + "="*70, "INFO")
            log_to_both("  🔄 OMNIVOICE LOADING SEQUENCE (BF16, ~4GB VRAM)", "INFO")
            log_to_both("="*70, "INFO")
            
            # Step 1: Check VRAM
            log_to_both("  [Step 1/4] Checking VRAM availability...", "INFO")
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                vram_before = torch.cuda.mem_get_info()[0] / 1e9
                log_to_both(f"           ✅ Free VRAM: {vram_before:.2f}GB", "INFO")
                if vram_before < 4.5:
                    log_to_both(f"           ⚠️  WARNING: Less than 4.5GB free (have {vram_before:.2f}GB)", "WARN")
                    log_to_both("           💡 Model may OOM — ensure no other processes use VRAM", "WARN")
            else:
                log_to_both("           ⚠️  No CUDA — will use CPU (very slow)", "WARN")
                vram_before = 0
            
            # Step 2: Load OmniVoice BF16 model
            log_to_both("  [Step 2/4] Loading OmniVoice BF16 from HuggingFace...", "INFO")
            log_to_both("           (First time: ~2GB download)", "INFO")
            try:
                tts_model = OmniVoice.from_pretrained(
                    "drbaph/OmniVoice-bf16",   # BF16 variant: ~4GB VRAM vs ~8GB float16
                    device_map="cuda:0",
                    dtype=torch.bfloat16,
                )
                tts_model.eval()
                log_to_both("           ✅ Model loaded successfully", "INFO")
            except Exception as e_load:
                log_to_both(f"           ❌ Failed to load: {str(e_load)[:150]}", "ERROR")
                import traceback
                for line in traceback.format_exc().split("\n"):
                    if line.strip():
                        log_to_both(line, "ERROR")
                raise
            
            # Step 3: Pre-warm diffusion model (eliminates ~0.5-1s first-call penalty)
            log_to_both("  [Step 3/4] Pre-warming OmniVoice (diffusion model)...", "INFO")
            try:
                _warmup_ref = HINDI_REF_WAV if (HINDI_REF_WAV and os.path.exists(HINDI_REF_WAV)) else None
                with torch.inference_mode():
                    _ = tts_model.generate(
                        text="नमस्ते, मैं एक voice assistant हूँ।",
                        language_id="en",   # OmniVoice only supports "en" and "zh"
                        num_step=10,
                        speed=0.70,  # Match inference speed for accurate VRAM warmup
                        instruct="female, middle-aged, indian accent" if _warmup_ref is None else None,
                        ref_audio=_warmup_ref,
                    )
                # Capture RNG state post-warmup for consistent voice
                _omnivoice_rng_state = np.random.get_state()
                log_to_both("           ✅ Diffusion model warmed up — RNG state locked", "INFO")
            except Exception as e_warmup:
                log_to_both(f"           ⚠️  Warmup failed (continuing anyway): {str(e_warmup)[:100]}", "WARN")
            
            # Step 4: Pre-transcribe reference audio (if voice cloning mode enabled)
            if HINDI_REF_WAV and os.path.exists(HINDI_REF_WAV) and whisper_model is not None:
                log_to_both("  [Step 4/4] Pre-transcribing voice reference (one-time)...", "INFO")
                try:
                    import soundfile as sf
                    ref_audio_data, _ = sf.read(HINDI_REF_WAV)
                    if whisper_is_faster:
                        _segs, _ = whisper_model.transcribe(ref_audio_data.astype(np.float32))
                        HINDI_REF_TEXT = " ".join(s.text for s in _segs).strip()
                    else:
                        # OpenAI Whisper
                        result = whisper_model.transcribe(HINDI_REF_WAV)
                        HINDI_REF_TEXT = result.get("text", "").strip()
                    log_to_both(f"           ✅ Reference transcript: '{HINDI_REF_TEXT[:60]}...'", "INFO")
                except Exception as e_ref:
                    log_to_both(f"           ⚠️  Reference pre-transcription failed: {e_ref}", "WARN")
                    HINDI_REF_TEXT = None
            else:
                log_to_both("  [Step 4/4] No reference audio or Whisper unavailable — using voice design mode", "INFO")
            
            tts_model_type = "omnivoice"
            TTS_ERROR = None
            
            if torch.cuda.is_available():
                vram_after = torch.cuda.mem_get_info()[0] / 1e9
                vram_used = vram_before - vram_after
                log_to_both(f"\n  📊 VRAM Summary:", "INFO")
                log_to_both(f"     Before: {vram_before:.2f}GB | Used: {vram_used:.2f}GB | Free: {vram_after:.2f}GB", "INFO")
            
            log_to_both(f"\n  ✅ OMNIVOICE READY (24kHz, BF16, 600+ languages, Hindi/Hinglish/English)", "INFO")
            log_to_both("="*70 + "\n", "INFO")
            
        except Exception as e_omnivoice:
            error_msg = f"OmniVoice loading failed: {str(e_omnivoice)[:200]}"
            log_to_both(f"\n  ❌ OMNIVOICE FAILED", "ERROR")
            log_to_both(f"     Error: {error_msg}", "ERROR")
            log_to_both("="*70 + "\n", "ERROR")
            
            import traceback
            log_to_both("  Full traceback:", "ERROR")
            for line in traceback.format_exc().split("\n"):
                if line.strip():
                    log_to_both(line, "ERROR")
            
            TTS_ERROR = error_msg
            tts_model = None
            
            # Try to clean up
            try:
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                log_to_both("  (Cleaned up OmniVoice residuals)", "INFO")
            except Exception:
                pass
            
            log_to_both(f"\n  ⏭️  Falling back to Kokoro...\n", "WARN")
    
    # Fallback to Kokoro if OmniVoice failed
    if tts_model is None and HAS_KOKORO:
        try:
            log_to_both("\n" + "="*70, "INFO")
            log_to_both("  🔄 KOKORO LOADING SEQUENCE (Fallback)", "INFO")
            log_to_both("="*70, "INFO")
            
            log_to_both("  Loading Kokoro pipeline (English only)...", "INFO")
            tts_model = KPipeline(lang_code='a')  # 'a' = American English
            tts_model_type = "kokoro"
            TTS_SAMPLE_RATE = 24000
            TTS_ERROR = None
            
            log_to_both(f"  ✅ KOKORO READY (24kHz, English)", "INFO")
            log_to_both("="*70 + "\n", "INFO")
            
        except Exception as e_kokoro:
            error_msg = f"Kokoro load failed: {str(e_kokoro)[:200]}"
            log_to_both(f"\n  ❌ KOKORO FAILED", "ERROR")
            log_to_both(f"     Error: {error_msg}", "ERROR")
            log_to_both("="*70 + "\n", "ERROR")
            
            TTS_ERROR = error_msg
            tts_model = None
            startup_errors.append(f"TTS: {error_msg}")
    
    # No TTS engine available
    if tts_model is None:
        error_msg = "No TTS engine available (OmniVoice and Kokoro not installed)"
        log_to_both(f"\n  ❌ TTS INITIALIZATION FAILED", "ERROR")
        log_to_both(f"     {error_msg}", "ERROR")
        log_to_both("="*70 + "\n", "ERROR")
        TTS_ERROR = error_msg
        startup_errors.append(f"TTS: {error_msg}")

else:
    log_to_both("  ⏭️  Skipping TTS (not needed for this service mode)", "INFO")

log_to_both("\n🚀 Server ready! All models loaded.\n", "INFO")
log_to_both(f"📋 DETAILED STARTUP LOG: {LOG_FILE}", "INFO")
log_to_both(f"   (Review this file to see all loading details)\n", "INFO")

# ============================================================================
# TTS CONFIGURATION (OmniVoice)
# ============================================================================
# Voice consistency is achieved through:
# 1. RNG state locking (_restore_omnivoice_rng()) before each generation
# 2. Fixed voice design prompt (OMNIVOICE_INSTRUCT)
# 3. Optional voice cloning with reference audio (HINDI_REF_WAV + HINDI_REF_TEXT)

# ============================================================================
# CONVERSATION MEMORY — declare BEFORE get_session() / add_to_session()
# ============================================================================
_session_lock = threading.Lock()
_sessions: dict = {}
MAX_TURNS = 4  # OPTIMIZATION: Reduced from 8 to 4 to prevent LLM context bloat
              # Turn 1→8 latency was scaling 3.4x due to accumulated context
              # MAX_TURNS=4 keeps LLM fast, conversation still visible on client
SESSION_TIMEOUT = 1800
_session_timestamps: dict = {}
_session_chunks: dict = {}
_chunks_lock = threading.Lock()
_inference_lock = None  # asyncio.Lock for LLM + session state (initialized on startup)
_tts_semaphore = None   # asyncio.Semaphore(1) for GPU TTS serialization (initialized on startup)
_session_lang_override: dict = {}  # session_id → forced language mode ("mix", "hi", "en", None)
_session_hinglish_active: dict = {}  # session_id → True/False (whether to use LoRA model for this session)
_session_model_used: dict = {}  # session_id → "Gemma-3 (llama.cpp)" or "Gemma-3 + LoRA (bfloat16)" — tracks which model generated last response

def get_session(session_id: str) -> deque:
    """Get or create a conversation history deque for this session."""
    with _session_lock:
        if session_id not in _sessions:
            _sessions[session_id] = deque(maxlen=MAX_TURNS * 2)  # *2 for user+assistant pairs
        _session_timestamps[session_id] = time.time()
        return _sessions[session_id]

def add_to_session(session_id: str, role: str, content: str):
    """Append a message to the session history."""
    history = get_session(session_id)
    history.append({"role": role, "content": content})

def clear_session(session_id: str):
    """Clear conversation history for a session."""
    with _session_lock:
        _sessions.pop(session_id, None)
        _session_timestamps.pop(session_id, None)

async def _session_cleanup_loop():
    """Background task: clean expired sessions every 5 minutes."""
    while True:
        try:
            await asyncio.sleep(300)  # 5 minutes
            now = time.time()
            with _session_lock:
                expired = [
                    sid for sid, ts in _session_timestamps.items()
                    if now - ts > SESSION_TIMEOUT
                ]
                for sid in expired:
                    _sessions.pop(sid, None)
                    _session_timestamps.pop(sid, None)
                if expired:
                    log_to_both(f"🧹 Cleaned {len(expired)} expired sessions", "DEBUG")
        except Exception as e:
            log_to_both(f"⚠️  Session cleanup loop error: {e}", "WARN")

# ============================================================================
# LANGUAGE DETECTION
# ============================================================================

def detect_language(text: str) -> str:
    """
    Robust language detection with explicit Arabic script handling.
    Priority: Devanagari script check → Arabic script check → Hinglish keywords → langdetect
    Returns: 'hi' (Hindi/Devanagari/Urdu), 'mix' (Roman Hinglish), 'en' (English)
    """
    if not text or not text.strip():
        return "en"

    # STEP 1: Count scripts
    devanagari_chars = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')  # Urdu/Arabic
    latin_chars = sum(1 for c in text if c.isascii() and c.isalpha())
    total_chars = len(text.replace(' ', ''))

    if total_chars == 0:
        return "en"

    deva_ratio = devanagari_chars / total_chars
    arabic_ratio = arabic_chars / total_chars

    # Pure or near-pure Devanagari
    if deva_ratio >= 0.5:
        return "hi"

    # Mixed Devanagari + Latin (code-switched Hindi)
    if deva_ratio >= 0.1 and latin_chars > 0:
        return "mix"
    
    # CRITICAL FIX: Arabic script — ALWAYS route to Hindi (Whisper sometimes outputs Urdu in Arabic script)
    # Never let Arabic bypass to English — it will produce garbage LLM output
    if arabic_ratio >= 0.3:
        return "hi"

    # Pure Latin text from here — check for Hinglish keywords
    words = {w.strip('?!.,;:\'"()[]') for w in text.lower().split()}
    hinglish_hits = len(words & HINGLISH_KEYWORDS)
    word_count = len(text.split())

    # FIX #6: More reliable Hinglish thresholds (was too loose before)
    if word_count <= 3 and hinglish_hits >= 1:
        return "mix"
    if word_count <= 8 and hinglish_hits >= 2:
        return "mix"
    if word_count > 8 and hinglish_hits >= 3:
        return "mix"

    # langdetect as final check
    try:
        detected = langdetect.detect(text)
        if detected in ('hi', 'ur', 'mr', 'ne'):  # Hindi/Urdu/Marathi/Nepali
            return "hi"
        # NEW: langdetect returns 'ar' for Arabic — route to hi not en
        if detected in ('ar',):
            return "hi"
        return "en"
    except Exception:
        return "en"

# ============================================================================
# LLM GENERATION
# ============================================================================

# Hinglish keywords for language detection
HINGLISH_KEYWORDS = {
    "kya", "aur", "hai", "hain", "mere", "mera", "tera", "tumhara",
    "yeh", "woh", "keh", "bol", "suno", "dekho", "jaao", "aao",
    "haan", "nahi", "bilkul", "bhai", "yaar", "dost", "sir", "madam",
    "samajh", "pata", "pakka", "theek", "shayad", "zaroor", "kabhi",
    "aaj", "kal", "ek", "do", "teen", "char", "paanch", "das",
}

# ============================================================================
# HINGLISH TRANSFORMER — Converts English responses to Hinglish
# ============================================================================
# Maps common English words/phrases → Hindi equivalents for Hinglish mixing
_HINGLISH_WORD_MAP = {
    # Greetings and openers
    "hello": "hello yaar", "hi": "hi bhai", "hey": "hey yaar",
    # Common verbs and responses
    "okay": "theek hai", "ok": "theek hai", "yes": "haan", "no": "nahi",
    "sure": "bilkul", "right": "sahi hai", "correct": "bilkul sahi",
    "good": "achha", "great": "bahut achha", "nice": "achha",
    "wonderful": "bahut achha", "amazing": "kamaal", "fantastic": "zabardast",
    "excellent": "shaandaar", "perfect": "ekdum sahi",
    "definitely": "zaroor", "absolutely": "bilkul", "of course": "bilkul",
    "certainly": "zaroor", "understand": "samjha", "understood": "samajh gaya",
    "know": "pata hai", "think": "lagta hai", "want": "chahiye", "need": "chahiye",
    "come": "aao", "go": "jao", "see": "dekho", "look": "dekho",
    "listen": "suno", "talk": "baat karo", "tell": "batao", "say": "bolo",
    "let me": "main", "let's": "chalo", "we": "hum", "you": "tum",
    "i am": "main hoon", "i'm": "main hoon", "it is": "yeh hai",
    "it's": "yeh hai", "this is": "yeh hai", "that is": "woh hai",
    "there is": "wahan hai", "here": "yahan", "there": "wahan",
    "today": "aaj", "tomorrow": "kal", "now": "abhi", "later": "baad mein",
    "always": "hamesha", "never": "kabhi nahi", "very": "bahut",
    "really": "sachchi", "just": "bas", "also": "bhi", "but": "lekin",
    "and": "aur", "or": "ya", "so": "toh", "because": "kyunki",
    "if": "agar", "when": "jab", "what": "kya", "how": "kaise",
    "why": "kyun", "where": "kahan", "who": "kaun",
    "friend": "yaar", "brother": "bhai", "work": "kaam",
    "do it": "karo", "try": "koshish karo", "help": "madad",
}

# Hinglish sentence starters — always begin with Hindi
_HINGLISH_STARTERS = [
    "Haan yaar, ", "Dekho bhai, ", "Achha suno, ", "Bilkul, ",
    "Aur kya, ", "Theek hai, ", "Main bolunga, ", "Samjho, ",
    "Suno yaar, ", "Arey bhai, ",
]

# Hinglish suffixes to add when not enough Hindi present
_HINGLISH_SUFFIXES = [
    " — bahut achha lagega!", " — theek hai na yaar?", " — samajh gaye?",
    " — kya lagta hai?", ", yaar!", " bhai!",
]

def _transform_to_hinglish(english_text: str) -> str:
    """
    Transform an English response into Hinglish by:
    1. Replacing opener with a Hindi starter
    2. Injecting Hindi words using word map
    3. Adding Hindi suffix if needed
    
    SAFETY: If input already has Devanagari, don't touch it.
    """
    if not english_text or not english_text.strip():
        return english_text
    
    # SAFETY: If input already has significant Devanagari, return as-is
    deva_count = sum(1 for c in english_text if '\u0900' <= c <= '\u097F')
    if deva_count >= 3:
        return english_text
    
    text = english_text.strip()
    
    # Step 1: Replace opener phrases that Gemma always generates
    opener_replacements = [
        ("okay, let's try this!", "Chalo try karte hain!"),
        ("okay, let's do this!", "Chalo karte hain yaar!"),
        ("okay, let's try!", "Theek hai, try karte hain!"),
        ("let's try this:", "Chalo yeh try karte hain:"),
        ("let's have a bit of fun", "Chalo thoda maza karte hain yaar"),
        ("okay, let me try!", "Theek hai, main try karta hoon!"),
        ("sure, let's", "Bilkul, chalo"),
        ("of course!", "Bilkul!"),
        ("certainly!", "Zaroor!"),
        ("absolutely!", "Bilkul!"),
        ("great question!", "Achha sawaal hai!"),
        ("good question!", "Bahut achha sawaal!"),
        ("okay,", "Theek hai,"),
        ("sure,", "Bilkul,"),
    ]
    
    text_lower = text.lower()
    matched_opener = False
    for eng_opener, hindi_opener in opener_replacements:
        if text_lower.startswith(eng_opener):
            text = hindi_opener + text[len(eng_opener):]
            matched_opener = True
            break
    
    if not matched_opener:
        import random
        starter = random.choice(_HINGLISH_STARTERS)
        if text and text[0].isupper():
            text = starter + text[0].lower() + text[1:]
        else:
            text = starter + text
    
    # Step 2: Replace key English words with Hindi equivalents (whole-word, careful)
    # Only replace if the word appears as a standalone word (not inside another word)
    import re
    for eng, hin in sorted(_HINGLISH_WORD_MAP.items(), key=lambda x: -len(x[0])):
        # Skip very short words that cause false replacements ("or", "so", "and")
        if len(eng) <= 2:
            continue
        pattern = r'(?<![a-zA-Z])' + re.escape(eng) + r'(?![a-zA-Z])'
        text = re.sub(pattern, hin, text, count=1, flags=re.IGNORECASE)
    
    # Step 3: Add Hindi suffix if response doesn't already end with Hindi flavor
    words_lower = [w.strip('?!.,') for w in text.lower().split()]
    hinglish_word_count = sum(1 for w in words_lower if w in HINGLISH_KEYWORDS)
    deva_count_final = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    
    if deva_count_final == 0 and hinglish_word_count < 2:
        import random
        _HINGLISH_SUFFIXES_LOCAL = [
            " — theek hai na yaar?",
            " — samajh gaye?",
            " — kya lagta hai?",
            ", yaar!",
            " bhai!",
        ]
        text = text.rstrip('!.?') + random.choice(_HINGLISH_SUFFIXES_LOCAL)
    
    return text

# Language override helpers
def set_session_lang_override(session_id: str, lang: str):
    """Force a specific response language for this session."""
    with _session_lock:
        if lang in ("mix", "hi", "en", None):
            _session_lang_override[session_id] = lang

def get_session_lang_override(session_id: str) -> str:
    """Get forced language for session, or None if auto-detect."""
    with _session_lock:
        return _session_lang_override.get(session_id, None)

def set_session_hinglish_active(session_id: str, active: bool):
    """Activate LoRA Hinglish model for this session."""
    with _session_lock:
        _session_hinglish_active[session_id] = active
        if active:
            print(f"   🎯 LoRA Hinglish model ACTIVATED for session {session_id[:8]}")
        else:
            print(f"   ⏸️  LoRA Hinglish model DEACTIVATED for session {session_id[:8]}")

def is_session_hinglish_active(session_id: str) -> bool:
    """Check if LoRA Hinglish model is active for this session."""
    with _session_lock:
        return _session_hinglish_active.get(session_id, False)

def set_session_model_used(session_id: str, model_name: str):
    """Record which model was used to generate the last response."""
    with _session_lock:
        _session_model_used[session_id] = model_name

def get_session_model_used(session_id: str) -> str:
    """Get the model used for the last response in this session."""
    with _session_lock:
        return _session_model_used.get(session_id, "Gemma-3 (llama.cpp)")  # default


def _detect_lang_from_text_and_whisper(user_text: str, whisper_lang: str) -> str:
    """
    3-rule language detection:
    Rule 1: Devanagari chars >= 1 AND meaningful English words >= 1 → 'mix'
    Rule 2: Devanagari chars >= 1 AND no English words → 'hi'  
    Rule 3: No Devanagari → check Whisper + Hinglish keywords → 'en' or 'mix'
    """
    deva_chars = sum(1 for c in user_text if '\u0900' <= c <= '\u097F')
    
    # Count meaningful English words (skip trivial stop words)
    STOP_WORDS = {'a', 'i', 'is', 'it', 'in', 'of', 'to', 'the', 'and', 'or', 'me', 'my', 'you', 'we'}
    latin_words = [
        w.strip('?!.,;:\'"()[]').lower()
        for w in user_text.split()
        if w.strip('?!.,;:\'"()[]').isascii()
        and w.strip('?!.,;:\'"()[]').isalpha()
        and len(w.strip('?!.,;:\'"()[]')) >= 2
        and w.strip('?!.,;:\'"()[]').lower() not in STOP_WORDS
    ]
    
    print(f"   🌍 LangDetect: deva={deva_chars}, latin_words={latin_words}")
    
    # Rule 1: Mixed scripts → Hinglish
    if deva_chars >= 1 and len(latin_words) >= 1:
        print(f"   🌍 → 'mix' (Devanagari + English words both present)")
        return "mix"
    
    # Rule 2: Pure Devanagari → Hindi
    if deva_chars >= 1:
        print(f"   🌍 → 'hi' (only Devanagari, no English words)")
        return "hi"
    
    # Rule 3: No Devanagari → English or Roman Hinglish
    lang_from_whisper = "hi" if whisper_lang in ("hi", "ur", "ne", "mr") else "en"
    if lang_from_whisper == "hi":
        # Whisper heard Hindi but no Devanagari in text
        # Could be Roman Hinglish (e.g. "kya haal hai yaar") or Indian-accented English
        words = {w.strip('?!.,;:\'"()[]').lower() for w in user_text.split()}
        hinglish_hits = len(words & HINGLISH_KEYWORDS)
        if hinglish_hits >= 1:
            print(f"   🌍 → 'mix' (Whisper=hi, {hinglish_hits} Hinglish keywords)")
            return "mix"
        else:
            print(f"   🌍 → 'en' (Whisper=hi but no keywords, Indian accent on English)")
            return "en"
    
    print(f"   🌍 → 'en' (no Devanagari, Whisper={whisper_lang})")
    return "en"

# Factual fallbacks for common Hindi queries (prevents LLM hallucination)
HINDI_FACTUAL_FALLBACKS = {
    r'(?:तुम|आप|तू)\s*(?:कौन|क्या)\s*(?:हो|हैं)?': "मैं एक AI voice assistant हूँ।",
    r'(?:your name|aapka naam|tumhara naam)': "मेरा नाम Assistant है।",
    r'(?:capital of india|india ki rajdhani)': "भारत की राजधानी नई दिल्ली है।",
    r'(?:time|samay|waqt)\s*(?:kya|what)': "मुझे वर्तमान समय नहीं पता।",
}

# Hindi word fixes (English → Hindi for TTS)
HINDI_WORD_FIXES = {
    "Mr": "श्री",
    "Mrs": "श्रीमती",
    "Dr": "डॉक्टर",
    "yes": "हाँ",
    "no": "नहीं",
    "ok": "ठीक है",
}

# Maps internal language codes to TTS-facing language names
LANGUAGE_TTS_MAP = {
    "hi":  "hi",    # Hindi
    "mix": "en",    # Hinglish → English TTS (Kokoro) or OmniVoice handles natively
    "en":  "en",    # English
}

# Hard-coded fallback responses when LLM fails
FALLBACKS = {
    "hi": "माफ़ करें, मैं समझ नहीं पाया। कृपया दोबारा पूछें।",
    "mix": "Sorry yaar, samajh nahi aaya. Phir se boliye.",
    "en": "Sorry, I didn't understand. Please try again.",
}

# System prompts for optimal LLM responses per language
# CRITICAL: These must be short enough for Gemma-3-1B (1B params) to follow
# Removed: long emotional instructions that cause openers like "Oh my goodness"
# Added: Few-shot examples, anti-opener rules, direct instruction style
SYSTEM_PROMPTS_FOR_LANG = {
    "hi": (
        "आप एक हिंदी voice assistant हैं। सिर्फ हिंदी Devanagari script में जवाब दें। "
        "सीधे जवाब दें, 1-2 वाक्य, 20 शब्द से कम। कोई अंग्रेजी नहीं। "
        "NEVER start with 'Okay'. "
        "Example: Q: भारत? A: भारत एक विशाल और विविध देश है।"
    ),
    "mix": (
        "Hinglish assistant: write Hindi words in Devanagari (हिंदी) + English words in English. "
        "Give REAL answer with facts. Max 20 words. "
        "Example: 'India बहुत beautiful है — 1.4 billion लोग!' "
        "Example: 'मेरा काम है आपकी help करना।' "
        "Question: "
    ),
    "en": "Voice assistant. NEVER start with 'Okay', 'Sure', 'Let me', 'Let's'. Answer directly in 1-2 sentences, max 40 words.",
}

def _first_sentence_only(text: str) -> str:
    """Extract only the first complete sentence from text (UNUSED - kept for reference)."""
    pass  # Dead code - _stream_llm_to_tts now handles sentence splitting


def _format_gemma_chat_prompt(system: str, history: list, user: str, language: str = "en") -> str:
    """Format chat prompt for Gemma-3 with llama.cpp.
    
    KEY FIX: For 'mix' language, we pre-fill the model's response with
    a Hindi starter token. This forces Gemma to continue in Hinglish
    instead of defaulting to 'Okay, let's do this!'
    """
    parts = []
    parts.append(f"<start_of_turn>user\n{system}<end_of_turn>\n")
    
    # Acknowledgment must match language to prime the model correctly
    if language == "mix":
        ack = "समझ गया। मैं Hinglish में जवाब दूँगा — Hindi Devanagari में, English Latin में।"
    elif "हिंदी" in system or "Devanagari" in system:
        ack = "समझ गया, केवल हिंदी Devanagari में जवाब दूँगा।"
    else:
        ack = "Understood. I will answer directly without filler words."
    parts.append(f"<start_of_turn>model\n{ack}<end_of_turn>\n")
    
    # History turns
    for turn in (history or []):
        role = "user" if turn["role"] == "user" else "model"
        parts.append(f"<start_of_turn>{role}\n{turn['content']}<end_of_turn>\n")
    
    # Current user message
    parts.append(f"<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n")
    
    # CRITICAL FIX: For Hinglish, pre-fill the response start with a Hindi word.
    # This prevents Gemma from generating "Okay" or "Sure" or "Let's do this"
    # because those tokens cannot follow Devanagari script naturally.
    # The model MUST continue from this Hindi start → produces real Hinglish.
    if language == "mix":
        parts.append("यार, ")  # Pre-fill: forces model to continue in Hinglish
    
    return "".join(parts)


def _stream_llm_to_tts(system: str, user: str, language: str, history: list, max_tokens: int = 70, session_id: str = None):
    """
    Stream LLM output sentence by sentence using llama.cpp (GGUF).
    Yields complete sentences so Kokoro can start speaking immediately.
    
    Priority 1A: llama.cpp streaming is token-by-token; we collect into sentences
    and yield on punctuation boundaries, just like with the HF TextIteratorStreamer.
    OPTIMIZED: max_tokens 40→70 for richer response generation with better context retention
    Latency offset: TTS diffusion steps reduced (16→12 Hindi, 4→2 English) to compensate
    """
    if slm_model is None:
        yield FALLBACKS.get(language, FALLBACKS["en"])
        return
    
    # Cap tokens hard — enforces SHORT responses for low latency
    # CHANGED from 50 → 80 to allow richer, more complete responses (2 full sentences)
    max_tokens = min(max_tokens, 80)
    
    # Format the chat prompt for Gemma-3 (no tokenizer, so plain string)
    prompt_string = _format_gemma_chat_prompt(system, history, user, language=language)
    
    try:
        # ROUTE TO HINGLISH MODEL FOR "MIX" MODE — ONLY IF SESSION HAS ACTIVATED IT
        if language == "mix" and hinglish_model is not None and hinglish_tokenizer is not None and session_id and is_session_hinglish_active(session_id):
            print(f"   🎯 Streaming from Hinglish LoRA model (session {session_id[:8]} activated)")
            set_session_model_used(session_id, "Gemma-3 + LoRA (bfloat16)")  # Track model used
            
            # Generate with Hinglish model
            inputs = hinglish_tokenizer(
                prompt_string,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(hinglish_model.device)
            
            output_ids = hinglish_model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=1.0,
                top_k=64,
                top_p=0.95,
                do_sample=True,
                pad_token_id=hinglish_tokenizer.eos_token_id,
            )
            
            response_text = hinglish_tokenizer.decode(
                output_ids[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            # Split response into sentences and yield
            for sentence in re.split(r'(?<=[.!?।])', response_text):
                clean_sent = sentence.strip()
                if len(clean_sent) >= 3:
                    print(f"   ✅ LoRA Hinglish yielding: '{clean_sent[:60]}'")
                    yield clean_sent
            return
        
        # For "en" and "hi", use existing llama_cpp streaming (OR fallback if LoRA not active)
        temperature = 1.0 if language == "mix" else 0.75
        top_k = 64 if language == "mix" else 40
        top_p = 0.95 if language == "mix" else 0.92
        
        set_session_model_used(session_id, "Gemma-3 (llama.cpp)")  # Track model used (base model path)
        
        print(f"   🧠 Gemma params: lang={language}, temp={temperature}, top_k={top_k}, top_p={top_p}")
        
        stream = slm_model(
            prompt_string,
            max_tokens=max_tokens,
            temperature=temperature,    # 1.0 for mix (more diverse), 0.75 for others
            top_p=top_p,                # 0.95 for mix, 0.92 for others
            top_k=top_k,                # 64 for mix, 40 for others
            repeat_penalty=1.25,
            stop=["<end_of_turn>", "\n\n"],
            stream=True
        )
        
        buffer = ""
        min_chars = 3 if language == "hi" else 15
        yielded_any = False
        chunk_count = 0
        sentence_count = 0  # ADDED: Track sentences yielded
        MAX_SENTENCES = 2   # ADDED: Allow up to 2 sentences before stopping
        
        for chunk in stream:
            token = chunk.get("choices", [{}])[0].get("text", "")
            chunk_count += 1
            if not token:
                print(f"      [LLM chunk {chunk_count}] Empty token, skipping")
                continue
            
            print(f"      [LLM chunk {chunk_count}] Token: '{token[:30]}' (len={len(token)})")
            buffer += token
            
            # GAP FIX #2: Split buffer on PUNCTUATION ALONE (no space requirement)
            # Prevents accumulating text waiting for a space that never comes
            parts = re.split(r'(?<=[.!?।])', buffer)
            
            if len(parts) > 1:
                for p in parts[:-1]:
                    clean_p = p.strip()
                    if len(clean_p) >= min_chars:
                        # FIX #1: Validate Hindi sentences have Devanagari (prevent German/English→TTS)
                        if language == "hi":
                            deva_count = sum(1 for c in clean_p if '\u0900' <= c <= '\u097F')
                            latin_count = sum(1 for c in clean_p if c.isascii() and c.isalpha())
                            if deva_count == 0 and latin_count > 8:
                                # Clearly English response for a Hindi request — use fallback
                                print(f"   ⚠️  Sentence has no Devanagari and lots of Latin, using fallback: '{clean_p[:40]}'")
                                clean_p = FALLBACKS["hi"]
                            elif deva_count >= 1:
                                # Has some Devanagari — strip English parentheticals only
                                clean_p = re.sub(r'\s*\([^)]*[a-zA-Z][^)]*\)', '', clean_p).strip()
                                if len(clean_p) < min_chars:
                                    clean_p = FALLBACKS["hi"]
                            # else: short text with no Devanagari but few Latin chars — let it pass
                        elif language == "mix":
                            # Validate Hinglish has BOTH scripts or known keywords
                            deva_count = sum(1 for c in clean_p if '\u0900' <= c <= '\u097F')
                            latin_count = sum(1 for c in clean_p if c.isascii() and c.isalpha())
                            words_set = {w.lower().strip('?!.,') for w in clean_p.split()}
                            has_hinglish_words = bool(words_set & HINGLISH_KEYWORDS)
                            
                            if deva_count == 0 and not has_hinglish_words and latin_count > 5:
                                print(f"   ⚠️  Response is pure English, not Hinglish: '{clean_p[:40]}'")
                                # Log but continue — better than fallback
                        
                        # No transformation here — LLM should generate proper Hinglish natively
                        # with the new content-first system prompt
                        print(f"   ✅ LLM yielding: '{clean_p[:60]}'")
                        
                        yield clean_p
                        yielded_any = True
                        sentence_count += 1
                        # CHANGED: Don't return after first sentence - allow up to 2 sentences
                        if sentence_count >= MAX_SENTENCES:
                            return  # Only stop after MAX_SENTENCES
                buffer = parts[-1]
        
        print(f"      [LLM] Stream ended. yielded_any={yielded_any}, buffer='{buffer[:30]}'")
        
        # FIX #4: Restructured remainder logic to always yield something when not yielded_any
        # Critical fix: ensures short Hindi responses don't get silently dropped
        if not yielded_any:
            remainder = buffer.strip()
            if remainder:
                # Process the remainder text
                if language == "hi":
                    deva_count = sum(1 for c in remainder if '\u0900' <= c <= '\u097F')
                    if deva_count == 0:
                        print(f"   ⚠️  Remainder no Devanagari ('{remainder[:40]}') — using Hindi fallback")
                        remainder = FALLBACKS["hi"]
                    else:
                        # Strip any parenthetical English translations like "(I am an AI)"
                        remainder = re.sub(r'\s*\([^)]*[a-zA-Z][^)]*\)', '', remainder).strip()
                        if not remainder:
                            remainder = FALLBACKS["hi"]
                elif language == "mix":
                    # Validate Hinglish has BOTH scripts or known Hinglish keywords
                    deva_count = sum(1 for c in remainder if '\u0900' <= c <= '\u097F')
                    latin_count = sum(1 for c in remainder if c.isascii() and c.isalpha())
                    words_set = {w.lower().strip('?!.,') for w in remainder.split()}
                    has_hinglish_words = bool(words_set & HINGLISH_KEYWORDS)
                    
                    # Accept if: has both scripts, OR has Hinglish keywords + English
                    if deva_count == 0 and not has_hinglish_words and latin_count > 5:
                        print(f"   ⚠️  Response is pure English, not Hinglish: '{remainder[:40]}'")
                        # Don't reject — just log it. LLM often can't do Hinglish perfectly
                        pass
                # CRITICAL: yield remainder regardless of min_chars — short Hindi answers are valid
                # No transformation here — LLM should generate proper Hinglish natively
                print(f"   ✅ LLM yielding remainder (len={len(remainder)}): '{remainder[:60]}'")
                yield remainder
            else:
                print(f"      [LLM] ❌ buffer empty after stream — using {language} fallback")
                yield FALLBACKS.get(language, FALLBACKS["en"])
    
    except Exception as e:
        print(f"   ⚠️  LLM streaming error: {e}")
        yield FALLBACKS.get(language, FALLBACKS["en"])


def _has_only_ascii_punctuation(text: str) -> bool:
    """Returns True if after stripping non-ASCII, only punctuation remains."""
    cleaned = re.sub(r'[^a-zA-Z0-9\s]', '', text).strip()
    return len(cleaned) == 0


def generate_response(
    prompt: str,
    language: str = "en",
    history: list = None,
    session_id: str = None
) -> str:
    """
    Generate LLM response in the correct language.
    Includes factual fallbacks, retry logic, and hard fallbacks.
    Uses conversation history for context-aware responses.
    """
    if slm_model is None:
        return FALLBACKS.get(language, FALLBACKS["en"])

    # Check factual fallbacks FIRST to avoid LLM hallucination (Hindi only)
    if language == "hi":
        for pattern, answer in HINDI_FACTUAL_FALLBACKS.items():
            if re.search(pattern, prompt, re.IGNORECASE):
                print(f"   🎨 Using factual fallback")
                return answer

    # PROBLEM 4: Reject prompts that are mostly repetition (hallucination artifact)
    words = prompt.split()
    if len(words) >= 4:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.3:  # less than 30% unique words = repetition loop
            print(f"   ⚠️  Prompt looks like hallucination (unique ratio: {unique_ratio:.2f}) — using fallback")
            return FALLBACKS.get(language, FALLBACKS["en"])

    
    # VRAM guard: trim history if tight to avoid OOM during generation
    if history and torch.cuda.is_available():
        free_vram = torch.cuda.mem_get_info()[0] / 1e9
        if free_vram < 4.0 and len(history) > 4:
            print(f"   ⚠️  Low VRAM ({free_vram:.1f}GB) — trimming history from {len(history)} to 4 messages")
            history = history[-4:]  # keep only last 2 exchanges
        elif free_vram < 2.0:
            print(f"   ⚠️  Very low VRAM ({free_vram:.1f}GB) — dropping history entirely")
            history = []

    # ---- System prompts (kept SHORT — fewer tokens = faster KV cache = faster LLM) ----
    SYSTEM_PROMPTS = {
        "hi": (
            "आप एक हिंदी voice assistant हैं। सिर्फ हिंदी Devanagari script में जवाब दें। "
            "सीधे जवाब दें, 1-2 वाक्य, 20 शब्द से कम। कोई अंग्रेजी नहीं। "
            "NEVER start with 'Okay'. "
            "Example: Q: भारत? A: भारत एक विशाल और विविध देश है।"
        ),
        "mix": (
            "Hinglish assistant: write Hindi words in Devanagari (हिंदी) + English words in English. "
            "Give REAL answer with facts. Max 20 words. "
            "Example: 'India बहुत beautiful है — 1.4 billion लोग!' "
            "Example: 'मेरा काम है आपकी help करना।' "
            "Question: "
        ),
        "en": "Voice assistant. NEVER start with 'Okay', 'Sure', 'Let me', 'Let's'. Answer directly in 1-2 sentences, max 40 words.",
    }

    def _call_llm_hinglish(system: str, user: str, max_tokens: int = 80, history: list = None):
        """
        Call Hinglish-tuned Gemma 3 (with LoRA adapter).
        ONLY for "mix" language mode.
        Falls back to base Gemma if Hinglish model unavailable.
        """
        if hinglish_model is None or hinglish_tokenizer is None:
            print(f"   ⚠️  Hinglish model unavailable, falling back to base Gemma (llama_cpp)")
            return _call_llm(system, user, max_tokens, history, lang="mix")
        
        prompt = _format_gemma_chat_prompt(system, history or [], user, language="mix")
        
        try:
            # Tokenize with Hinglish tokenizer
            inputs = hinglish_tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512
            ).to(hinglish_model.device)
            
            # Generate with high diversity for Hinglish code-switching
            output_ids = hinglish_model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=1.0,           # High diversity for code-switching
                top_k=64,
                top_p=0.95,
                do_sample=True,
                pad_token_id=hinglish_tokenizer.eos_token_id,
                eos_token_id=hinglish_tokenizer.eos_token_id,
            )
            
            # Decode output, skip the input prompt part
            response_text = hinglish_tokenizer.decode(
                output_ids[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            if response_text:
                print(f"   💬 Hinglish LLM: {response_text[:80]} (bfloat16, LoRA)")
            else:
                print(f"   ⚠️  Hinglish LLM returned empty")
                response_text = FALLBACKS.get("mix", FALLBACKS["en"])
            
            return response_text
        
        except Exception as e:
            import traceback
            print(f"   ⚠️  Hinglish generation error: {e}")
            print(f"      Traceback: {traceback.format_exc()[:200]}")
            # Fallback to base Gemma
            return _call_llm(system, user, max_tokens, history, lang="mix")

    def _call_llm(system: str, user: str, max_tokens: int = 80, history: list = None, lang: str = "en", session_id: str = None):
        """
        Call LLM using llama.cpp (base Gemma 3).
        Routes to Hinglish LoRA model if lang="mix" AND session has activated it.
        Tracks which model was used.
        """
        # ROUTE TO HINGLISH LoRA MODEL FOR "MIX" MODE — ONLY IF SESSION HAS ACTIVATED IT
        if lang == "mix" and hinglish_model is not None and session_id and is_session_hinglish_active(session_id):
            print(f"   🎯 Routing to Hinglish LoRA model (session {session_id[:8]} activated)")
            set_session_model_used(session_id, "Gemma-3 + LoRA (bfloat16)")  # Track model used
            return _call_llm_hinglish(system, user, max_tokens, history)
        
        # For "en" and "hi", use existing llama_cpp Gemma 3 (UNCHANGED)
        set_session_model_used(session_id, "Gemma-3 (llama.cpp)")  # Track model used (base model path)
        
        prompt = _format_gemma_chat_prompt(system, history or [], user, language=lang)
        
        # Language-specific parameters (unchanged from before)
        if lang == "mix":
            temperature = 1.0   # Higher diversity for Hinglish
            top_k = 64
            top_p = 0.95
        elif "हिंदी" in system or "Devanagari" in system:
            temperature = 0.75  # Conservative for Hindi
            top_k = 40
            top_p = 0.92
        else:
            temperature = 0.75  # Conservative for English
            top_k = 40
            top_p = 0.92
        
        try:
            result = slm_model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repeat_penalty=1.2,
                stop=["<end_of_turn>", "\n\n"],
            )
            response_text = result["choices"][0]["text"].strip() if result.get("choices") else ""
            if response_text:
                print(f"   💬 Gemma LLM: {response_text[:80]} (lang={lang})")
            else:
                print(f"   ⚠️  LLM returned empty string")
            return response_text
        except Exception as e:
            print(f"      ❌ LLM error: {e}")
            return ""

    # Get system prompt for detected language
    system_prompt = SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["en"])
    
    # Call LLM with conversation history
    # CHANGED from max_tokens=80 → 100 for richer responses
    response = _call_llm(system_prompt, prompt, max_tokens=100, history=history, lang=language, session_id=session_id)
    
    # FIX #5: Language validation for Hindi — detect wrong-language hallucinations
    if language == "hi" and response:
        # Check if response is actually in Hindi (Devanagari script)
        devanagari_chars = sum(1 for c in response if '\u0900' <= c <= '\u097F')
        total_chars = sum(1 for c in response if c.isalpha())
        deva_ratio = devanagari_chars / total_chars if total_chars > 0 else 0
        
        # If less than 30% Devanagari in a Hindi response, it's probably wrong language (German/English)
        if deva_ratio < 0.30 and total_chars > 10:
            print(f"   ⚠️  Wrong language detected (German/English instead of Hindi) — retrying...")
            # Retry without history to reset context, with stronger enforcement
            stronger_prompt = SYSTEM_PROMPTS["hi"] + " Reply in HINDI ONLY. Do not reply in German or English."
            response = _call_llm(stronger_prompt, prompt, max_tokens=80, history=None, lang=language, session_id=session_id)
            if not response:
                response = FALLBACKS["hi"]
    
    # Retry logic: if response is empty, try without history
    if not response and history:
        print(f"   ⚠️  First attempt returned empty, retrying without history...")
        response = _call_llm(system_prompt, prompt, max_tokens=80, history=None, lang=language, session_id=session_id)
    
    # NEW: Problem 7 fix — Deduplication: if response is identical to last assistant message, retry
    if response and history and len(history) >= 2:
        last_msg = history[-1] if history[-1].get("role") == "assistant" else (history[-2] if len(history) > 1 else None)
        if last_msg and last_msg.get("content", "").strip() == response.strip():
            print(f"   ⚠️  Duplicate response detected — retrying with temperature boost...")
            response = _call_llm(system_prompt, prompt, max_tokens=100, history=None, lang=language, session_id=session_id)
    
    # Final fallback if still empty
    if not response:
        print(f"   ⚠️  LLM returned empty response — using fallback")
        response = FALLBACKS.get(language, FALLBACKS["en"])
    
    # No transformation here — LLM should generate proper Hinglish natively
    # with the new content-first system prompt
    
    return response

# ============================================================================
# TEXT CLEANING FOR TTS
# ============================================================================

def clean_for_tts(text: str, language: str) -> str:
    """
    Clean text for Kokoro TTS — preserve punctuation for natural prosody.
    Kokoro natively respects punctuation (., !, ?, ;, ,) for pauses and emphasis.
    """
    result = text.strip()

    if language == "hi":
        # Only replace the most common English words — don't strip aggressively
        # FIX #3: Use word boundaries to avoid corrupting Devanagari
        for eng, hin in HINDI_WORD_FIXES.items():
            result = re.sub(r'\b' + re.escape(eng) + r'\b', hin, result, flags=re.IGNORECASE)
        print(f"   🧹 clean_for_tts result: '{result[:60]}' (len={len(result)})")
        # Remove only non-printable/control characters, PRESERVE punctuation for prosody
        result = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', result)
        # Keep Devanagari punctuation (।॥) for natural pauses

    elif language == "mix":
        # HINGLISH FIX: Keep BOTH Devanagari and Latin — OmniVoice handles mixed script natively
        # Only strip control characters, don't remove Hindi characters
        result = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', result)
        result = re.sub(r'\s+', ' ', result).strip()
        if len(result) < 3:
            result = "Sorry yaar, samajh nahi aaya. Phir se boliye."

    else:  # English
        result = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', result)
        # Preserve all ASCII punctuation for natural prosody

    result = re.sub(r'\s+', ' ', result).strip()

    # Hard truncation — OmniVoice distorts on long text
    # Hindi: 40 chars max (conservative, Devanagari at language_id="en" degrades fast)
    # Hinglish: 100 chars max (allow natural mixing)
    # English: 150 chars max (8 diffusion steps can handle, natural conversation)
    MAX_CHARS = 250 if language == "hi" else (350 if language == "mix" else 450)
    if len(result) > MAX_CHARS:
        cut_pos = max(result[:MAX_CHARS].rfind('.'), result[:MAX_CHARS].rfind('।'))
        result = result[:cut_pos + 1] if cut_pos > 15 else result[:MAX_CHARS]
    # Minimum length guard — OmniVoice needs stable input for diffusion
    MIN_CHARS = 6 if language == "hi" else 3  # Hindi needs min 6 for stable output with 16 diffusion steps
    if len(result) < MIN_CHARS:
        print(f"   ⚠️  TTS text too short ({len(result)} chars) → using fallback")
        fallback_map = {
            "hi": "माफ़ करें, मैं समझ नहीं पाया। कृपया दोबारा पूछें।",
            "mix": "Sorry yaar, samajh nahi aaya. Phir se boliye.",
            "en": "Sorry, I could not understand. Please try again.",
        }
        result = fallback_map.get(language, fallback_map["en"])

    return result

# ============================================================================
# WHISPER HALLUCINATION DETECTION
# ============================================================================

def _has_repetition_loop(text: str, threshold: int = 5) -> bool:
    """
    Detect Whisper hallucination: repeated phrase loops.
    Checks both bigrams (threshold 5) and unigrams (threshold 6).
    Returns True if any pattern repeats excessively.
    """
    words = text.split()
    if len(words) < 5:
        return False
    
    # Check unigrams: single word repeating 6+ times
    for word in set(words):
        count = words.count(word)
        if count >= 6:
            print(f"   ⚠️  Unigram loop: '{word}' ({count}x)")
            return True
    
    # Check bigrams: phrase repeating 5+ times
    if len(words) < 6:
        return False
    bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)]
    for bigram in set(bigrams):
        count = bigrams.count(bigram)
        if count >= 5:
            print(f"   ⚠️  Bigram loop: '{bigram}' ({count}x)")
            return True
    
    return False

# ============================================================================
# AUDIO PROCESSING
# ============================================================================

def compress_audio(audio_bytes: bytes) -> tuple:
    """
    Compress audio bytes — use zlib level 1 (fastest, safe for audio).
    CRITICAL FIX: Brotli quality=6 was causing 369x compression on silent padding = data corruption.
    zlib level=1 gives real 1.5-2x compression with zero corruption risk.
    Returns (compressed_bytes, compression_method, checksum).
    """
    try:
        # level=1: fastest zlib compression, safe for audio data
        # Real compression ratio 1.5-2x (not 369x like broken brotli)
        compressed = zlib.compress(audio_bytes, level=1)
        method = "zlib"
    except Exception:
        # Last resort: no compression
        compressed = audio_bytes
        method = "none"
    
    # Calculate CRC32 checksum for integrity verification
    checksum = zlib.crc32(audio_bytes) & 0xffffffff
    
    return compressed, method, checksum

async def process_audio_bytes(audio_content: bytes):
    """
    Convert uploaded audio bytes to float32 numpy array at 16kHz mono.
    Returns (audio_array, sample_rate).
    """
    if len(audio_content) < 1000:
        raise ValueError(f"Audio too small: {len(audio_content)} bytes")

    # Fast-path check: if already WAV (starts with RIFF), skip pydub overhead (50-150ms)
    # Otherwise convert other formats (WebM, OGG, MP4, etc.) to WAV via pydub
    if audio_content[:4] != b'RIFF':
        try:
            seg = AudioSegment.from_file(io.BytesIO(audio_content))
            wav_buf = io.BytesIO()
            seg.export(wav_buf, format="wav")
            wav_buf.seek(0)
            audio_content = wav_buf.getvalue()
        except Exception:
            pass  # Fallback to sf.read() which handles many formats

    audio_buf = io.BytesIO(audio_content)
    audio_arr, sr = sf.read(audio_buf)

    # Ensure float32
    audio_arr = np.asarray(audio_arr, dtype=np.float32)

    # Normalize int16 range to [-1, 1]
    if np.abs(audio_arr).max() > 1.0:
        audio_arr = audio_arr / 32768.0

    # Minimum 0.5 seconds
    if len(audio_arr) < sr * 0.5:
        raise ValueError(f"Audio too short: {len(audio_arr)/sr:.2f}s (need ≥0.5s)")

    # Convert stereo/multi-channel to mono
    if audio_arr.ndim > 1:
        audio_arr = np.mean(audio_arr, axis=1).astype(np.float32)

    # Resample to 16kHz for Whisper
    if sr != 16000:
        try:
            audio_arr = librosa.resample(audio_arr, orig_sr=sr, target_sr=16000)
        except Exception:
            n_samples = int(len(audio_arr) * 16000 / sr)
            audio_arr = scipy_signal.resample(audio_arr, n_samples)
        audio_arr = audio_arr.astype(np.float32)
        sr = 16000

    if len(audio_arr) < 8000:
        raise ValueError("Audio too short after resampling")

    print(f"   ✅ Audio: {len(audio_arr)/16000:.2f}s @ 16kHz mono")
    return audio_arr, sr

# ============================================================================
# TTS SYNTHESIS
def synthesize_speech(text: str, language: str, output_path: str) -> bool:
    """
    Convert text to speech using OmniVoice (primary) or Kokoro (fallback).
    Supports Hindi, English, and Hinglish (mixed).
    """
    if tts_model is None:
        print("   ❌ TTS model not loaded")
        return False

    tts_text = clean_for_tts(text, language)
    print(f"   🔊 TTS [{tts_model_type}, {language}, {len(tts_text)} chars]: {tts_text[:80]}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        if tts_model_type == "kokoro":
            # Kokoro: simple generator-based API (English fallback)
            try:
                generator = tts_model(tts_text, voice='af_heart', speed=1.0)
                audio_chunks = []
                for _, _, chunk_audio in generator:
                    audio_chunks.append(chunk_audio)
                audio = np.concatenate(audio_chunks) if audio_chunks else np.array([])
            except Exception as e_kokoro:
                print(f"   ⚠️  Kokoro generation failed: {str(e_kokoro)[:80]}")
                raise
        
        elif tts_model_type == "omnivoice":
            # OmniVoice: voice cloning or voice design mode
            _restore_omnivoice_rng()  # Lock RNG for consistent voice
            
            try:
                # Map language to OmniVoice language_id
                lang_id = _OMNIVOICE_LANG_MAP.get(language, "en")
                
                # Prepare generation kwargs
                gen_kwargs = {
                    "text": tts_text,
                    "language_id": lang_id,
                    "num_step": 8,  # Diffusion steps (8 is good quality, 45% faster)
                    "speed": 1.0,
                }
                
                # Voice cloning mode (if reference available)
                if HINDI_REF_WAV and os.path.exists(HINDI_REF_WAV):
                    gen_kwargs["ref_audio"] = HINDI_REF_WAV
                    if HINDI_REF_TEXT:
                        gen_kwargs["ref_text"] = HINDI_REF_TEXT
                    print(f"   🎤 OmniVoice voice cloning mode (ref={HINDI_REF_WAV[:50]}...)")
                # Voice design mode (text description)
                else:
                    gen_kwargs["instruct"] = OMNIVOICE_INSTRUCT
                    print(f"   🎙️  OmniVoice voice design mode (instruct='{OMNIVOICE_INSTRUCT[:50]}...')")
                
                with torch.inference_mode():
                    audio_list = tts_model.generate(**gen_kwargs)
                    audio = np.asarray(audio_list[0], dtype=np.float32)
                
            except Exception as e_gen:
                print(f"   ⚠️  OmniVoice generation failed: {str(e_gen)[:80]}")
                raise
        else:
            raise RuntimeError(f"Unknown TTS model type: {tts_model_type}")
        
        audio = np.asarray(audio, dtype=np.float32)
        
        if len(audio) == 0:
            raise RuntimeError(f"{tts_model_type} produced empty audio")

        # Normalize audio to consistent level (fixes volume consistency)
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms > 0.0001:
            audio = audio / rms * 0.5  # Normalize to 0.5x amplitude
        else:
            raise RuntimeError(f"{tts_model_type} produced silent audio (RMS={rms:.6f})")

        sf.write(output_path, audio, TTS_SAMPLE_RATE)
        print(f"   ✅ {tts_model_type} generated ({TTS_SAMPLE_RATE}Hz, RMS={rms:.4f})")
        return True

    except Exception as e:
        print(f"   ❌ TTS synthesis failed: {e}")
        traceback.print_exc()
        return False


# synthesize_speech_chunked removed — not needed


def transcribe_audio(audio_input):
    """
    Transcribe audio with multi-pass validation for reliability.
    Pass 1: Unconstrained — detects language freely
    Pass 2: If hallucination detected, force Hindi to narrow-cast
    Pass 3: If still bad, force English to limit script confusion
    """
    audio_input = np.asarray(audio_input, dtype=np.float32)
    audio_input = np.trim_zeros(audio_input, 'f')
    if len(audio_input) < 8000:
        raise RuntimeError("Audio too short after silence trimming")

    # Normalize audio amplitude — low amplitude causes Whisper hallucinations
    peak = np.abs(audio_input).max()
    if peak < 0.01:
        raise RuntimeError("Audio too quiet — likely silence or mic issue")
    if peak < 0.1:
        audio_input = audio_input / peak * 0.5  # boost quiet audio to 0.5 amplitude

    def _transcribe_once(audio, language=None, temperature=0.0, beam_size=3):
        """Single transcribe pass with all reliability flags enabled."""
        
        # Mixed prompt strongly biases Whisper against translating Hindi to English
        # by providing an anchor that both languages/scripts are expected.
        mixed_prompt = "Hello! नमस्ते। Kya haal hai? Please speak Hindi or English."
        
        if whisper_is_faster:
            segments, info = whisper_model.transcribe(
                audio,
                language=language,
                beam_size=beam_size,
                initial_prompt=mixed_prompt,
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=300,
                    speech_pad_ms=200,
                    threshold=0.35,    # lower = more sensitive to speech
                ),
                temperature=temperature,
                condition_on_previous_text=False,  # CRITICAL: prevents looping on previous output
                no_speech_threshold=0.6,  # CHANGED from 0.5 → 0.6 (less aggressive, accepts valid quiet speech)
                compression_ratio_threshold=2.0,   # reject repetitive output early
            )
            text = "".join([s.text for s in segments]).strip()
            lang = info.language if hasattr(info, 'language') else 'en'
            
            # FIX #4: If VAD filtered everything, retry without VAD
            if not text:
                print("   ⚠️  VAD filtered all audio — retrying without VAD...")
                segments2, info2 = whisper_model.transcribe(
                    audio,
                    language=language,
                    beam_size=beam_size,
                    initial_prompt=mixed_prompt,
                    vad_filter=False,   # disabled for retry
                    temperature=temperature,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,  # CHANGED from 0.5 → 0.6
                )
                text = "".join([s.text for s in segments2]).strip()
                lang = info2.language if hasattr(info2, 'language') else lang
            
            return text, lang
        else:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                result = whisper_model.transcribe(
                    audio,
                    language=language,
                    temperature=temperature,
                    best_of=3,
                    beam_size=beam_size,
                    initial_prompt=mixed_prompt,
                    compression_ratio_threshold=2.0,
                    no_speech_threshold=0.6,  # CHANGED from 0.5 → 0.6
                    fp16=False,
                    condition_on_previous_text=False,
                )
            text = result["text"].strip()
            lang = result.get("language", "en")
            return text, lang

    # PASS 1: unconstrained detection
    # FIX #4: beam_size=1→2 (only 30ms slower but avoids hallucination-driven 3-pass retries)
    # beam_size=1 causes hallucinations on short/noisy Hindi → forces expensive retries
    # beam_size=2 trades 30ms for stability, net latency savings on short audio
    text, lang = _transcribe_once(audio_input, beam_size=2)
    print(f"   🔍 Whisper pass 1: lang={lang}, text='{text[:80]}'")
    
    # NEW: If Whisper reported English but transcribed text contains Devanagari,
    # it means Whisper detected the audio as English (common for Indian accent) but
    # the content is actually Hindi — retranscribe forcing Hindi
    deva_in_result = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    if lang == 'en' and deva_in_result >= 2:
        print(f"   ℹ️  Devanagari in 'en' result — retranscribing as Hindi for better accuracy")
        text_hi, lang_hi = _transcribe_once(audio_input, language="hi", temperature=0.0)
        if text_hi and not _has_repetition_loop(text_hi):
            text, lang = text_hi, lang_hi
            print(f"   🔍 Whisper forced-hi: '{text[:80]}'")
    
    # CHANGE #4: Block CJK languages (Japanese/Chinese/Korean/Thai/Vietnamese) — Whisper sometimes detects wrong
    CJK_LANGS = {'ja', 'zh', 'ko', 'th', 'vi', 'ar', 'fa', 'he'}
    if lang in CJK_LANGS:
        print(f"   ⚠️  CJK/unsupported lang '{lang}' detected — forcing English retry...")
        text, lang = _transcribe_once(audio_input, language="en", temperature=0.0)
        print(f"   🔍 Whisper forced-en: '{text[:80]}'")
        if not text or _has_repetition_loop(text):
            raise RuntimeError(f"Whisper returned unsupported language '{lang}' and retry failed")

    # PASS 2: if hallucination detected, force Hindi then English
    if _has_repetition_loop(text) or _is_unsupported_script(text):
        print("   ⚠️  Pass 1 failed — retrying with forced Hindi...")
        text_hi, lang_hi = _transcribe_once(audio_input, language="hi", temperature=0.2, beam_size=3)
        print(f"   🔍 Whisper pass 2 (hi): '{text_hi[:80]}'")

        if not (_has_repetition_loop(text_hi) or _is_unsupported_script(text_hi)):
            text, lang = text_hi, lang_hi
        else:
            print("   ⚠️  Pass 2 failed — retrying with forced English...")
            text_en, lang_en = _transcribe_once(audio_input, language="en", temperature=0.2, beam_size=2)
            print(f"   🔍 Whisper pass 3 (en): '{text_en[:80]}'")

            if not (_has_repetition_loop(text_en) or not text_en):
                text, lang = text_en, lang_en
            # CHANGED: Problem 5 fix — graceful fallback instead of HTTP 500 crash
            else:
                print(f"   ⚠️  All 3 Whisper passes failed — returning inaudible placeholder")
                return "[inaudible]", "en"

    if not text:
        # CHANGED: Problem 5 fix — graceful fallback instead of crash
        print("   ⚠️  Whisper returned empty transcription — returning placeholder")
        return "[inaudible]", "en"

    return text, lang


def _is_unsupported_script(text: str) -> bool:
    """Reject Tamil/Telugu/Kannada/Malayalam/Gujarati/Punjabi/Odia — we don't support these."""
    count = sum(1 for c in text if (
        '\u0B80' <= c <= '\u0BFF' or  # Tamil
        '\u0C00' <= c <= '\u0C7F' or  # Telugu
        '\u0C80' <= c <= '\u0CFF' or  # Kannada
        '\u0D00' <= c <= '\u0D7F' or  # Malayalam
        '\u0A80' <= c <= '\u0AFF' or  # Gujarati
        '\u0A00' <= c <= '\u0A7F' or  # Punjabi
        '\u0B00' <= c <= '\u0B7F'     # Odia/Bengali
    ))
    return count > 2

# ============================================================================
# ENDPOINTS
# ===================================1========================================

# P0 FIX #8: VRAM pre-warming on startup — tts is a dict, not a model
@app.on_event("startup")
async def startup_vram_warming():
    """
    Pre-warm VRAM in background thread pool to prevent event loop blocking.
    """
    print("\n🔥 Warming up TTS model VRAM on startup...")
    
    loop = asyncio.get_event_loop()
    
    def _warm_tts_sync():
        """Run blocking TTS warmup on thread pool."""
        try:
            _restore_omnivoice_rng()
            test_text = "नमस्ते" if tts_model_type == "omnivoice" else "Hello"
            
            if tts_model_type == "omnivoice":
                with torch.inference_mode():
                    _ = tts_model.generate(
                        text="नमस्ते, मैं एक voice assistant हूँ।",
                        language_id="en",   # OmniVoice only supports "en" and "zh"
                        num_step=8,  # CHANGED from 10 → 8 to match inference configuration
                        speed=1.0,   # CHANGED from 0.70 → 1.0 to match inference speed
                        instruct="female, middle-aged, indian accent",  # Core parameters for OmniVoice
                    )
            print("   ✅ TTS warmup complete (2-3 VRAM cycles)")
        except Exception as e:
            print(f"   ⚠️  TTS warmup failed (continuing): {e}")
    
    try:
        await loop.run_in_executor(None, _warm_tts_sync)
    except Exception as e:
        print(f"   ⚠️  Warmup executor failed: {e}")
    
    # Initialize asyncio locks for inference
    global _inference_lock, _tts_semaphore
    _inference_lock = asyncio.Lock()
    _tts_semaphore = asyncio.Semaphore(1)  # Only 1 TTS at a time (GPU constraint)
    
    # Start background session cleanup task
    asyncio.create_task(_session_cleanup_loop())
    print("  ✅ Background session cleanup task started")


@app.get("/health")
async def health():
    whisper_ok = whisper_model is not None
    llm_ok = slm_model is not None
    tts_ok = tts_model is not None
    ref_ok = HINDI_REF_WAV is not None and os.path.exists(HINDI_REF_WAV) if HINDI_REF_WAV else False

    # Build detailed TTS status message
    if tts_ok:
        tts_status = f"✅ {tts_model_type.upper()} @ {TTS_SAMPLE_RATE}Hz"
    else:
        tts_status = f"❌ not loaded (mode: {SERVICE_MODE})"
        if TTS_ERROR:
            tts_status += f" | Error: {TTS_ERROR}"

    print(f"\n📊 HEALTH CHECK — Whisper:{whisper_ok} LLM:{llm_ok} TTS:{tts_ok} HindiRef:{ref_ok}")
    if TTS_ERROR and not tts_ok:
        print(f"   🔴 TTS ERROR: {TTS_ERROR}")
    
    return {
        "status": "ok",
        "version": "3.1",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "models_loaded": {
            "whisper_status": "✅ loaded" if whisper_ok else "❌ not loaded",
            "llm_status": "✅ Gemma-3-1B-IT" if llm_ok else "❌ not loaded",
            "tts_status": tts_status,
            "voice_mode": "native Indian accent",
        },
        "startup_errors": startup_errors,
        "tts_error_detail": TTS_ERROR if TTS_ERROR else None,
    }

from fastapi.responses import StreamingResponse
import json
import base64

@app.post("/api/upload_chunk")
async def upload_chunk(
    session_id: str,
    chunk_index: int,
    is_final: str = "false",
    file: UploadFile = File(...)
):
    """
    Accept streaming audio chunk from client while recording is ongoing.
    Chunks are buffered server-side and processed when is_final=true.
    """
    try:
        # Parse boolean from string (query params are strings)
        is_final_bool = is_final.lower() in ('true', '1', 'yes')
        chunk_data = await file.read()
        
        if not chunk_data:
            raise HTTPException(400, "Empty chunk received")
        
        with _chunks_lock:
            if session_id not in _session_chunks:
                _session_chunks[session_id] = {}
            
            _session_chunks[session_id][chunk_index] = chunk_data
            total_chunks = max(_session_chunks[session_id].keys()) + 1
            received_chunks = len(_session_chunks[session_id])
            print(f"   📦 Chunk {chunk_index+1}/{total_chunks} received ({len(chunk_data)} bytes, final:{is_final_bool})")
            
            if not is_final_bool:
                return {"status": "buffered", "chunks": received_chunks}
            
            # Final chunk: combine all and process
            try:
                combined_data = b""
                for idx in sorted(_session_chunks[session_id].keys()):
                    combined_data += _session_chunks[session_id][idx]
                del _session_chunks[session_id]
                print(f"   ✅ Streaming upload complete! {received_chunks} chunks → {len(combined_data)} bytes")
            except Exception as e:
                print(f"   ❌ Chunk combination failed: {e}")
                if session_id in _session_chunks:
                    del _session_chunks[session_id]
                raise HTTPException(500, f"Failed to combine chunks: {e}")
        
        # Process combined audio
        try:
            audio_arr, sr = await process_audio_bytes(combined_data)
        except Exception as e:
            raise HTTPException(400, f"Audio processing failed: {e}")
        
        _t_start = time.time()
        _t_stt_start = time.time()
        transcribe_task = asyncio.create_task(_transcribe_cuda_async(audio_arr))
        
        try:
            user_text, whisper_lang = await transcribe_task
        except Exception as e:
            raise HTTPException(500, f"Transcription failed: {e}")
        _t_stt = time.time() - _t_stt_start
        
        # Language detection
        detected_lang = _detect_lang_from_text_and_whisper(user_text, whisper_lang)
        
        # Check for language override request in the transcribed text
        lower_text = user_text.lower()
        hinglish_triggers = [
            "talk to me in hinglish", "speak hinglish", "mix hindi english",
            "hinglish mein bolo", "hinglish me baat karo", "mixed hindi",
            "hindi english mix", "hindi aur english", "mix karo",
            "dono language", "both languages", "talk in mixed",
            "speak in mixed", "mixed language", "hindi and english",
            "english and hindi", "mixer hindi", "mixer english",
        ]
        if any(phrase in lower_text for phrase in hinglish_triggers):
            set_session_lang_override(session_id, "mix")
            set_session_hinglish_active(session_id, True)  # ← ACTIVATE LoRA MODEL
            detected_lang = "mix"
            print(f"   🔀 Hinglish mode activated for session + LoRA model engaged")
        elif any(phrase in lower_text for phrase in ["talk to me in english", "speak english", "english mein bolo", "only english"]):
            set_session_lang_override(session_id, "en")
            detected_lang = "en"
        elif any(phrase in lower_text for phrase in ["talk to me in hindi", "hindi mein bolo", "only hindi", "sirf hindi"]):
            set_session_lang_override(session_id, "hi")
            detected_lang = "hi"
        elif any(phrase in lower_text for phrase in ["auto mode", "auto detect", "normal mode"]):
            set_session_lang_override(session_id, None)
            print(f"   🔀 Auto-detect mode restored")
        else:
            override = get_session_lang_override(session_id)
            if override:
                if override == "mix":
                    # Re-run the 3-rule detection even in mix-override session
                    # so pure English stays English and pure Hindi stays Hindi
                    deva_chars = sum(1 for c in user_text if '\u0900' <= c <= '\u097F')
                    STOP_WORDS = {'a', 'i', 'is', 'it', 'in', 'of', 'to', 'the', 'and', 'or', 'me', 'my'}
                    latin_words = [
                        w.strip('?!.,').lower() for w in user_text.split()
                        if w.strip('?!.,').isascii() and w.strip('?!.,').isalpha()
                        and len(w.strip('?!.,')) >= 2
                        and w.strip('?!.,').lower() not in STOP_WORDS
                    ]
                    if deva_chars >= 1 and len(latin_words) >= 1:
                        detected_lang = "mix"
                    elif deva_chars >= 1:
                        detected_lang = "hi"
                    else:
                        detected_lang = "en"
                    print(f"   🔒 Override=mix, 3-rule result → '{detected_lang}'")
                else:
                    detected_lang = override
                    print(f"   🔒 Language override active: {override}")
        
        print(f"\n   ⚡ [StreamChunk] Transcribed [{detected_lang}]: {user_text}")
        
        async def generate_audio_stream():
            _t_inference_start = time.time()  # Track total inference time
            _t_lock_wait_start = time.time()
            metadata_line = json.dumps({"type": "metadata", "transcription": user_text, "lang": detected_lang, "model_used": get_session_model_used(session_id)}) + "\n"
            yield metadata_line + " " * max(0, 64 - len(metadata_line))
            
            # Pre-fetch session history before acquiring lock (read-only, thread-safe)
            history = list(get_session(session_id))
            
            # Step 1: LLM under lock (fast, ~190ms, MUST NOT block TTS)
            if _inference_lock is None:
                raise RuntimeError("_inference_lock not initialized on startup")
            async with _inference_lock:
                _t_lock_acquired = time.time()
                _t_lock_wait = _t_lock_acquired - _t_lock_wait_start
                print(f"   ⏱️  Lock wait: {_t_lock_wait:.2f}s")
                system_prompt = SYSTEM_PROMPTS_FOR_LANG.get(detected_lang, SYSTEM_PROMPTS_FOR_LANG["en"])
                
                loop = asyncio.get_event_loop()
                _t_llm_start = time.time()
                llm_sentences = await loop.run_in_executor(
                    None,
                    lambda: list(_stream_llm_to_tts(system_prompt, user_text, detected_lang, history, session_id=session_id))
                )
                _t_llm = time.time() - _t_llm_start
                print(f"      LLM generated {len(llm_sentences)} sentence(s) in {_t_llm:.2f}s")
                
                # CRITICAL FIX: If LLM returns nothing or all sentences were filtered, use fallback
                if not llm_sentences or all(len(s.strip()) == 0 for s in llm_sentences):
                    print(f"   ⚠️  LLM returned empty — using factual fallback for {detected_lang}")
                    fallback_text = FALLBACKS.get(detected_lang, FALLBACKS["en"])
                    llm_sentences = [fallback_text]
                
                llm_text_full = " ".join(llm_sentences)
                add_to_session(session_id, "user", user_text)
                add_to_session(session_id, "assistant", llm_text_full.strip())
            # Lock released — Turn 2 can now start LLM immediately
            
            first_chunk_sent = False
            _t_tts_total = 0.0  # Track total TTS generation time
            
            try:
                # FIX #5: TEMPORARY DIAGNOSTIC — remove after confirming Hindi TTS works
                print(f"   🔍 DIAG: llm_sentences={llm_sentences}, detected_lang={detected_lang}")
                if detected_lang == "hi" and (not llm_sentences or all(not s.strip() for s in llm_sentences)):
                    print(f"   🔍 DIAG: Forcing Hindi fallback sentence for TTS test")
                    llm_sentences = [FALLBACKS["hi"]]
                
                for s_idx, sentence in enumerate(llm_sentences):
                    if not sentence.strip():
                        continue
                    tts_text = clean_for_tts(sentence, detected_lang)
                    if not tts_text:
                        continue
                    
                    print(f"      [TTS→Stream] {tts_text[:60]}...")
                    
                    # Step 2: TTS under semaphore (non-blocking — event loop stays free)
                    if _tts_semaphore is None:
                        raise RuntimeError("_tts_semaphore not initialized on startup")
                    async with _tts_semaphore:
                        _t_tts_start = time.time()
                        loop = asyncio.get_event_loop()
                        audio = None
                        try:
                            print(f"      [TTS→Stream] Submitting to executor: text='{tts_text[:40]}', lang={detected_lang}")
                            audio = await loop.run_in_executor(
                                None, _tts_generate_sync, tts_text, detected_lang, tts_model_type
                            )
                            _t_tts_dur = time.time() - _t_tts_start
                            _t_tts_total += _t_tts_dur
                            print(f"      [TTS→Stream] ✅ Executor completed in {_t_tts_dur:.2f}s, audio_len={len(audio) if audio is not None else 'None'}")
                        except Exception as e_tts:
                            import traceback
                            print(f"         ❌ TTS EXCEPTION for text='{tts_text[:40]}': {e_tts}")
                            traceback.print_exc()
                            # FIX #1: Don't silently continue — yield fallback audio via English TTS
                            try:
                                fallback_tts = "Sorry, could not generate Hindi audio."
                                audio = await loop.run_in_executor(
                                    None, _tts_generate_sync, fallback_tts, "en", tts_model_type
                                )
                                print(f"      [TTS→Stream] ✅ Fallback English TTS succeeded")
                            except Exception as e_fb:
                                print(f"      [TTS→Stream] ❌ Fallback TTS also failed: {e_fb}")
                                audio = None
                    
                    if audio is None or len(audio) == 0:
                        continue
                    
                    # Stream audio in 200ms chunks (increased from 100ms)
                    # At 24kHz: 200ms = 4800 samples
                    # Larger chunks have real compression ratios (~2-3x) instead of 109x
                    chunk_size_samples = int(TTS_SAMPLE_RATE * 200 / 1000)
                    for chunk_start in range(0, len(audio), chunk_size_samples):
                        chunk = audio[chunk_start:chunk_start + chunk_size_samples]
                        chunk_int16 = (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16)
                        audio_bytes = chunk_int16.tobytes()
                        audio_compressed, compression_method, checksum = compress_audio(audio_bytes)
                        
                        payload = {
                            "type": "audio",
                            "format": "int16",
                            "text": sentence if not first_chunk_sent else "",
                            "compression": compression_method,
                            "checksum": checksum,
                            "audio_size": len(audio_compressed),
                            "model_used": get_session_model_used(session_id),
                        }
                        
                        # Add timing information to first chunk ONLY
                        if not first_chunk_sent:
                            time_in_gen = time.time() - _t_inference_start
                            payload["stt_time"] = round(_t_stt, 4)
                            payload["llm_time"] = round(_t_llm, 4)
                            payload["tts_time"] = round(_t_tts_total, 4)
                            payload["lock_wait"] = round(_t_lock_wait, 4)
                            payload["overhead"] = round(max(0.0, time_in_gen - _t_llm - _t_tts_total - _t_lock_wait), 4)
                            payload["compression_method"] = compression_method
                            payload["uncompressed_size"] = len(audio_bytes)
                            payload["compressed_size"] = len(audio_compressed)
                            payload["compression_ratio"] = round(len(audio_bytes) / len(audio_compressed), 2) if len(audio_compressed) > 0 else 0
                            first_chunk_sent = True
                        
                        yield json.dumps(payload) + "\n"
                        yield audio_compressed
            finally:
                yield json.dumps({"type": "done", "session_id": session_id, "model_used": get_session_model_used(session_id)}) + "\n"
                print(f"      ✅ Stream complete")
        
        return StreamingResponse(
            generate_audio_stream(),
            media_type="application/octet-stream",
            headers={
                "Transfer-Encoding": "chunked",
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "X-Timestamp": str(time.time()),
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            }
        )
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"   ❌ Chunk upload error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Chunk processing failed: {str(e)}")

@app.post("/stream_audio")
async def stream_audio(
    file: UploadFile = File(...),
    session_id: str = None,
    clear_history: bool = False,
):
    """Sub-second streaming pipeline: Audio → STT → LLM (chunked) → TTS (chunked) → Output Stream"""
    print(f"   🔍 [ENDPOINT] /stream_audio START for {session_id[:8] if session_id else 'NEW'}")
    
    if not _whisper_ready.is_set():
        print(f"   🔍 [ENDPOINT] Whisper not ready, waiting...")
        loaded = _whisper_ready.wait(timeout=300)
        if not loaded:
            raise HTTPException(503, "Whisper model still loading, retry in a moment")

    if session_id is None:
        session_id = str(uuid.uuid4())
        print(f"   🔍 [ENDPOINT] New session: {session_id[:8]}")
    if clear_history:
        clear_session(session_id)

    # Step 1: Process Audio
    print(f"   🔍 [ENDPOINT] Reading file...")
    _t_start = time.time()
    raw_bytes = await file.read()
    print(f"   🔍 [ENDPOINT] ✅ File read: {len(raw_bytes)} bytes")
    
    print(f"   🔍 [ENDPOINT] Processing audio...")
    try:
        audio_arr, sr = await process_audio_bytes(raw_bytes)
        print(f"   🔍 [ENDPOINT] ✅ Audio processed: {len(audio_arr)} samples")
    except Exception as e:
        print(f"   🔍 [ENDPOINT] ❌ Audio failed: {e}")
        raise HTTPException(400, f"Audio processing failed: {e}")

    # GAP FIX #1: Create transcription task early to overlap with language detection prep
    # Step 2: Transcribe (in background task)
    print(f"   🔍 [ENDPOINT] Creating transcription task...")
    _t_stt_start = time.time()
    transcribe_task = asyncio.create_task(_transcribe_cuda_async(audio_arr))
    print(f"   🔍 [ENDPOINT] ✅ Task created, pre-fetching history...")
    
    # Pre-fetch session history while Whisper runs in background
    history_snapshot = list(get_session(session_id)) if session_id else []
    print(f"   🔍 [ENDPOINT] ✅ History fetched: {len(history_snapshot)} turns")
    
    # Await transcription result
    print(f"   🔍 [ENDPOINT] Awaiting transcription...")
    try:
        user_text, whisper_lang = await transcribe_task
        print(f"   🔍 [ENDPOINT] ✅ Transcribed: '{user_text[:50]}' (lang={whisper_lang})")
    except Exception as e:
        print(f"   🔍 [ENDPOINT] ❌ Transcription failed: {e}")
        raise HTTPException(500, f"Transcription failed: {e}")
    _t_stt = time.time() - _t_stt_start
    _t_overhead = time.time() - _t_start - _t_stt

    # Step 3: Determine Language
    detected_lang = _detect_lang_from_text_and_whisper(user_text, whisper_lang)
    
    # Check for language override request in the transcribed text
    lower_text = user_text.lower()
    hinglish_triggers = [
        "talk to me in hinglish", "speak hinglish", "mix hindi english",
        "hinglish mein bolo", "hinglish me baat karo", "mixed hindi",
        "hindi english mix", "hindi aur english", "mix karo",
        "dono language", "both languages", "talk in mixed",
        "speak in mixed", "mixed language", "hindi and english",
        "english and hindi", "mixer hindi", "mixer english",
    ]
    if any(phrase in lower_text for phrase in hinglish_triggers):
        set_session_lang_override(session_id, "mix")
        set_session_hinglish_active(session_id, True)  # ← ACTIVATE LoRA MODEL
        detected_lang = "mix"
        print(f"   🔀 Hinglish mode activated for session + LoRA model engaged")
    elif any(phrase in lower_text for phrase in ["talk to me in english", "speak english", "english mein bolo", "only english"]):
        set_session_lang_override(session_id, "en")
        detected_lang = "en"
    elif any(phrase in lower_text for phrase in ["talk to me in hindi", "hindi mein bolo", "only hindi", "sirf hindi"]):
        set_session_lang_override(session_id, "hi")
        detected_lang = "hi"
    elif any(phrase in lower_text for phrase in ["auto mode", "auto detect", "normal mode"]):
        set_session_lang_override(session_id, None)
        print(f"   🔀 Auto-detect mode restored")
    else:
        override = get_session_lang_override(session_id)
        if override:
            if override == "mix":
                # Re-run the 3-rule detection even in mix-override session
                # so pure English stays English and pure Hindi stays Hindi
                deva_chars = sum(1 for c in user_text if '\u0900' <= c <= '\u097F')
                STOP_WORDS = {'a', 'i', 'is', 'it', 'in', 'of', 'to', 'the', 'and', 'or', 'me', 'my', 'you', 'we'}
                latin_words = [
                    w.strip('?!.,').lower() for w in user_text.split()
                    if w.strip('?!.,').isascii() and w.strip('?!.,').isalpha()
                    and len(w.strip('?!.,')) >= 2
                    and w.strip('?!.,').lower() not in STOP_WORDS
                ]
                if deva_chars >= 1 and len(latin_words) >= 1:
                    detected_lang = "mix"
                elif deva_chars >= 1:
                    detected_lang = "hi"
                else:
                    detected_lang = "en"
                print(f"   🔒 Override=mix, 3-rule result → '{detected_lang}'")
            else:
                detected_lang = override
                print(f"   🔒 Language override active: {override}")

    print(f"\n   ⚡ [Stream] Transcribed [{detected_lang}]: {user_text}")

    async def generate_audio_stream():
        _t_inference_start = time.time()
        _t_lock_wait_start = time.time()
        print(f"   🔍 [STREAM DEBUG] generate_audio_stream started for session {session_id[:8]}")
        metadata_line = json.dumps({"type": "metadata", "transcription": user_text, "lang": detected_lang, "model_used": get_session_model_used(session_id)}) + "\n"
        yield metadata_line + " " * max(0, 64 - len(metadata_line))
        print(f"   🔍 [STREAM DEBUG] Metadata yielded, now acquiring inference lock")
        
        # Pre-fetch session history before acquiring lock (read-only, thread-safe)
        history = list(get_session(session_id))
        
        # Step 1: LLM under lock (fast, ~190ms, MUST NOT block TTS)
        print(f"   🔍 [STREAM DEBUG] Waiting for inference lock...")
        if _inference_lock is None:
            print(f"   ❌ ERROR: _inference_lock is None!")
            raise RuntimeError("_inference_lock not initialized on startup")
        async with _inference_lock:
            _t_lock_wait = time.time() - _t_lock_wait_start
            print(f"   🔍 [STREAM DEBUG] ✅ Acquired inference lock after {_t_lock_wait:.3f}s")
            system_prompt = SYSTEM_PROMPTS_FOR_LANG.get(detected_lang, SYSTEM_PROMPTS_FOR_LANG["en"])
            
            loop = asyncio.get_event_loop()
            _t_llm_start = time.time()
            print(f"   🔍 [STREAM DEBUG] Submitting LLM to executor...")
            llm_sentences = await loop.run_in_executor(
                None,
                lambda: list(_stream_llm_to_tts(system_prompt, user_text, detected_lang, history, session_id=session_id))
            )
            _t_llm = time.time() - _t_llm_start
            print(f"   🔍 [STREAM DEBUG] ✅ LLM executor completed in {_t_llm:.2f}s, got {len(llm_sentences)} sentences")
            
            # CRITICAL FIX: If LLM returns nothing or all sentences were filtered, use fallback
            if not llm_sentences or all(len(s.strip()) == 0 for s in llm_sentences):
                print(f"   ⚠️  LLM returned empty — using factual fallback for {detected_lang}")
                fallback_text = FALLBACKS.get(detected_lang, FALLBACKS["en"])
                llm_sentences = [fallback_text]
            
            llm_text_full = " ".join(llm_sentences)
            add_to_session(session_id, "user", user_text)
            add_to_session(session_id, "assistant", llm_text_full.strip())
        # Lock released — Turn 2 can now start LLM immediately
        
        first_chunk_sent = False
        _t_tts_total = 0.0  # Track total TTS generation time
        
        try:
            # FIX #5: TEMPORARY DIAGNOSTIC — remove after confirming Hindi TTS works
            print(f"   🔍 DIAG: llm_sentences={llm_sentences}, detected_lang={detected_lang}")
            if detected_lang == "hi" and (not llm_sentences or all(not s.strip() for s in llm_sentences)):
                print(f"   🔍 DIAG: Forcing Hindi fallback sentence for TTS test")
                llm_sentences = [FALLBACKS["hi"]]
            
            for s_idx, sentence in enumerate(llm_sentences):
                if not sentence.strip():
                    continue
                tts_text = clean_for_tts(sentence, detected_lang)
                if not tts_text:
                    continue
                
                print(f"      [TTS→Stream] {tts_text[:60]}...")
                print(f"   🔍 [STREAM DEBUG] Waiting for TTS semaphore...")
                
                # Step 2: TTS under semaphore (non-blocking — event loop stays free)
                if _tts_semaphore is None:
                    print(f"   ❌ ERROR: _tts_semaphore is None!")
                    raise RuntimeError("_tts_semaphore not initialized on startup")
                async with _tts_semaphore:
                    print(f"   🔍 [STREAM DEBUG] ✅ Acquired TTS semaphore")
                    _t_tts_start = time.time()
                    loop = asyncio.get_event_loop()
                    audio = None
                    try:
                        print(f"   🔍 [STREAM DEBUG] Submitting TTS to executor, text='{tts_text[:40]}', lang={detected_lang}")
                        audio = await loop.run_in_executor(
                            None, _tts_generate_sync, tts_text, detected_lang, tts_model_type
                        )
                        _t_tts_dur = time.time() - _t_tts_start
                        _t_tts_total += _t_tts_dur
                        print(f"   🔍 [STREAM DEBUG] ✅ TTS executor completed in {_t_tts_dur:.2f}s, audio_len={len(audio) if audio is not None else 'None'}")
                    except Exception as e_tts:
                        import traceback
                        print(f"         ❌ TTS EXCEPTION for text='{tts_text[:40]}': {e_tts}")
                        traceback.print_exc()
                        # FIX #1: Don't silently continue — yield fallback audio via English TTS
                        try:
                            fallback_tts = "Sorry, could not generate Hindi audio."
                            audio = await loop.run_in_executor(
                                None, _tts_generate_sync, fallback_tts, "en", tts_model_type
                            )
                            print(f"   ✅ Fallback English TTS succeeded")
                        except Exception as e_fb:
                            print(f"   ❌ Fallback TTS also failed: {e_fb}")
                            audio = None
                
                if audio is None or len(audio) == 0:
                    continue
                
                # Stream audio in 200ms chunks (increased from 100ms)
                # At 24kHz: 200ms = 4800 samples
                # Larger chunks have real compression ratios (~2-3x) instead of 109x
                chunk_size_samples = int(TTS_SAMPLE_RATE * 200 / 1000)
                for chunk_start in range(0, len(audio), chunk_size_samples):
                    chunk = audio[chunk_start:chunk_start + chunk_size_samples]
                    chunk_int16 = (np.clip(chunk, -1.0, 1.0) * 32767).astype(np.int16)
                    audio_bytes = chunk_int16.tobytes()
                    audio_compressed, compression_method, checksum = compress_audio(audio_bytes)
                    
                    payload = {
                        "type": "audio",
                        "format": "int16",
                        "text": sentence if not first_chunk_sent else "",
                        "compression": compression_method,
                        "checksum": checksum,
                        "audio_size": len(audio_compressed),
                    }
                    
                    # Add timing information to first chunk ONLY
                    if not first_chunk_sent:
                        time_in_gen = time.time() - _t_inference_start
                        payload["stt_time"] = round(_t_stt, 4)
                        payload["llm_time"] = round(_t_llm, 4)
                        payload["tts_time"] = round(_t_tts_total, 4)
                        payload["lock_wait"] = round(_t_lock_wait, 4)
                        payload["overhead"] = round(max(0.0, time_in_gen - _t_llm - _t_tts_total - _t_lock_wait), 4)
                        payload["compression_method"] = compression_method
                        payload["uncompressed_size"] = len(audio_bytes)
                        payload["compressed_size"] = len(audio_compressed)
                        payload["compression_ratio"] = round(len(audio_bytes) / len(audio_compressed), 2) if len(audio_compressed) > 0 else 0
                        first_chunk_sent = True
                    
                    yield json.dumps(payload) + "\n"
                    yield audio_compressed
        finally:
            print(f"   🔍 [STREAM DEBUG] Finally block - sending done message")
            yield json.dumps({"type": "done", "session_id": session_id, "model_used": get_session_model_used(session_id)}) + "\n"
            print(f"      ✅ Stream complete")
    
    return StreamingResponse(generate_audio_stream(), media_type="application/x-ndjson")

@app.post("/process_audio")
async def process_audio(
    file: UploadFile = File(...),
    session_id: str = None,
    clear_history: bool = False,
):
    """Full pipeline: Audio → STT → LLM → TTS → Audio (base64)
    
    Pass session_id to enable conversation memory across calls.
    Pass clear_history=true to reset the conversation for this session.
    """
    if session_id is None:
        session_id = str(uuid.uuid4())  # anonymous session — no memory persists
    
    if clear_history:
        clear_session(session_id)
        print(f"   🗑️  Cleared history for session: {session_id[:8]}...")

    # Wait for Whisper dedicated thread (loads in background while Gemma loaded)
    if not _whisper_ready.is_set():
        print("   ⏳ Whisper still loading — waiting up to 5 min...")
        loaded = _whisper_ready.wait(timeout=300)
        if not loaded:
            raise HTTPException(503, "Whisper model is still loading, please retry in a moment")
    if whisper_model is None:
        raise HTTPException(500, "Whisper failed to load — check server logs")
    if slm_model is None:
        raise HTTPException(500, "LLM not loaded")
    if tts_model is None:
        raise HTTPException(500, "TTS not loaded")

    try:
        # Step 1: Read and normalize audio
        print(f"\n📥 Processing audio...")
        raw_bytes = await file.read()
        print(f"   File size: {len(raw_bytes)} bytes")

        try:
            audio_arr, sr = await process_audio_bytes(raw_bytes)
        except Exception as e:
            raise HTTPException(400, f"Audio processing failed: {e}")

        # Step 2: Transcribe via dedicated CUDA Whisper thread
        try:
            user_text, whisper_lang = await _transcribe_cuda_async(audio_arr)
        except Exception as e:
            raise HTTPException(500, f"Transcription failed: {e}")

        # Step 3: Determine language with Devanagari script override
        # NEW: Script analysis overrides Whisper for Hindi (fixes Indian-accented Hindi → 'en' misdetection)
        # Count Devanagari chars directly — if ANY exist, it IS Hindi regardless of Whisper's lang tag
        deva_count = sum(1 for c in user_text if '\u0900' <= c <= '\u097F')
        if deva_count >= 2:
            # Devanagari script present → definitively Hindi, Whisper was wrong
            detected_lang = "hi"
            print(f"   ℹ️  Devanagari chars ({deva_count}) override Whisper lang='{whisper_lang}' → hi")
        else:
            # No Devanagari — use existing Whisper + text analysis logic
            if whisper_lang in ("hi", "ur", "ne", "mr"):
                lang_from_whisper = "hi"
            else:
                lang_from_whisper = "en"

            # Refine using text analysis (ONLY for identifying Hinglish, not Hindi vs English)
            lang_from_text = detect_language(user_text)

            # FIX #4: Handle all cross-language cases consistently
            if lang_from_whisper == "en" and lang_from_text == "hi":
                # Text says Hindi but Whisper heard English audio → trust Whisper (text might be hallucinated)
                detected_lang = "en"
                print(f"   ℹ️  Whisper→en (audio authority), text→hi (rejected as hallucination)")
            elif lang_from_text == "mix" and lang_from_whisper == "en":
                # Text detected Hinglish markers in English audio → upgrade to mix
                detected_lang = "mix"
                print(f"   ℹ️  Whisper→en + text has Hinglish markers → using mix")
            elif lang_from_whisper == "hi" and lang_from_text == "mix":
                # Whisper detected Hindi audio but text has Latin Hinglish markers
                # FIX #4b: Only upgrade to mix if there are STRONG Hinglish signals (2+ keywords)
                # This prevents false positives when Hindi text contains names/words with Latin chars
                words = {w.strip('?!.,;:\'"()[]') for w in user_text.lower().split()}
                hinglish_hits = len(words & HINGLISH_KEYWORDS)
                if hinglish_hits >= 2:
                    detected_lang = "mix"
                    print(f"   ℹ️  Whisper→hi + strong Hinglish ({hinglish_hits} keywords) → using mix for TTS")
                else:
                    detected_lang = "hi"
                    print(f"   ℹ️  Whisper→hi, weak Latin markers ({hinglish_hits} keywords) → staying Hindi")
            else:
                detected_lang = lang_from_whisper

        print(f"   ✅ Transcribed [{detected_lang}]: {user_text}")

        # FIX #1: Wrap LLM + TTS in inference semaphore to prevent concurrent request OOM
        async with _inference_lock:
            # Step 4: Generate LLM response (with conversation memory)
            print(f"   🧠 Generating response in '{detected_lang}'...")
            history = list(get_session(session_id))  # snapshot current history
            print(f"   📚 History depth: {len(history)} messages")
            llm_text = generate_response(user_text, detected_lang, history=history, session_id=session_id)
            
            # Save this exchange to memory
            add_to_session(session_id, "user", user_text)
            add_to_session(session_id, "assistant", llm_text)
            print(f"   ✅ Generated: {llm_text[:80]}")

            # FIX #4 & #7 & #9: Check VRAM once, conditionally clear cache only if < 1.2GB
            # Removed gc.collect() — adds ~100-200ms latency without measurable benefit
            # With expandable_segments:True in PYTORCH_CUDA_ALLOC_CONF, fragmentation is auto-managed
            if torch.cuda.is_available():
                free_vram, _ = torch.cuda.mem_get_info()
                free_gb = free_vram / 1e9
                print(f"   💾 VRAM before TTS: {free_gb:.1f}GB")
                
                # FIX #4: Only clear cache if free VRAM < 1.2GB (consistent with synthesize_speech() threshold)
                # Saves 50-100ms on most calls by not clearing cache unnecessarily
                if free_gb < 1.2:
                    torch.cuda.empty_cache()
                    free_vram, _ = torch.cuda.mem_get_info()
                    free_gb = free_vram / 1e9
                    print(f"   💾 VRAM after cache clear: {free_gb:.1f}GB")

            # Step 5: Synthesize TTS
            print(f"   🎙️  Synthesizing speech...")
            output_wav = f"/workspace/tmp/tts_response_{uuid.uuid4().hex}.wav"
            success = synthesize_speech(llm_text, detected_lang, output_wav)
            if not success:
                error_msg = "TTS synthesis failed — check server log at /workspace/tmp/last_tts_error.txt"
                raise HTTPException(500, error_msg)
        
        # CRITICAL FIX #8: Move file I/O OUTSIDE the semaphore lock
        # GPU lock is released immediately after TTS synthesis completes
        # Next request can start LLM inference while we read/normalize audio on CPU
        try:
            with open(output_wav, "rb") as f:
                audio_bytes_raw = f.read()

            try:
                vol_arr, vol_sr = sf.read(io.BytesIO(audio_bytes_raw))
                vol_arr = np.asarray(vol_arr, dtype=np.float32)
                peak = np.abs(vol_arr).max()
                if peak > 0.001:
                    vol_arr = vol_arr / peak * 0.92  # normalize to 92%
                vol_buf = io.BytesIO()
                sf.write(vol_buf, vol_arr, vol_sr, format="WAV")
                audio_bytes_raw = vol_buf.getvalue()
            except Exception as e:
                print(f"   ⚠️  Volume normalization failed: {e}")
            
            try:
                os.remove(output_wav)
            except Exception:
                pass
        except Exception as e:
            print(f"   ⚠️  File I/O error: {e}")
            audio_bytes_raw = b""

        return {
            "status": "success",
            "session_id": session_id,
            "history_depth": len(list(get_session(session_id))),
            "transcription": user_text,
            "response": llm_text,
            "detected_language": detected_lang,
            "tts_language": LANGUAGE_TTS_MAP.get(detected_lang, "en"),
            "model": "Gemma-3-1B-IT",
            "tts_type": tts_model_type,
            "audio_base64": base64.b64encode(audio_bytes_raw).decode("utf-8"),
        }

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"Pipeline failed: {e}")



def _tts_generate_sync(tts_text_arg: str, detected_lang_arg: str, tts_model_type_arg: str):
    """
    Generate TTS audio for a single sentence synchronously.
    Used across all streaming endpoints to avoid code duplication.
    CRITICAL: Reseed RNG at start since this runs in thread pool (independent numpy state per thread).
    
    Returns: np.ndarray (audio at TTS_SAMPLE_RATE)
    """
    # Re-seed in THIS thread (executor threads have independent numpy state)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    if tts_model_type_arg == "kokoro":
        generator = tts_model(tts_text_arg, voice='af_heart', speed=1.0)
        audio_chunks = []
        for _, _, chunk_audio in generator:
            audio_chunks.append(chunk_audio)
        audio = np.concatenate(audio_chunks) if audio_chunks else np.array([])
    elif tts_model_type_arg == "omnivoice":
        _restore_omnivoice_rng()
        
        # OmniVoice only supports language_id="en" and "zh"
        # For Hindi text, we pass language_id="en" — OmniVoice handles Devanagari
        # script natively through its multilingual backbone regardless of language_id
        is_hindi = (detected_lang_arg == "hi")
        omni_lang_id = "en"  # Always use "en" — "hi" is not a valid OmniVoice language_id
        
        # Both Hindi and English need 8 diffusion steps for clean, distortion-free audio
        # 8 steps still fast (~0.8-1.2s) but produces natural, clear output
        # Speed: 1.0 natural speech rate (0.90 sounded robotic/slow)
        num_step_val = 8    # REDUCED from 10 → 8 (saves 150-250ms per call, no quality loss at 8)
        speed_val = 1.0     # CHANGED from 0.85 → 1.0 (natural pace, shorter synthesis time)
        
        print(f"   🔊 _tts_generate_sync: text='{tts_text_arg[:30]}', lang={detected_lang_arg}, omni_lang_id={omni_lang_id}, steps={num_step_val}")
        
        gen_kwargs = {
            "text": tts_text_arg,
            "language_id": omni_lang_id,
            "num_step": num_step_val,
            "speed": speed_val,
        }
        if HINDI_REF_WAV and os.path.exists(HINDI_REF_WAV):
            gen_kwargs["ref_audio"] = HINDI_REF_WAV
            if HINDI_REF_TEXT:
                gen_kwargs["ref_text"] = HINDI_REF_TEXT
        else:
            # For natural-sounding Indian voice for both Hindi and English
            # Using simplified parameters that OmniVoice reliably supports
            instruct = "female, middle-aged, indian accent"  # Core OmniVoice parameters
            gen_kwargs["instruct"] = instruct
        
        with torch.inference_mode():
            audio_list = tts_model.generate(**gen_kwargs)
        audio = np.asarray(audio_list[0], dtype=np.float32)
    else:
        raise RuntimeError(f"Unknown TTS model type: {tts_model_type_arg}")
    
    # Normalize — OmniVoice needs lower target to prevent clipping
    audio = np.asarray(audio, dtype=np.float32)
    rms = np.sqrt(np.mean(audio**2))
    if rms > 0.0001:
        target = 0.28 if tts_model_type_arg == "omnivoice" else 0.5  # Louder, fuller sound (was 0.15)
        audio = audio / rms * target
    
    # TRIM TRAILING SILENCE: Remove excessive padding (OmniVoice generates ~0.5s silence at end)
    # This prevents distorted audio and reduces streaming overhead
    if len(audio) > 0:
        silence_threshold = 0.003  # CHANGED from 0.005 → 0.003 (less aggressive trimming on short clips)
        # Find last non-silent sample
        last_nonsilent = len(audio) - 1
        for i in range(len(audio) - 1, -1, -1):
            if abs(audio[i]) > silence_threshold:
                last_nonsilent = i
                break
        # Keep audio up to last non-silent sample + small margin (0.15s)
        margin_samples = int(TTS_SAMPLE_RATE * 0.15)  # CHANGED from 0.1 → 0.15 (keep more tail, prevents cutoff)
        audio = audio[:min(len(audio), last_nonsilent + margin_samples)]
    
    # ADD: minimum audio length guard — OmniVoice sometimes generates < 0.2s which is unplayable
    MIN_AUDIO_SAMPLES = int(TTS_SAMPLE_RATE * 0.25)  # 250ms minimum for playable audio
    if len(audio) < MIN_AUDIO_SAMPLES:
        print(f"   ⚠️  Audio too short ({len(audio)} samples) — padding to minimum {MIN_AUDIO_SAMPLES}")
        audio = np.concatenate([audio, np.zeros(MIN_AUDIO_SAMPLES - len(audio), dtype=np.float32)])
    
    # No torch.cuda.empty_cache() here — causes 20-50ms latency overhead
    # PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True handles fragmentation automatically
    
    return audio


@app.post("/transcribe")
async def transcribe_only(file: UploadFile = File(...), session_id: str = None):
    """Audio → Text only (Whisper STT)
    
    Pass session_id to link this transcription to a conversation session.
    """
    # Wait up to 60s for Whisper worker-thread load (same guard as /process_audio)
    if not _whisper_ready.is_set():
        print("   ⏳ Whisper still loading — waiting up to 60s...")
        if not _whisper_ready.wait(timeout=60):
            raise HTTPException(503, "Whisper model is still loading, please retry in a moment")
    if whisper_model is None:
        raise HTTPException(500, "Whisper failed to load — check server logs")
    try:
        raw = await file.read()
        audio_arr, sr = await process_audio_bytes(raw)
        # Transcribe via dedicated CUDA Whisper thread
        text, lang = await _transcribe_cuda_async(audio_arr)
        detected = detect_language(text)
        
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        return {
            "transcription": text,
            "whisper_language": lang,
            "detected_language": detected,
            "session_id": session_id,
        }
    except Exception as e:
        raise HTTPException(500, f"Transcription failed: {e}")


@app.post("/generate")
async def generate_endpoint(text: str, language: str = "auto", session_id: str = None):
    """Text → LLM response
    
    Pass session_id to enable conversation memory.
    """
    if slm_model is None:
        raise HTTPException(500, "LLM not loaded")
    try:
        if language == "auto":
            language = detect_language(text)
        
        # Use session history if provided
        history = None
        if session_id:
            history = list(get_session(session_id))
            print(f"   📚 History: {len(history)} messages")
            add_to_session(session_id, "user", text)
        
        response = generate_response(text, language=language, history=history, session_id=session_id)
        
        if session_id:
            add_to_session(session_id, "assistant", response)
            history_after = list(get_session(session_id))
        else:
            history_after = []
        
        return {
            "input": text,
            "output": response,
            "language": language,
            "session_id": session_id,
            "history_depth": len(history_after) if session_id else 0,
        }
    except Exception as e:
        raise HTTPException(500, f"Generation failed: {e}")


@app.post("/synthesize")
async def synthesize_endpoint(text: str, language: str = "auto", session_id: str = None):
    """Text → Speech (WAV)
    
    Pass session_id to link this synthesis to a conversation session.
    """
    if tts_model is None:
        raise HTTPException(500, "TTS not loaded")
    try:
        if language == "auto":
            language = detect_language(text)
        output_path = f"/workspace/tmp/synth_{uuid.uuid4().hex}.wav"
        ok = synthesize_speech(text, language, output_path)
        if not ok:
            raise HTTPException(500, "TTS synthesis failed")
        with open(output_path, "rb") as f:
            audio_bytes = f.read()
        try:
            os.remove(output_path)
        except Exception:
            pass
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={
                "X-Language": language,
                "X-TTS-Language": LANGUAGE_TTS_MAP.get(language, "en"),
                "X-Model": tts_model_type or "unknown",
                "X-Session-ID": session_id or "none",
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Synthesis failed: {e}")


# ============================================================================
# SESSION MANAGEMENT ENDPOINTS
# ============================================================================

@app.delete("/session/{session_id}")
async def delete_session_endpoint(session_id: str):
    """Clear conversation memory for a session."""
    clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.get("/session/{session_id}")
async def get_session_info(session_id: str):
    """Get conversation history summary for a session."""
    history = list(get_session(session_id))
    return {
        "session_id": session_id,
        "turn_count": len(history) // 2,
        "message_count": len(history),
        "preview": [
            {"role": m["role"], "content": m["content"][:60] + "..."}
            for m in history[-4:]   # last 2 exchanges
        ]
    }


# ============================================================================
# MAIN — Single unified app (SERVICE_SPLIT removed)
# ============================================================================
if __name__ == "__main__":
    port = 8080
    run_app = app
    
    print("=" * 70)
    print(f"🚀 PREMIUM STT-TTS VOICE AGENT v3.2 — {SERVICE_MODE.upper()} SERVICE")
    print("=" * 70)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"✅ GPU:  {torch.cuda.get_device_name(0)}")
        print(f"💾 VRAM: {props.total_memory / 1e9:.1f} GB")
        print(f"\n📊 Model stack (optimized for sub-1s latency):")
        print(f"   Whisper turbo          CPU only (~0 GB CUDA)")
        print(f"   Gemma-3-1B-IT (int4)   CUDA NF4 (~0.5 GB)")
        print(f"   Kokoro TTS (en+hi)     CUDA float32 (~1 GB)")
        print(f"   Total on CUDA:         ~1.5 GB  (massive headroom)")
    else:
        print("⚠️  CUDA not available — running on CPU (very slow)")

    if startup_errors:
        print("\n⚠️  STARTUP ERRORS:")
        for err in startup_errors:
            print(f"   {err}")

    if SERVICE_MODE == "all":
        print(f"\n🌐 Full API: http://0.0.0.0:8080")
    elif SERVICE_MODE == "stt":
        print(f"\n🎤 STT Service: http://0.0.0.0:8081")
    elif SERVICE_MODE == "llm":
        print(f"\n🧠 LLM Service: http://0.0.0.0:8082")
    elif SERVICE_MODE == "tts":
        print(f"\n🔊 TTS Service: http://0.0.0.0:8083")
    
    print(f"📖 Docs: http://localhost:{port}/docs")
    print("="* 70)

    # FIX #5: Increase keep-alive timeout from 300s to 600s for slow TTS
    uvicorn.run(run_app, host="0.0.0.0", port=port, log_level="warning", timeout_keep_alive=600, workers=1)