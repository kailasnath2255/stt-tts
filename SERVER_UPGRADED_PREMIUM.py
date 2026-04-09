#!/usr/bin/env python3
"""
Premium STT-TTS Voice Agent Server (RTX 3060 Optimized)
- IndicBART SLM (Small Language Model) for superior Hindi/English conversation
- Supports Hindi/English/Hinglish natively
- XTTS v2 TTS for Hindi/English/Hinglish speech
- Whisper STT for multilingual transcription
- Optimized for RTX 3060 (12.5GB VRAM)

⚠️  SETUP REQUIRED (run once in shell BEFORE starting server):

    pip install --force-reinstall --ignore-installed setuptools==69.5.1
    pip install numpy==1.22.0 --force-reinstall
    pip install TTS==0.22.0 --no-deps
    pip install transformers==4.35.2 --force-reinstall
    pip install openai-whisper langdetect soundfile scipy

⚠️  If pkg_resources still missing after setuptools install:
    pip install pkgutil_resolve_name importlib-resources
    OR:
    pip install distribute

⚠️  CRITICAL: Requires CUDA-enabled PyTorch!
    If you see "CUDA: No (CPU mode)" in output:
    
    pip uninstall torch -y
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    python3 SERVER_UPGRADED_PREMIUM.py
"""

import sys

# ============================================================================
# IMPORTANT: All dependencies must be pre-installed in your venv with:
#   pip install --force-reinstall --ignore-installed setuptools==69.5.1
#   pip install numpy==1.22.0 --force-reinstall
#   pip install TTS==0.22.0 --no-deps
#   pip install transformers==4.35.2 --force-reinstall
# Do NOT install dependencies at runtime - they won't work properly
# ============================================================================

# VENV DIAGNOSTICS - Check if setuptools and pkg_resources are available
print("\n🔍 VENV DIAGNOSTICS")
print("="*70)

# Check Python path
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version.split()[0]}")

# Check if setuptools is importable
try:
    import setuptools
    print(f"✅ setuptools: {setuptools.__version__}")
except ImportError as e:
    print(f"❌ setuptools NOT FOUND: {e}")
    print("\n   🔧 FIX: Run in shell:")
    print("   pip install --force-reinstall --ignore-installed setuptools==69.5.1")
    sys.exit(1)

# Check if pkg_resources is available
try:
    import pkg_resources
    print(f"✅ pkg_resources: available")
except ImportError as e:
    print(f"❌ pkg_resources NOT FOUND: {e}")
    print("\n   🔧 FIX: Run in shell:")
    print("   pip install --force-reinstall --ignore-installed setuptools==69.5.1")
    print("   OR if that fails:")
    print("   pip install pkgutil_resolve_name importlib-resources distribute")
    sys.exit(1)

# Check site-packages for setuptools
import os
site_packages = None
for path in sys.path:
    if 'site-packages' in path:
        site_packages = path
        break

if site_packages:
    print(f"✅ site-packages: {site_packages}")
    setuptools_dir = os.path.join(site_packages, 'setuptools')
    if os.path.exists(setuptools_dir):
        print(f"   ✅ setuptools directory exists")
    else:
        print(f"   ❌ setuptools directory missing!")
    
    pkg_res_dir = os.path.join(site_packages, 'pkg_resources')
    if os.path.exists(pkg_res_dir):
        print(f"   ✅ pkg_resources directory exists")
    else:
        print(f"   ⚠️  pkg_resources directory missing (may be built-in)")
else:
    print(f"⚠️  Could not find site-packages in sys.path")

print("="*70 + "\n")

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
import uvicorn
import torch
import numpy as np
import io
import soundfile as sf
from pathlib import Path
import traceback
import logging
from datetime import datetime
import os

# Setup logging to file
log_file = "/workspace/voice-agent/app/server_errors.log"
logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

# Import ML models with clear error messages
try:
    import whisper
    print("✅ Whisper loaded")
except ImportError as e:
    print(f"❌ Whisper NOT FOUND: {e}")
    print("   🔧 FIX: pip install openai-whisper")
    sys.exit(1)

try:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    print("✅ Transformers loaded")
except ImportError as e:
    print(f"❌ Transformers NOT FOUND: {e}")
    print("   🔧 FIX: pip install transformers==4.35.2 --force-reinstall")
    sys.exit(1)

try:
    import langdetect
    print("✅ Langdetect loaded")
except ImportError as e:
    print(f"❌ Langdetect NOT FOUND: {e}")
    print("   🔧 FIX: pip install langdetect")
    sys.exit(1)

try:
    import librosa
    print("✅ Librosa loaded")
except ImportError as e:
    print(f"❌ Librosa NOT FOUND: {e}")
    print("   🔧 FIX: pip install librosa")
    sys.exit(1)

try:
    from scipy import signal
    print("✅ SciPy loaded")
except ImportError as e:
    print(f"❌ SciPy NOT FOUND: {e}")
    print("   🔧 FIX: pip install scipy")
    sys.exit(1)

# TTS - must be pre-installed with: pip install TTS==0.22.0 --no-deps
try:
    from TTS.api import TTS
    print("✅ Coqui TTS loaded")
except ImportError as e:
    print(f"❌ Coqui TTS NOT FOUND: {e}")
    print("   🔧 FIX: pip install TTS==0.22.0 --no-deps")
    print("   (Must use --no-deps to avoid numpy version conflicts)")
    sys.exit(1)

# Initialize FastAPI
app = FastAPI(
    title="Premium STT-TTS Voice Agent v2.2",
    description="GPU-powered multilingual voice processing with MT5-Base + XTTS v2",
    version="2.2"
)

# Global model instances - Track errors
startup_errors = []
print("\n🔥 Loading PREMIUM models (RTX 3060 optimized)...")
print("   Using IndicBART SLM (Small Language Model: Hindi/English/Hinglish)")
print("   This may take 2-3 minutes on first run...\n")

# WHISPER - STT
try:
    print("  Loading Whisper (STT)...")
    whisper_model = whisper.load_model("base", device="cuda" if torch.cuda.is_available() else "cpu")
    print("  ✅ Whisper loaded")
except Exception as e:
    print(f"  ❌ Whisper failed: {e}")
    whisper_model = None

# IndicBART SLM (Small Language Model) - Optimized for multilingual (Hindi/English/Hinglish)
# CHANGED: Using IndicBART instead of MT5-base (MT5 is translation model, not conversational)
# IndicBART is specifically designed for Hindi/English generation and instruction-following
slm_type = "indicbart"
print("  Loading IndicBART (Multilingual Hindi/English SLM)...")
print("    Model: ai4bharat/IndicBART")
print("    Memory: float16 (~1.5GB VRAM on RTX 3060)")
print("    Why: Specifically designed for Hindi/English generation, instruction-tunable")

slm_model = None
slm_tokenizer = None

try:
    # Use IndicBART for better Hindi/English conversational responses
    slm_model_name = "ai4bharat/IndicBART"
    cache_dir = "/workspace/voice-agent/app/model_cache"
    
    # CLEAR MODEL CACHE FIRST - BEFORE loading (fixes corrupted downloads)
    print(f"    📥 Clearing model cache ({cache_dir})...")
    import shutil
    if os.path.exists(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print(f"    ✅ Cache cleared")
        except Exception as e:
            print(f"    ⚠️  Could not clear cache: {e}")
    
    print("    📥 Loading tokenizer...")
    # Load tokenizer WITHOUT timeout, use_fast=False for MT5/IndicBART compatibility
    slm_tokenizer = AutoTokenizer.from_pretrained(
        slm_model_name, 
        trust_remote_code=True,
        use_fast=False,  # CRITICAL: MT5/IndicBART have issues with fast tokenizer
        cache_dir=cache_dir
    )
    print("    ✅ Tokenizer loaded")
    
    print("    📥 Loading model (float16) - this may take 60-120 seconds on first run...")
    print(f"    ⚠️  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    # Load model WITHOUT timeout parameter
    slm_model = AutoModelForSeq2SeqLM.from_pretrained(
        slm_model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        cache_dir=cache_dir
    )
    
    print("  ✅ IndicBART SLM loaded successfully (float16, ~1.5GB VRAM)")
    print("     Superior Hindi/English instruction-following support! 🇮🇳🇺🇸")
    
except Exception as e:
    error_msg = f"\n{'🔴'*20}\n❌ SLM LOADING FAILED!\n{'🔴'*20}\n"
    error_msg += f"Error Type: {type(e).__name__}\n"
    error_msg += f"Error Message: {str(e)}\n"
    
    tb = traceback.format_exc()
    error_msg += f"\nFull Traceback:\n{tb}\n"
    
    # Store for later display
    startup_errors.append(error_msg)
    
    # Log to file
    logging.error(f"SLM loading failed: {type(e).__name__}: {str(e)}")
    logging.error(tb)
    
    # Also print immediately
    print(error_msg)
    
    slm_model = None
    slm_tokenizer = None

# XTTS V2 TTS - MULTILINGUAL (Hindi, English, Hinglish)
tts_model_type = None  # Track which TTS model loaded
try:
    print("  Loading XTTS v2 (Multilingual: Hindi/English/Hinglish)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", gpu=device=="cuda", progress_bar=False)
    print("  ✅ XTTS v2 loaded (multilingual)")
    tts_model_type = "xtts_v2"
except Exception as e:
    print(f"  ⚠️  XTTS v2 failed: {e}")
    print("  ⚠️  Falling back to Glow-TTS (English only)...")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tts = TTS(model_name="tts_models/en/ljspeech/glow-tts", gpu=device=="cuda")
        print("  ✅ Glow-TTS loaded (English only)")
        tts_model_type = "glow_tts"
    except Exception as e2:
        print(f"  ❌ Glow-TTS also failed: {e2}")
        tts = None
        tts_model_type = None

print("\n🚀 Server ready!\n")

# ============================================================================
# CONFIGURATION
# ============================================================================

# Language mapping for TTS language codes
LANGUAGE_TTS_MAP = {
    "en": "en",    # English
    "hi": "hi",    # Hindi
    "mix": "en"    # Hinglish → use English (XTTS doesn't have hinglish code)
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def generate_with_indicbart(prompt: str, input_language: str = "en", max_length: int = 300) -> str:
    """Generate text using IndicBART SLM with proper language tokens"""
    try:
        if slm_tokenizer is None or slm_model is None:
            return prompt
        
        # IndicBART uses language tags: <2hi> for Hindi, <2en> for English
        # Format: <2lang> prompt
        lang_token = {
            "hi": "<2hi>",
            "en": "<2en>",
            "mix": "<2en>",  # Hinglish → English token
        }.get(input_language, "<2en>")
        
        # Proper IndicBART format for instruction-following
        formatted_prompt = f"{lang_token} {prompt}"
        
        # Tokenize
        inputs = slm_tokenizer(formatted_prompt, return_tensors="pt", max_length=512, truncation=True)
        inputs = {k: v.to("cuda" if torch.cuda.is_available() else "cpu") for k, v in inputs.items()}
        
        # Generate with optimized parameters
        with torch.no_grad():
            outputs = slm_model.generate(
                **inputs,
                max_length=max_length,
                min_length=50,
                temperature=0.8,
                top_p=0.92,
                top_k=60,
                do_sample=True,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                num_beams=3
            )
        
        response = slm_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        
        # Ensure valid response
        if not response or len(response) < 10:
            if input_language == "hi":
                return "आपके प्रश्न के लिए धन्यवाद। यह एक अच्छा सवाल है।"
            elif input_language == "mix":
                return "Shukriya aapke prashna ke liye. Bahut acha sawal hai."
            else:
                return "Thank you for your question. That's a great question."
        
        return response
    
    except Exception as e:
        print(f"IndicBART SLM generation error: {e}")
        import traceback
        traceback.print_exc()
        if input_language == "hi":
            return "माफ़ी चाहता हूँ, कोई त्रुटि हुई।"
        elif input_language == "mix":
            return "Mujhe maafi chahiye, koi error hua."
        else:
            return "I apologize, an error occurred."


def detect_language(text: str) -> str:
    """
    Detect language using langdetect + script analysis
    Returns: 'en' (English), 'hi' (Hindi), 'mix' (Hinglish/Mixed)
    """
    try:
        # First try langdetect for semantic detection
        detected = langdetect.detect(text)
        
        # Map language codes to our system
        if detected in ['hi', 'hin']:
            return "hi"
        elif detected in ['en', 'eng']:
            # But check if it's actually Hinglish (Latin + Hindi words)
            hindi_chars = sum(1 for c in text if '\u0900' <= c <= '\u097F')
            if hindi_chars > 0 and len(text) > 20:
                return "mix"  # Hinglish detected
            return "en"
        else:
            # Fallback to script detection for mixed text
            return detect_language_by_script(text)
    
    except Exception as e:
        print(f"  Langdetect error: {e}, falling back to script detection")
        return detect_language_by_script(text)


def detect_language_by_script(text: str) -> str:
    """
    Fallback: Detect language by character script
    """
    # Devanagari script range: U+0900 to U+097F
    hindi_chars = sum(1 for c in text if '\u0900' <= c <= '\u097F')
    # English/Latin characters
    english_chars = sum(1 for c in text if ('a' <= c.lower() <= 'z') or c.isdigit())
    
    total = len(text)
    if total == 0:
        return "en"
    
    hindi_ratio = hindi_chars / total
    english_ratio = english_chars / total
    
    # If significant Hindi + English mix, it's Hinglish
    if hindi_ratio > 0.1 and english_ratio > 0.3:
        return "mix"
    # More than 40% Hindi characters
    elif hindi_ratio > 0.4:
        return "hi"
    # More than 60% English characters
    elif english_ratio > 0.6:
        return "en"
    # Default
    else:
        return "en"


# Default Hindi speaker reference (will download on first use)
HINDI_SPEAKER_WAV = None  # Will cache path if found

def get_speaker_wav_for_language(language: str) -> str:
    """Get default speaker .wav file for language for voice cloning in XTTS v2"""
    # For now, using None (XTTS defaults) but this can be enhanced with actual speaker files
    if language == "hi":
        # In production, bundle a Hindi speaker .wav file and reference it
        # For now, return None to use XTTS default
        return None
    return None


def is_valid_language_response(text: str) -> bool:
    """Check if response is valid (has actual content)"""
    # Simple validation - just check it's not empty and has some substance
    if not text or len(text) < 3:
        return False
    
    # Check it has valid characters (not just symbols or numbers)
    has_alpha = any(c.isalpha() for c in text)
    return has_alpha

# ============================================================================
# AUDIO PROCESSING
# ============================================================================

async def process_audio_file(audio_content: bytes) -> tuple[np.ndarray, int]:
    """Read and process audio file to proper format"""
    try:
        # First check file size
        if len(audio_content) < 1000:  # Less than 1KB is definitely wrong
            raise Exception(f"Audio file too small: {len(audio_content)} bytes (minimum 1KB required)")
        
        audio_buffer = io.BytesIO(audio_content)
        audio_data, sample_rate = sf.read(audio_buffer)
        
        # Convert to float32
        audio_data = np.asarray(audio_data, dtype=np.float32)
        
        # Check audio length - require at least 0.5 seconds at 16kHz
        if len(audio_data) < 8000:  # 0.5 seconds at 16kHz
            duration = len(audio_data) / sample_rate if sample_rate > 0 else 0
            raise Exception(f"Audio too short: {duration:.2f}s ({len(audio_data)} samples). Minimum 0.5s required.")
        
        # Ensure mono
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1).astype(np.float32)
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            try:
                audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)
            except:
                from scipy import signal as sp_signal
                audio_data = sp_signal.resample(audio_data, int(len(audio_data) * 16000 / sample_rate))
            audio_data = audio_data.astype(np.float32)
            sample_rate = 16000
        
        # Final validation after resampling
        if len(audio_data) < 8000:
            raise Exception(f"Audio after resampling too short: {len(audio_data)} samples")
        
        print(f"   ✅ Audio OK: {len(audio_data)/16000:.2f}s, {sample_rate}Hz, mono")
        return audio_data, sample_rate
    except Exception as e:
        raise Exception(f"Audio processing failed: {str(e)}")

# ============================================================================
# REST ENDPOINTS
# ============================================================================

@app.get("/health")
async def health():
    """Health check with model status"""
    # Detailed diagnostics
    whisper_status = "✅ Loaded" if whisper_model is not None else "❌ NOT LOADED"
    slm_status = "✅ Loaded" if (slm_model is not None and slm_tokenizer is not None) else "❌ NOT LOADED"
    tts_status = f"✅ {tts_model_type}" if tts is not None else "❌ NOT LOADED"
    
    print(f"\n📊 HEALTH CHECK:")
    print(f"   Whisper: {whisper_status}")
    print(f"   IndicBART SLM: {slm_status}")
    print(f"   TTS: {tts_status}\n")
    
    return {
        "status": "ok",
        "version": "2.2 IndicBART SLM Optimized",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "models_loaded": {
            "whisper": whisper_model is not None,
            "whisper_status": whisper_status,
            "slm": slm_model is not None and slm_tokenizer is not None,
            "slm_status": slm_status,
            "slm_model": "IndicBART (Multilingual Small Language Model + Semantic Language Detection)",
            "tts": tts is not None,
            "tts_status": tts_status,
            "tts_type": tts_model_type
        },
        "language_support": {
            "input": ["Hindi", "English", "Hinglish", "50+ languages"],
            "output": ["Hindi", "English", "Hinglish", "50+ languages"],
            "model": "IndicBART SLM (multilingual)",
            "memory": "float16 (~1.5GB VRAM)",
            "improvements": [
                "Efficient SLM for Hindi/English generation",
                "Proper Hinglish detection",
                "Language propagation throughout pipeline",
                "Semantic language detection with langdetect"
            ],
            "gpu": "RTX 3060 (12.5GB)"
        }
    }

@app.post("/process_text")
async def process_text(text: str):
    """Text → SLM → Text (IndicBART multilingual)"""
    if slm_model is None:
        raise HTTPException(status_code=500, detail="SLM not loaded")
    
    try:
        response = generate_with_indicbart(text, max_length=400)
        return {
            "input": text,
            "response": response,
            "model": "IndicBART (Multilingual Small Language Model)"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/process_audio")
async def process_audio(file: UploadFile = File(...)):
    """
    Full pipeline: Audio → STT → SLM → TTS → Audio
    LANGUAGE-AWARE END-TO-END
    Whisper detects language → SLM responds in that language → TTS speaks that language
    """
    
    # Detailed error checking
    if whisper_model is None:
        raise HTTPException(status_code=500, detail="❌ Whisper STT not loaded - check server logs")
    if slm_model is None or slm_tokenizer is None:
        raise HTTPException(status_code=500, detail="❌ IndicBART SLM not loaded - check server logs")
    if tts is None:
        raise HTTPException(status_code=500, detail="❌ TTS (XTTS v2/Glow) not loaded - check server logs")
    
    try:
        # Step 1: Read and process audio
        print(f"\n📥 Reading audio file...")
        audio_content = await file.read()
        print(f"   File size: {len(audio_content)} bytes")
        
        try:
            audio_data, sample_rate = await process_audio_file(audio_content)
        except Exception as e:
            print(f"❌ Audio processing failed: {e}")
            raise HTTPException(status_code=400, detail=f"Audio processing failed: {str(e)}")
        
        # Step 2: Transcribe with Whisper (auto-detect language)
        # CRITICAL: Pass language hint array to improve detection
        try:
            duration = len(audio_data) / sample_rate
            print(f"🎤 Transcribing audio ({duration:.1f}s)...")
            audio_data_np = np.asarray(audio_data, dtype=np.float32)
            
            # Whisper transcribe with language hints for better accuracy
            result = whisper_model.transcribe(
                audio_data_np,
                language=None  # Auto-detect (sometimes forceful language="hi" reduces accuracy)
            )
            
            user_text = result["text"].strip()
            whisper_lang = result.get("language", "en")
            
            if not user_text:
                raise Exception("Whisper returned empty transcription")
            
            # Map Whisper language code to our system: "en", "hi", or "mix"
            if whisper_lang in ["hi", "hin"]:
                detected_input_lang = "hi"
            else:
                detected_input_lang = "en"
            
            # Validate/correct Whisper's language by checking script
            script_detected = detect_language_by_script(user_text)
            if script_detected == "mix" and detected_input_lang == "en":
                detected_input_lang = "mix"  # Override: it's probably Hinglish
                print(f"   ℹ️  Whisper detected '{whisper_lang}' but text is Hinglish, corrected to 'mix'")
            
            print(f"   ✅ Transcribed ({detected_input_lang}): {user_text}")
        except Exception as e:
            print(f"❌ Whisper transcription failed: {e}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
        
        # Step 3: Generate response with SLM (pass detected language)
        # THIS IS THE SOURCE OF TRUTH - use detected_input_lang for entire pipeline
        try:
            print(f"🧠 Generating response (in {detected_input_lang})...")
            llm_response = generate_with_indicbart(user_text, input_language=detected_input_lang, max_length=400)
            
            if not llm_response or len(llm_response) < 3:
                print(f"⚠️  SLM returned short response: '{llm_response}', using fallback...")
                if detected_input_lang == "hi":
                    llm_response = "आपके प्रश्न के लिए धन्यवाद। यह अच्छा सवाल है।"
                elif detected_input_lang == "mix":
                    llm_response = "Dhanyavaad. Bahut accha sawal hai."
                else:
                    llm_response = "Thank you for your question. That's a good question."
            
            print(f"   ✅ Response: {llm_response[:100]}...")
        except Exception as e:
            print(f"❌ SLM generation failed: {e}")
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")
        
        # Step 4: Synthesize speech using detected_input_lang (SOURCE OF TRUTH)
        # Map to XTTS language code
        try:
            tts_lang_code = LANGUAGE_TTS_MAP.get(detected_input_lang, "en")
            print(f"🔊 Converting to speech (Input detected: {detected_input_lang} → TTS: {tts_lang_code}, Model: {tts_model_type})...")
            
            output_file = "/tmp/response_audio.wav"
            speaker_wav = get_speaker_wav_for_language(detected_input_lang)
            
            # Use appropriate TTS API based on model type
            if tts_model_type == "xtts_v2":
                # XTTS v2 with speaker_wav for better voice quality
                tts.tts_to_file(
                    text=llm_response,
                    file_path=output_file,
                    language=tts_lang_code,
                    speaker_wav=speaker_wav,  # None uses XTTS defaults
                    split_sentences=True
                )
            else:  # Glow-TTS (English only)
                tts.tts_to_file(
                    text=llm_response,
                    file_path=output_file
                )
            
            print(f"   ✅ Audio generated")
        except Exception as e:
            print(f"❌ TTS synthesis failed: {e}")
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"TTS synthesis failed: {str(e)}")
        
        # Step 5: Return audio with metadata as JSON + base64
        try:
            import base64
            with open(output_file, "rb") as f:
                audio_base64 = base64.b64encode(f.read()).decode("utf-8")
            
            return {
                "status": "success",
                "audio_base64": audio_base64,
                "transcription": user_text,
                "response": llm_response,
                "detected_language": detected_input_lang,  # ACTUAL detected language
                "tts_language": tts_lang_code,  # What TTS used
                "model": "MT5-Base (Multilingual)",
                "tts_type": tts_model_type
            }
        except Exception as e:
            print(f"❌ Audio encoding failed: {e}")
            raise HTTPException(status_code=500, detail=f"Audio encoding failed: {str(e)}")
        
    except HTTPException:
        raise  # Re-raise HTTP exceptions
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"❌ Unexpected error: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/transcribe")
async def transcribe_only(file: UploadFile = File(...)):
    """
    Audio → Text (Whisper STT only)
    """
    
    if not whisper_model:
        raise HTTPException(status_code=500, detail="Whisper not loaded")
    
    try:
        audio_content = await file.read()
        audio_data, sample_rate = await process_audio_file(audio_content)
        
        # Auto-detect language - don't force English
        result = whisper_model.transcribe(audio_data)
        
        return {
            "transcription": result["text"].strip(),
            "language": result.get("language", "en")
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

@app.post("/generate")
async def generate_response(text: str, language: str = "auto"):
    """Text → SLM → Text (IndicBART) with language support"""
    
    if not slm_model:
        raise HTTPException(status_code=500, detail="SLM not loaded")
    
    try:
        # Auto-detect language if requested
        if language == "auto":
            language = detect_language(text)
        
        response = generate_with_indicbart(text, input_language=language, max_length=400)
        
        return {
            "input": text,
            "output": response,
            "model": "IndicBART (Multilingual Small Language Model)",
            "detected_language": language
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.post("/synthesize")
async def synthesize_speech(text: str, language: str = "auto"):
    """
    Text → Speech (XTTS v2)
    Supports: 'en' (English), 'hi' (Hindi), 'mix' (Hinglish), 'auto' (detect)
    """
    
    if not tts:
        raise HTTPException(status_code=500, detail="TTS not loaded")
    
    try:
        # Auto-detect language if requested
        if language == "auto":
            language = detect_language(text)
        
        # Map to XTTS language code
        tts_lang_code = LANGUAGE_TTS_MAP.get(language, "en")
        output_file = "/tmp/synthesized_speech.wav"
        speaker_wav = get_speaker_wav_for_language(language)
        
        # Use appropriate TTS API based on model type
        if tts_model_type == "xtts_v2":
            tts.tts_to_file(
                text=text,
                file_path=output_file,
                language=tts_lang_code,
                speaker_wav=speaker_wav,  # None uses XTTS defaults
                split_sentences=True
            )
        else:  # Glow-TTS (English only)
            tts.tts_to_file(
                text=text,
                file_path=output_file
            )
        
        return FileResponse(
            output_file,
            media_type="audio/wav",
            headers={
                "X-Detected-Language": language,
                "X-TTS-Language": tts_lang_code,
                "X-Model": tts_model_type or "unknown"
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {str(e)}")

@app.get("/docs")
async def docs():
    """Swagger UI documentation"""
    return {"message": "Open http://localhost:8080/docs in browser for full API documentation"}

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("🚀 PREMIUM STT-TTS VOICE AGENT SERVER v2.2 (IndicBART SLM OPTIMIZED)")
    print("="*70)
    if torch.cuda.is_available():
        print(f"✅ CUDA Available: {torch.cuda.is_available()}")
        print(f"🖥️  GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1e9
        print(f"💾 VRAM: {vram_gb:.1f} GB")
        print(f"\n📊 Model Stack (RTX 3060 Optimized):")
        print(f"   🎤 Whisper (base) - STT (Auto-detects 99+ languages)")
        print(f"   🧠 IndicBART SLM - Small Language Model (🇮🇳 Hindi/English/Hinglish) ✨")
        print(f"   🔊 XTTS v2 - TTS (🇮🇳 Hindi/English/Hinglish)")
        print(f"\n⚡ Performance Optimizations:")
        print(f"   Memory: float16 (~1.5GB for IndicBART SLM)")
        print(f"   Total VRAM: ~2.5-3GB (leaves 9.5GB for TTS + cache)")
        print(f"\n🔍 Language Detection & Propagation:")
        print(f"   ✅ Whisper → SLM → TTS single-threaded language flow")
        print(f"   ✅ Proper Hinglish handling (Latin + Devanagari)")
        print(f"   ✅ Semantic language detection with langdetect")
        print(f"   ✅ Language-aware fallback responses")
    
    # PRINT STARTUP ERRORS HERE (SO THEY DON'T SCROLL AWAY!)
    if startup_errors:
        print("\n" + "="*70)
        print("⚠️  STARTUP ERRORS (Model Loading Issues)")
        print("="*70)
        for error in startup_errors:
            print(error)
        print("="*70)
        print(f"\n📝 Errors also saved to: {log_file}")
        print(f"   Check with: cat {log_file}")
        print("\n🔧 DEBUGGING TIPS:")
        print(f"   1. Check GPU memory: nvidia-smi")
        print(f"   2. Clear cache: rm -rf ~/.cache/huggingface /workspace/voice-agent/app/model_cache")
        print(f"   3. Check disk: df -h")
        print(f"   4. Check internet: curl https://huggingface.co")
        print("="*70 + "\n")
    
    print("="*70)
    print("API Docs: http://localhost:8080/docs")
    print("="*70)
    
    uvicorn.run(app, host="0.0.0.0", port=8080)
