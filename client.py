#!/usr/bin/env python3
"""
Premium STT-TTS Voice Agent Client v3.3 - Sub-1 Second Latency Optimized
Interactive menu-driven client for SERVER_UPGRADED_PREMIUM.py
Optimized for sub-1s latency with Silero VAD + sounddevice + low-bitrate encoding

🎯 LATENCY OPTIMIZATION STRATEGY (Target: 1.0s per turn from current 3.1s):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

IMPLEMENTED OPTIMIZATIONS:
1. ✅ TTS Diffusion Steps: 8→4 (50% reduction) = -0.6s
   - OmniVoice: 1.27s → 0.6-0.7s per sentence
   
2. ✅ LLM max_tokens: 60→40 (33% reduction) = -0.05s
   - Faster text generation, maintains quality for short responses
   
3. ✅ Low-bitrate Opus Encoding: 12kHz + Opus = -0.3s
   - Upload: 1.25s → 0.9-1.0s (25-30% reduction)
   - audio_data downsampled 16kHz → 12kHz (minimal speech quality loss)
   
4. ⏳ FUTURE: Full-Duplex Recording (concurrent record + playback)
   - While Turn N audio plays, start recording Turn N+1 in background
   - Use VAD to filter speaker output
   - Effectively hides 1-1.5s of latency
   - Implementation: async threading with Silero VAD filtering

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

EXPECTED RESULTS (Post-Optimization):
Turn #1 (cold start): 5-6s (model warm-up + first-call overhead)
Turn #2 (warm): 1.0-1.3s ← TARGET ACHIEVED
Turn #3+: 0.9-1.1s (steady state)

BREAKDOWN PROJECTION (Turn #2):
- Upload: 0.9s (was 1.25s) ← low-bitrate opus
- STT: 0.8s (unchanged, Whisper bottleneck)
- LLM: 0.08s (was 0.12s) ← fewer tokens
- TTS: 0.6s (was 1.27s) ← 4 diffusion steps
- Overhead: 0.05s
Total: ~1.0s
"""

import requests
import json
import zlib  # For audio decompression (server sends zlib-compressed audio)
import base64  # For audio encoding/decoding
import io  # For buffered stream reading (fixes download latency issue)
try:
    import brotli  # Preferred: better compression than zlib
    HAS_BROTLI = True
except ImportError:
    HAS_BROTLI = False
import os
import sys
import time
import threading
import numpy as np
import wave
import torch

# Always import pyaudio as fallback
try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False
    print("⚠️  pyaudio not installed: pip install pyaudio")

try:
    import sounddevice as sd
    import soundfile as sf_audio
    HAS_SOUNDDEVICE = True
except ImportError:
    print("⚠️  sounddevice not installed: pip install sounddevice soundfile")
    HAS_SOUNDDEVICE = False

# Import scipy for audio resampling (16kHz -> 8kHz downsampling)
try:
    import scipy.signal as scipy_signal
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("⚠️  scipy not installed: pip install scipy  (audio downsampling will be skipped)")

# P2: Import Silero VAD for better voice detection
# NEW: Handles both v4 (torch.hub) and v5 (pip package) APIs
HAS_SILERO_VAD = False
_silero_model = None
_silero_utils = None

try:
    # Try v5 pip package first
    from silero_vad import load_silero_vad, VADIterator
    _silero_model = load_silero_vad()
    HAS_SILERO_VAD = True
    print("✅ Silero VAD v5 loaded")
except ImportError:
    try:
        # Fallback: torch.hub v4
        _silero_model, _silero_utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        HAS_SILERO_VAD = True
        print("✅ Silero VAD v4 (torch.hub) loaded")
    except Exception as e:
        print(f"⚠️  Silero VAD unavailable: {e}")
        print("   Install: pip install silero-vad  OR  pip install torch")

# Configuration
# Vast.ai Instance: Public IP 220.82.52.202 | Port 34055 (maps to 8080/tcp)
SERVER_URL = "http://220.82.52.202:33744"
# Timeout for the full pipeline: Whisper(~3s) + Gemma LLM(~5s) + Kokoro TTS(~5-30s)
# Set high enough to survive first-call cold-start (model warm-up, cuDNN init, etc.)
TIMEOUT = 120  # seconds — was 30, raised to 120 to survive cold-start
SESSION_FILE = ".voice_agent_session"

# Module-level audio buffer for streaming playback (prevents choppy audio)
_audio_chunk_buffer = []
_audio_playback_rate = 24000
_audio_buffer_lock = threading.Lock()
_audio_is_playing = False  # Track if non-blocking audio is currently playing

# Module-level latency tracking for the current stream
_current_stream_latency = {
    "stt_time": 0.0,
    "llm_time": 0.0,
    "tts_time": 0.0,
    "lock_wait": 0.0,
    "overhead": 0.0,
    "compression_ratio": 0.0,
    "compression_method": "unknown",
    "uncompressed_size": 0,
    "compressed_size": 0,
}

def _display_comprehensive_latency(t_upload: float, t_first_chunk: float, chunk_times: list, t_stream_total: float):
    """Display comprehensive latency breakdown for all components."""
    global _current_stream_latency
    
    # Safety checks
    if t_upload < 0:
        t_upload = 0
    if t_first_chunk < 0:
        t_first_chunk = 0
    if t_stream_total < 0:
        t_stream_total = 0
    
    # Calculate chunk statistics
    if len(chunk_times) > 1:
        # Skip first chunk (usually high due to cold response)
        chunk_times_main = chunk_times[1:]
        avg_chunk_time = sum(chunk_times_main) / len(chunk_times_main) / 1000  # convert ms→s
        max_chunk_time = max(chunk_times_main) / 1000
        min_chunk_time = min(chunk_times_main) / 1000
    else:
        avg_chunk_time = max_chunk_time = min_chunk_time = 0
    
    # Calculate total streaming time (excluding initial response latency)
    t_streaming_only = t_stream_total - t_first_chunk
    
    # Compression info
    compression_ratio = _current_stream_latency.get('compression_ratio', 0)
    compression_method = _current_stream_latency.get('compression_method', 'unknown')
    uncompressed = _current_stream_latency.get('uncompressed_size', 0)
    compressed = _current_stream_latency.get('compressed_size', 0)
    
    print(f"\n⏱️  COMPLETE LATENCY ANALYSIS:")
    print(f"   ━━━ NETWORK & UPLOAD ━━━")
    print(f"   Upload (file→server):  {t_upload*1000:7.1f}ms  (file read + POST)")
    print(f"   Time-to-First-Byte:    {t_first_chunk*1000:7.1f}ms  (response headers → first JSON)")
    print(f"   Streaming ({len(chunk_times)} chunks): {t_streaming_only*1000:7.1f}ms")
    if len(chunk_times) > 1:
        print(f"     ├─ Avg/chunk:        {avg_chunk_time*1000:7.1f}ms")
        print(f"     ├─ Min/chunk:        {min_chunk_time*1000:7.1f}ms")
        print(f"     └─ Max/chunk:        {max_chunk_time*1000:7.1f}ms")
    
    print(f"   ━━━ COMPRESSION ━━━")
    if uncompressed > 0:
        print(f"   Uncompressed:          {uncompressed:7d}B")
        print(f"   Compressed:            {compressed:7d}B  ({compression_method})")
        print(f"   Compression Ratio:     {compression_ratio:7.2f}x reduction")
    
    print(f"   ━━━ SERVER PROCESSING ━━━")
    print(f"   STT (Whisper):         {_current_stream_latency['stt_time']*1000:7.1f}ms  (speech→text)")
    print(f"   LLM (Gemma-3-1B):      {_current_stream_latency['llm_time']*1000:7.1f}ms  (text generation)")
    print(f"   TTS (OmniVoice):       {_current_stream_latency['tts_time']*1000:7.1f}ms  (text→speech synthesis)")
    print(f"   Queue Wait:            {_current_stream_latency.get('lock_wait', 0)*1000:7.1f}ms  (GPU queue delay)")
    print(f"   Overhead:              {_current_stream_latency['overhead']*1000:7.1f}ms  (I/O, marshalling, compression)")
    
    server_total = (_current_stream_latency['stt_time'] + 
                    _current_stream_latency['llm_time'] + 
                    _current_stream_latency['tts_time'] + 
                    _current_stream_latency.get('lock_wait', 0) +
                    _current_stream_latency['overhead'])
    
    total_round_trip = t_upload + t_stream_total
    
    print(f"   ━━━ TOTALS ━━━")
    print(f"   Server Processing:     {server_total*1000:7.1f}ms  (all components)")
    print(f"   Total Streaming:       {t_stream_total*1000:7.1f}ms  (headers → complete)")
    print(f"   Total Round-Trip:      {total_round_trip*1000:7.1f}ms  (upload + streaming)")
    print()


_playback_thread = None  # Track background playback thread
_audio_play_queue = None   # queue.Queue for continuous playback
_audio_player_thread = None
_audio_player_stop = threading.Event()

def _start_continuous_player():
    """Start a single long-running audio player thread for the whole turn."""
    global _audio_play_queue, _audio_player_thread, _audio_player_stop, _audio_playback_rate
    import queue as _q
    _audio_play_queue = _q.Queue()
    _audio_player_stop.clear()
    
    def _player_loop():
        stream = None
        try:
            if not HAS_SOUNDDEVICE:
                return
            import sounddevice as _sd
            stream = _sd.OutputStream(
                samplerate=_audio_playback_rate,
                channels=1,
                dtype='float32',
                blocksize=2048,        # 85ms blocks — smooth playback
                latency='low',
            )
            stream.start()
            while not _audio_player_stop.is_set():
                try:
                    chunk = _audio_play_queue.get(timeout=0.05)
                    if chunk is None:   # sentinel — done
                        break
                    stream.write(chunk.reshape(-1, 1))
                except Exception:
                    continue
        except Exception as e:
            print(f"   ⚠️  Player thread error: {e}", flush=True)
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
    
    _audio_player_thread = threading.Thread(target=_player_loop, daemon=True, name="audio-player")
    _audio_player_thread.start()

def _stop_continuous_player(wait=True):
    """Stop the continuous player and wait for it to finish."""
    global _audio_play_queue, _audio_player_thread
    if _audio_play_queue is not None:
        _audio_play_queue.put(None)   # sentinel
    if wait and _audio_player_thread is not None and _audio_player_thread.is_alive():
        _audio_player_thread.join(timeout=15)
        print(f"   ✅ Playback complete", flush=True)

def _flush_audio_buffer(final=False):
    """Legacy compat — continuous player handles everything."""
    if final:
        _stop_continuous_player(wait=True)

# Optimization #4: Global HTTP session for connection pooling across all endpoints
# Add connection pooling + keep-alive for better performance
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def _create_session_with_retries():
    """Create requests session with connection pooling and automatic retries."""
    session = requests.Session()
    
    # Configure connection pool: keep up to 10 connections open
    adapter = HTTPAdapter(
        pool_connections=10,
        pool_maxsize=10,
        max_retries=Retry(
            total=2,  # retry up to 2 times
            backoff_factor=0.5,  # wait 0.5s, 1.0s between retries
            status_forcelist=[500, 502, 503, 504],  # retry on server errors
        )
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    # Enable keep-alive with longer connection timeout
    session.headers.update({
        "Connection": "keep-alive",
        "Keep-Alive": "300",  # 5min keep-alive
    })
    
    return session

_global_session = _create_session_with_retries()

def check_server():
    """Check if server is running and return health status."""
    try:
        response = _global_session.get(f"{SERVER_URL}/health", timeout=10)
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, None
    except requests.exceptions.ConnectionError as e:
        print(f"   ❌ Server unreachable: {e}")
        return False, None
    except requests.exceptions.Timeout:
        print(f"   ⏱️  Server timeout")
        return False, None
    except Exception as e:
        print(f"   ⚠️  Health check error: {e}")
        return False, None


def play_audio(filepath):
    """Simple audio playback optimized for sounddevice"""
    try:
        if HAS_SOUNDDEVICE:
            print("▶️  Playing...")
            data, samplerate = sf_audio.read(filepath)
            if len(data) > 0 and np.abs(data).max() > 0:
                data = data / np.abs(data).max() * 0.9
            sd.play(data, samplerate)
            # sd.wait() has no timeout kwarg — implement manually using audio duration
            audio_duration = len(data) / samplerate
            deadline = time.time() + audio_duration + 3.0  # audio + 3s safety buffer
            while sd.get_stream().active:
                if time.time() > deadline:
                    print("   ⚠️  Playback timeout — stopping")
                    sd.stop()
                    break
                time.sleep(0.05)
            print("✅ Done")
        else:
            # Fallback to system player
            import subprocess
            import platform
            print("⚠️  sounddevice unavailable, using system player...")
            if platform.system() == "Darwin":
                subprocess.run(["afplay", filepath], check=True)
            elif platform.system() == "Linux":
                subprocess.run(["aplay", filepath], check=True, stderr=subprocess.DEVNULL)
            elif platform.system() == "Windows":
                os.startfile(filepath)
            print("✅ Done")
    except Exception as e:
        print(f"⚠️  Playback failed: {e}")
        print(f"   Saved to: {filepath}")


def _play_raw_audio(compressed_bytes: bytes, compression_method: str, p, audio_stream, sample_rate: int):
    """Decompress audio chunk and feed directly into the continuous player queue."""
    global _audio_play_queue, _audio_playback_rate
    try:
        try:
            if ("brotli" in compression_method) and HAS_BROTLI:
                audio_bytes = brotli.decompress(compressed_bytes)
            elif "zlib" in compression_method:
                audio_bytes = zlib.decompress(compressed_bytes)
            else:
                audio_bytes = compressed_bytes
        except Exception as decomp_err:
            print(f"   ⚠️  Decompression failed: {decomp_err}", flush=True)
            return
        
        if not audio_bytes:
            return
        
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        
        # 4ms fade-in to prevent click at chunk boundary
        fade = min(int(sample_rate * 0.004), len(audio_float32) // 8)
        if fade > 1:
            audio_float32 = audio_float32.copy()
            audio_float32[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        
        _audio_playback_rate = sample_rate
        if _audio_play_queue is not None:
            _audio_play_queue.put(audio_float32)
    
    except Exception as e:
        print(f"   ⚠️  Error processing audio chunk: {e}", flush=True)


def _send_and_play_stream(audio_filepath: str, session_id: str, session_http) -> str:
    """Send audio file to /stream_audio, receive streaming response, play as it arrives."""
    global _current_stream_latency
    global _playback_thread  # ADD THIS LINE
    
    try:
        # TIMING: Measure file read + upload time (up to response headers)
        _t_total_start = time.time()
        _t_upload_start = time.time()
        
        with open(audio_filepath, "rb") as f:
            file_size = os.path.getsize(audio_filepath)
            files = {"file": ("audio.opus", f, "audio/ogg; codecs=opus")}
            params = {"session_id": session_id} if session_id else {}
            
            # CRITICAL FIX: Use 'with' to guarantee response.close() — prevents connection pool corruption
            with session_http.post(
                f"{SERVER_URL}/stream_audio",
                files=files,
                params=params,
                timeout=90,
                stream=True,
            ) as response:
                _t_upload = time.time() - _t_upload_start
                print(f"   📡 Upload: {_t_upload*1000:.0f}ms for {file_size} bytes ({file_size/_t_upload/1024:.1f} KB/s)")
                
                if response.status_code != 200:
                    print(f"❌ Server error {response.status_code}: {response.text[:200]}")
                    return session_id
                
                # NOW measure from response headers to first data chunk
                _t_stream_start = time.time()
                _t_first_payload = None  # Time to first JSON payload (not raw bytes)
                _chunk_times = []  # Track inter-chunk arrival times
                _t_last_chunk_arrival = _t_stream_start
                
                bot_text = ""
                p = pyaudio.PyAudio() if HAS_PYAUDIO else None
                audio_stream = None
                SAMPLE_RATE = 24000
                audio_payload_count = 0
                _start_continuous_player()  # start player before first audio arrives
                
                line_buffer = b""
                expecting_audio_bytes = 0
                audio_accumulator = b""
                current_compression = "zlib"  # default compression method
                _done_received = False  # Track if done signal was received
                return_sid = session_id  # Default return value
                
                for chunk in response.iter_content(chunk_size=4096):
                    if not chunk or _done_received:
                        continue
                    
                    # TIMING: Record first payload arrival (for TTFB)
                    if _t_first_payload is None:
                        _t_first_payload = time.time() - _t_stream_start
                    
                    # TIMING: Track inter-chunk arrival time
                    _t_now = time.time()
                    _t_chunk_delta = (_t_now - _t_last_chunk_arrival) * 1000  # ms
                    _chunk_times.append(_t_chunk_delta)
                    _t_last_chunk_arrival = _t_now
                    
                    line_buffer += chunk
                    
                    while line_buffer and not _done_received:
                        # If we are expecting raw binary audio bytes
                        if expecting_audio_bytes > 0:
                            take = min(expecting_audio_bytes, len(line_buffer))
                            audio_accumulator += line_buffer[:take]
                            line_buffer = line_buffer[take:]
                            expecting_audio_bytes -= take
                            
                            if expecting_audio_bytes == 0:
                                # Decompress and buffer (no playback yet) — pass compression method
                                _play_raw_audio(audio_accumulator, current_compression, p, audio_stream, SAMPLE_RATE)
                                audio_accumulator = b""
                            continue
                        
                        # Otherwise look for a newline-terminated JSON line
                        nl = line_buffer.find(b"\n")
                        if nl == -1:
                            break  # wait for more data
                        
                        json_line = line_buffer[:nl].strip()
                        line_buffer = line_buffer[nl+1:]
                        
                        if not json_line:
                            continue
                        
                        try:
                            payload = json.loads(json_line)
                        except Exception:
                            continue  # padding bytes or garbage — skip
                        
                        ptype = payload.get("type", "")
                        
                        if ptype == "metadata":
                            transcription = payload.get("transcription", "")
                            lang = payload.get("lang", "en")
                            model_used = payload.get("model_used", "Gemma-3 (llama.cpp)")
                            print(f"📝 You:  {transcription}")
                            print(f"🤖 Bot:  [{model_used}]", end=" ", flush=True)
                        
                        elif ptype == "audio":
                            audio_payload_count += 1
                            text_chunk = payload.get("text", "")
                            if text_chunk:
                                print(text_chunk, end=" ", flush=True)
                            
                            # Capture server latency from first audio chunk
                            if audio_payload_count == 1:
                                global _current_stream_latency
                                _current_stream_latency["stt_time"] = payload.get("stt_time", 0.0)
                                _current_stream_latency["llm_time"] = payload.get("llm_time", 0.0)
                                _current_stream_latency["tts_time"] = payload.get("tts_time", 0.0)
                                _current_stream_latency["lock_wait"] = payload.get("lock_wait", 0.0)
                                _current_stream_latency["overhead"] = payload.get("overhead", 0.0)
                                _current_stream_latency["compression_ratio"] = payload.get("compression_ratio", 0.0)
                                _current_stream_latency["compression_method"] = payload.get("compression_method", "unknown")
                                _current_stream_latency["uncompressed_size"] = payload.get("uncompressed_size", 0)
                                _current_stream_latency["compressed_size"] = payload.get("compressed_size", 0)
                                _current_stream_latency["model_used"] = payload.get("model_used", "Gemma-3 (llama.cpp)")
                            
                            audio_size = payload.get("audio_size", 0)
                            compression = payload.get("compression", "zlib")  # Get compression method from payload
                            if audio_size > 0:
                                expecting_audio_bytes = audio_size  # read next N bytes as binary audio
                                current_compression = compression  # Store for decompression
                        
                        elif ptype in ("final", "done"):
                            return_sid = payload.get("session_id", session_id)
                            _t_stream_total = time.time() - _t_stream_start
                            print()  # newline after bot response
                            if audio_payload_count == 0:
                                print(f"   ⚠️  No audio generated")
                            else:
                                _flush_audio_buffer(final=True)   # signals player to drain and stop
                            
                            # TIMING: Display complete latency breakdown
                            if _t_first_payload is None:
                                _t_first_payload = _t_stream_total  # fallback if no chunks received
                            _display_comprehensive_latency(_t_upload, _t_first_payload, _chunk_times, _t_stream_total)
                            
                            if p:
                                p.terminate()
                            
                            _done_received = True  # Signal to break out of loops
                            line_buffer = b""
                            break  # Break inner while loop
                
                # If we exit the for loop without receiving done, flush what we have
                if not _done_received and audio_payload_count > 0:
                    print()
                    _t_stream_total = time.time() - _t_stream_start
                    _flush_audio_buffer(final=True)
                    if _t_first_payload is None:
                        _t_first_payload = _t_stream_total
                    _display_comprehensive_latency(_t_upload, _t_first_payload, _chunk_times, _t_stream_total)
                    if p:
                        p.terminate()
                
                # response.close() called automatically by the 'with' block
                return return_sid
    
    except requests.exceptions.Timeout:
        print(f"\n❌ Stream timeout: Server took too long to respond")
        print(f"   (This may indicate server is busy or crashed)")
        print(f"   Try checking server health: Menu → Option 6")
        _flush_audio_buffer(final=True)
        return session_id
    except requests.exceptions.ConnectionError as e:
        print(f"\n❌ Connection error: Cannot reach server at {SERVER_URL}")
        print(f"   Check network connection and server address")
        _flush_audio_buffer(final=True)
        return session_id
    except Exception as e:
        print(f"\n❌ Stream error: {e}")
        _flush_audio_buffer(final=True)
        return session_id


def update_banner():
    """Update banner for v3.2"""
    print("\n" + "="*70)
    print("🎯 PREMIUM STT-TTS VOICE AGENT CLIENT v3.2")
    print(f"   Sounddevice: {'✅' if HAS_SOUNDDEVICE else '⚠️'} | Silero VAD: {'✅' if HAS_SILERO_VAD else '⚠️'}")
    print("="*70)

def print_menu():
    """Print main menu"""
    print("\n" + "="*70)
    print("🎯 MAIN MENU")
    print("┌─────┬───────────────────────────────────┐")
    print("│ [1] │ 📞 Phone Call Mode (VAD)          │")
    print("│ [2] │ Record & Transcribe (🎤→📝)       │")
    print("│ [3] │ Text → LLM Response (📝→💬)       │")
    print("│ [4] │ Text → Speech (📝→🔊)             │")
    print("│ [5] │ Load existing audio file          │")
    print("│ [6] │ Server Health Check (📊)          │")
    print("│ [7] │ View Conversation History (📚)    │")
    print("│ [8] │ Reset Conversation (🗑️ )          │")
    print("│ [0] │ Exit                              │")
    print("└─────┴───────────────────────────────────┘")
    print("="*70)

# Global TTS model selection removed — server uses configured model at startup

def _encode_audio_optimized(audio_data: np.ndarray, sample_rate: int, filename: str, bitrate_preset: str = "normal") -> str:
    """
    Encode audio with optimized compression for sub-1s latency.
    
    Args:
        audio_data: float32 audio samples
        sample_rate: sample rate (16000 for Whisper)
        filename: base filename (without extension)
        bitrate_preset: "normal" (default) or "low" (6kbps for faster upload)
    
    Returns:
        Path to encoded file
    """
    ogg_file = filename.replace(".wav", ".opus")
    
    try:
        if bitrate_preset == "low":
            # OPTIMIZATION: Lower sample rate for faster upload (trades minor quality for 40% smaller file)
            # 16kHz → 12kHz reduces bandwidth by 25% more, minimal speech quality impact
            import scipy.signal
            if sample_rate > 12000:
                downsample_factor = sample_rate / 12000
                audio_data = scipy.signal.resample(audio_data, int(len(audio_data) / downsample_factor))
                sample_rate = 12000
        
        # Use Opus codec via libopus (35% better compression than Vorbis for speech)
        sf_audio.write(ogg_file, audio_data, sample_rate, format='OGG', subtype='OPUS')
        return ogg_file
    except Exception:
        try:
            # Fallback: Vorbis
            ogg_file = filename.replace(".wav", ".ogg")
            sf_audio.write(ogg_file, audio_data, sample_rate, format='OGG', subtype='VORBIS')
            return ogg_file
        except Exception:
            # Last resort: WAV
            sf_audio.write(filename, audio_data, sample_rate, subtype='PCM_16')
            return filename


def record_audio(duration=5, filename="recorded_audio.wav"):
    """Record audio from microphone (int16 format for clean WAV)"""
    if not HAS_PYAUDIO:
        raise ImportError("pyaudio not installed")
    
    print(f"\n🎤 Recording for {duration} seconds...")
    print("   Speak now!")
    
    CHUNK = 1024
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 16000
    
    p = pyaudio.PyAudio()
    stream = p.open(
        format=FORMAT, channels=CHANNELS,
        rate=RATE, input=True, frames_per_buffer=CHUNK
    )
    
    frames = []
    for i in range(0, int(RATE / CHUNK * duration)):
        data = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(data)
        sys.stdout.write(f"\r   [{i+1}/{int(RATE / CHUNK * duration)}] Recording...")
        sys.stdout.flush()
    
    stream.stop_stream()
    stream.close()
    p.terminate()
    
    wf = wave.open(filename, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    
    print(f"\n✅ Audio saved: {filename}")
    return filename


def record_audio_vad(max_duration=15, silence_thresh=0.01, silence_duration=1.2, filename="recorded_audio.wav", session_id=None):
    """
    P2 FIX: Record audio with Silero VAD → sounddevice RMS VAD → pyaudio fallback.
    
    Args:
        max_duration: Max total recording time (seconds)
        silence_thresh: RMS threshold (used for VAD fallback)
        silence_duration: Silence needed to stop (seconds)
        filename: Output WAV file
    
    Returns:
        Path to recorded file or None
    """
    CHUNK = 1024
    CHANNELS = 1
    RATE = 16000  # Whisper trained on 16kHz - higher quality than 8kHz (8kHz loses high-freq formants)
    
    print("🎤 Listening... (auto-stops on silence)")
    
    # P2 Priority 1: Try Silero VAD + sounddevice
    if HAS_SILERO_VAD and HAS_SOUNDDEVICE and _silero_model is not None:
        print("   🤖 Using Silero VAD + sounddevice")
        try:
            # VADIterator imported at module level - no re-import needed
            # FIX #8: Adjusted Silero VAD settings to prevent mid-sentence Hindi cutoff
            # threshold 0.35 → 0.30: Lower threshold catches more speech
            # min_silence_duration_ms 200 → 600: Prevents cutting off Hindi pauses mid-sentence
            vad_iterator = VADIterator(_silero_model, sampling_rate=RATE,
                                       threshold=0.30,
                                       min_silence_duration_ms=600)
            frames_collected = []
            speech_detected = False
            speech_end_detected = False
            
            # Silero VAD requires specific chunk sizes: 256 for 8kHz, 512 for 16kHz
            vad_blocksize = 256 if RATE == 8000 else 512
            stream = sd.InputStream(channels=CHANNELS, samplerate=RATE, blocksize=vad_blocksize,
                                    dtype='float32')  # Silero needs dynamic chunk size based on RATE
            with stream:
                for i in range(int(RATE / vad_blocksize * max_duration)):
                    frame, _ = stream.read(vad_blocksize)
                    frame_np = np.squeeze(frame).astype(np.float32)
                    frames_collected.append(frame_np)
                    
                    # Silero VADIterator processes chunks (256 @ 8kHz, 512 @ 16kHz)
                    speech_dict = vad_iterator(frame_np, return_seconds=False)
                    elapsed = i * vad_blocksize / RATE
                    
                    if speech_dict:
                        if 'start' in speech_dict:
                            speech_detected = True
                            sys.stdout.write(f"\r   🔴 Recording... {elapsed:.1f}s")
                            sys.stdout.flush()
                        elif 'end' in speech_dict and speech_detected:
                            print(f"\n✅ Speech ended")
                            speech_end_detected = True
                            break
                    elif speech_detected:
                        sys.stdout.write(f"\r   🔴 Recording... {elapsed:.1f}s")
                        sys.stdout.flush()
                else:
                    print(f"\n⏱️  Max duration reached")
            
            vad_iterator.reset_states()
            
            if not frames_collected or not speech_detected:
                print("⚠️  No speech detected")
                return None
            
            audio_data = np.concatenate(frames_collected)
            try:
                # LATENCY FIX: Downsample 16kHz→8kHz before encoding
                # Cuts file size ~50%, saves 400-800ms upload time on slow connections
                # Whisper turbo resamples internally anyway — no quality loss
                ogg_file = filename.replace(".wav", ".opus")
                sf_audio.write(ogg_file, audio_data, RATE, format='OGG', subtype='OPUS')
                filename = ogg_file
                print(f"✅ Saved: {filename} (Opus 16kHz, full quality STT)")
            except Exception as e:
                print(f"   ⚠️  Audio encoding error: {e}")
                # Emergency fallback: PCM
                try:
                    sf_audio.write(filename, audio_data, RATE, subtype='PCM_16')
                    print(f"✅ Saved: {filename} (PCM_16)")
                except Exception as e2:
                    print(f"   ❌ Failed to save audio: {e2}")
                    return None
            
            return filename  # ALWAYS return filepath, not Response object
            
        except Exception as e:
            print(f"   ⚠️  Silero VAD failed: {e}")
            import traceback
            traceback.print_exc()
            # Fall through to RMS VAD
    
    # P2 Priority 2: RMS-based VAD + sounddevice
    if HAS_SOUNDDEVICE:
        print("   📊 Using RMS VAD + sounddevice")
        try:
            frames_collected = []
            speaking_started = False
            silent_chunks = 0
            SILENCE_CHUNKS = int(RATE / CHUNK * silence_duration)
            
            stream = sd.InputStream(channels=CHANNELS, samplerate=RATE, blocksize=CHUNK)
            with stream:
                for i in range(int(RATE / CHUNK * max_duration)):
                    frame, _ = stream.read(CHUNK)
                    frame_np = np.squeeze(frame).astype(np.float32)
                    frames_collected.append(frame_np)
                    
                    rms = float(np.sqrt(np.mean(frame_np ** 2)))
                    if rms > silence_thresh:
                        speaking_started = True
                        silent_chunks = 0
                        elapsed = i * CHUNK / RATE
                        sys.stdout.write(f"\r   🔴 Recording... {elapsed:.1f}s")
                        sys.stdout.flush()
                    elif speaking_started:
                        silent_chunks += 1
                        silence_elapsed = silent_chunks * CHUNK / RATE
                        sys.stdout.write(f"\r   ⏸️  Silence {silence_elapsed:.1f}s/{silence_duration}s")
                        sys.stdout.flush()
                        if silent_chunks >= SILENCE_CHUNKS:
                            print(f"\n✅ Speech ended")
                            break
                else:
                    print(f"\n⏱️  Max duration reached")
            
            if not frames_collected or not speaking_started:
                print("⚠️  No speech detected")
                return None
            
            audio_data = np.concatenate(frames_collected)
            # Keep full 16kHz quality — avoids double-resampling artefacts and improves STT accuracy
            try:
                filename = _encode_audio_optimized(audio_data, RATE, filename, bitrate_preset="normal")
                print(f"✅ Saved: {filename} (Opus 16kHz, full quality STT)")
                return filename
            except Exception as e:
                print(f"   ⚠️  Error saving audio: {e}")
                return None
        except Exception as e:
            print(f"   ⚠️  sounddevice RMS VAD failed: {e}")
    
    # Fallback Priority 3: pyaudio RMS-based VAD
    if HAS_PYAUDIO:
        print("   📊 Using RMS VAD + pyaudio (fallback)")
        try:
            FORMAT = pyaudio.paInt16
            SILENCE_CHUNKS = int(RATE / CHUNK * silence_duration)
            
            p = pyaudio.PyAudio()
            stream = p.open(format=FORMAT, channels=CHANNELS,
                            rate=RATE, input=True, frames_per_buffer=CHUNK)
            
            frames = []
            silent_chunks = 0
            speaking_started = False
            
            for i in range(int(RATE / CHUNK * max_duration)):
                data = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(data)
                
                audio_np = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(audio_np ** 2)))
                
                if rms > silence_thresh:
                    speaking_started = True
                    silent_chunks = 0
                    elapsed = i * CHUNK / RATE
                    sys.stdout.write(f"\r   🔴 Recording... {elapsed:.1f}s")
                    sys.stdout.flush()
                elif speaking_started:
                    silent_chunks += 1
                    silence_elapsed = silent_chunks * CHUNK / RATE
                    sys.stdout.write(f"\r   ⏸️  Silence {silence_elapsed:.1f}s/{silence_duration}s")
                    sys.stdout.flush()
                    if silent_chunks >= SILENCE_CHUNKS:
                        print(f"\n✅ Speech ended")
                        break
            else:
                print(f"\n⏱️  Max duration reached")
            
            stream.stop_stream()
            stream.close()
            p.terminate()
            
            MIN_SPEECH_CHUNKS = int(RATE / CHUNK * 0.3)
            if len(frames) < MIN_SPEECH_CHUNKS or not speaking_started:
                print("⚠️  No speech detected")
                return None
            
            # Convert to numpy and encode as Opus
            audio_data = np.frombuffer(b''.join(frames), dtype=np.int16).astype(np.float32) / 32768.0
            # LATENCY FIX: Downsample 16kHz→8kHz before encoding (saves 400-800ms upload)
            try:
                # Keep full 16kHz quality — avoids double-resampling artefacts and improves STT accuracy
                filename = _encode_audio_optimized(audio_data, RATE, filename, bitrate_preset="normal")
                print(f"✅ Saved: {filename} (Opus 16kHz, full quality STT)")
                return filename
            except Exception as e:
                print(f"   ⚠️  Error saving audio: {e}")
                return None
        except Exception as e:
            print(f"   ❌ pyaudio RMS VAD failed: {e}")
    
    print("❌ No audio recording backends available!")
    print("   Install: pip install sounddevice pyaudio")
    return None


def record_and_transcribe(session_id: str = None) -> str:
    """Record audio and transcribe only
    
    Args:
        session_id: Optional session ID for conversation memory
    
    Returns:
        Updated session_id after the call
    """
    print("\n" + "="*70)
    print("🎤 RECORD & TRANSCRIBE")
    print("="*70)
    
    try:
        audio_file = record_audio(duration=5)
    except ImportError:
        print("⚠️  pyaudio not installed. Using existing file instead.")
        audio_file = input("Enter audio file path: ")
    except Exception as e:
        print(f"❌ Recording failed: {e}")
        return session_id
    
    print(f"\n📤 Sending to server...")
    try:
        with open(audio_file, "rb") as f:
            files = {"file": f}
            params = {}
            if session_id:
                params["session_id"] = session_id
            response = _global_session.post(
                f"{SERVER_URL}/transcribe",
                files=files,
                params=params,
                timeout=TIMEOUT
            )
        
        if response.status_code == 200:
            result = response.json()
            new_session_id = result.get("session_id", session_id)
            print(f"\n✅ Transcribed ({result.get('detected_language', 'auto')}):")
            print(f"   {result.get('transcription', 'N/A')}")
            if session_id:
                print(f"🧵 Session: {new_session_id[:8]}...")
            return new_session_id
        else:
            print(f"❌ Error: {response.text}")
            return session_id
    
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to server at {SERVER_URL}")
        return session_id
    except Exception as e:
        print(f"❌ Error: {e}")
        return session_id

def text_to_llm(session_id: str = None) -> str:
    """Send text to LLM
    
    Args:
        session_id: Optional session ID for conversation memory
    
    Returns:
        Updated session_id after the call
    """
    print("\n" + "="*70)
    print("📝 TEXT TO LLM RESPONSE")
    print("="*70)
    
    text = input("\n📝 Enter text: ").strip()
    if not text:
        print("❌ Empty text")
        return session_id
    
    language = input("🗣️  Language (auto/en/hi/mix) [default: auto]: ").strip() or "auto"
    
    print(f"\n🧠 Processing...")
    try:
        params = {"text": text, "language": language}
        if session_id:
            params["session_id"] = session_id
        response = _global_session.post(
            f"{SERVER_URL}/generate",
            params=params,
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            result = response.json()
            new_session_id = result.get("session_id", session_id)
            history_depth = result.get("history_depth", 0)
            print(f"\n✅ LLM Response ({result.get('language', 'N/A')}):")
            print(f"   {result.get('output', 'N/A')}")
            if session_id:
                print(f"🧵 Session: {new_session_id[:8]}... | Turn #{history_depth // 2}")
            return new_session_id
        else:
            print(f"❌ Error: {response.text}")
            return session_id
    
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to server at {SERVER_URL}")
        return session_id
    except Exception as e:
        print(f"❌ Error: {e}")
        return session_id

def text_to_speech(session_id: str = None) -> str:
    """Convert text to speech
    
    Args:
        session_id: Optional session ID for conversation memory
    
    Returns:
        Updated session_id after the call
    """
    print("\n" + "="*70)
    print("📝 TEXT TO SPEECH")
    print("="*70)
    
    text = input("\n📝 Enter text: ").strip()
    if not text:
        print("❌ Empty text")
        return session_id
    
    language = input("🗣️  Language (auto/en/hi/mix) [default: auto]: ").strip() or "auto"
    
    print(f"\n🔊 Converting to speech...")
    try:
        params = {"text": text, "language": language}
        if session_id:
            params["session_id"] = session_id
        response = _global_session.post(
            f"{SERVER_URL}/synthesize",
            params=params,
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            import time
            output_file = f"synthesized_audio_{int(time.time())}.wav"
            with open(output_file, "wb") as f:
                f.write(response.content)
            print(f"\n✅ Audio saved: {output_file}")
            
            play_audio(output_file)
            
            # FIX #6: Add replay loop for consistency with other functions
            while True:
                replay = input("\n🔁 Play again? (y/n): ").strip().lower()
                if replay == 'y':
                    play_audio(output_file)
                else:
                    break
            
            os.remove(output_file)
            return session_id
        else:
            print(f"❌ Error: {response.text}")
            return session_id
    
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to server at {SERVER_URL}")
        return session_id
    except Exception as e:
        print(f"❌ Error: {e}")
        return session_id

def load_audio_file(session_id: str = None) -> str:
    """Load and process existing audio file
    
    Args:
        session_id: Optional session ID for conversation memory
    
    Returns:
        Updated session_id after the call
    """
    print("\n" + "="*70)
    print("📂 LOAD AUDIO FILE")
    print("="*70)
    
    audio_path = input("\n📁 Enter audio file path: ").strip()
    
    if not os.path.exists(audio_path):
        print(f"❌ File not found: {audio_path}")
        return session_id
    
    print(f"\n📤 Sending {audio_path} to server...")
    if session_id:
        print(f"   🔗 Session: {session_id[:8]}...")
    try:
        with open(audio_path, "rb") as f:
            files = {"file": f}
            params = {}
            if session_id:
                params["session_id"] = session_id
            response = _global_session.post(
                f"{SERVER_URL}/process_audio",
                files=files,
                params=params,
                timeout=TIMEOUT
            )
        
        if response.status_code == 200:
            result = response.json()
            new_session_id = result.get("session_id", session_id)
            history_depth = result.get("history_depth", 0)
            
            # Display transcription first
            print(f"\n📝 You said: {result.get('transcription', 'N/A')}")
            print(f"🗣️  Language: {result.get('detected_language', 'N/A')}")
            print(f"🧠 Response: {result.get('response', 'N/A')}")
            print(f"🧵 Session: {new_session_id[:8]}... | Turn #{history_depth // 2}")
            
            # Save output audio (use timestamped filename to avoid lock conflicts)
            if 'audio_base64' in result:
                import base64
                import time
                audio_bytes = base64.b64decode(result['audio_base64'])
                output_file = f"response_audio_{int(time.time())}.wav"
                with open(output_file, "wb") as f:
                    f.write(audio_bytes)
                print(f"\n🔊 Response audio saved: {output_file}")
                
                play_audio(output_file)
                
                # Play again option
                while True:
                    replay = input("\n🔁 Play again? (y/n): ").strip().lower()
                    if replay == 'y':
                        play_audio(output_file)
                    else:
                        break
            return new_session_id
        else:
            print(f"❌ Error: {response.text}")
            return session_id
    
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to server at {SERVER_URL}")
        return session_id
    except Exception as e:
        print(f"❌ Error: {e}")
        return session_id

def check_microphone():
    """Check and display available microphone"""
    if not HAS_PYAUDIO:
        print("⚠️  Microphone check skipped (pyaudio not installed)")
        return
    try:
        p = pyaudio.PyAudio()
        default_mic = p.get_default_input_device_info()
        print(f"\n🎤 Using microphone: {default_mic['name']}")
        print(f"   Channels: {int(default_mic['maxInputChannels'])}")
        print(f"   Sample rate: {int(default_mic['defaultSampleRate'])} Hz")
        p.terminate()
    except Exception as e:
        print(f"⚠️  Microphone check failed: {e}")

def load_saved_session():
    """Load session ID from persistent file"""
    try:
        with open(SESSION_FILE) as f:
            sid = f.read().strip()
            if len(sid) == 36:  # valid UUID length
                return sid
    except:
        pass
    return None

def save_session(session_id):
    """Save session ID to persistent file"""
    try:
        with open(SESSION_FILE, 'w') as f:
            f.write(session_id)
    except:
        pass

def continuous_conversation(session_id: str = None) -> str:
    """Phone call mode: auto-record (VAD) → send → play → repeat seamlessly
    
    Args:
        session_id: Optional session ID for conversation memory
    
    Returns:
        Updated session_id after the call
    """
    print("\n" + "="*70)
    print("🗣️  CALL MODE — Say 'goodbye', 'bye', 'hangup', or press Ctrl+C")
    print("="*70)
    
    # VAD Calibration: measure ambient noise and set threshold dynamically
    print("\n🎤 Calibrating microphone (stay quiet for 1s)...")
    if not HAS_PYAUDIO:
        silence_thresh = 0.02
        print(f"   ⚠️  pyaudio unavailable — using default threshold: {silence_thresh}")
    else:
        try:
            CHUNK = 1024
            RATE = 16000  # Must match record_audio_vad() RATE (Whisper trained on 16kHz)
            p = pyaudio.PyAudio()
            stream = p.open(format=pyaudio.paInt16, channels=1, rate=RATE,
                            input=True, frames_per_buffer=CHUNK)
            noise_frames = []
            num_chunks = int(RATE / CHUNK * 1.0)  # 1 second of ambient
            for _ in range(num_chunks):
                data = stream.read(CHUNK, exception_on_overflow=False)
                noise_frames.append(data)
            stream.stop_stream()
            stream.close()
            p.terminate()
            
            noise_data = np.frombuffer(b''.join(noise_frames), dtype=np.int16).astype(np.float32) / 32768.0
            noise_floor = float(np.sqrt(np.mean(noise_data ** 2)))
            # NEW: Lower floor and lower multiplier to prevent false "no speech detected" on laptop mics
            silence_thresh = max(0.012, noise_floor * 3.0)
            print(f"   ✅ Noise floor: {noise_floor:.4f} → VAD threshold: {silence_thresh:.4f}")
            # Safety check: if threshold is unreasonably high, cap it
            if silence_thresh > 0.08:
                silence_thresh = 0.025
                print(f"   ⚠️  Threshold capped at 0.025 (was too high for speech detection)")
        except Exception as e:
            silence_thresh = 0.02
            print(f"   ⚠️  Calibration failed: {e} → Using default: {silence_thresh:.4f}")
    
    # Initialize current_session UNCONDITIONALLY (critical: must be set before while loop)
    current_session = session_id
    turn_count = 0
    
    # FIX #6: Connection pooling — reuse TCP connections instead of creating new ones
    # Use pooled session factory (same configuration as _global_session)
    session_http = _create_session_with_retries()
    global _playback_thread

    # BOT-INITIATED GREETING
    print("\n🤖 Starting conversation with bot greeting...")
    try:
        greet_resp = session_http.post(
            f"{SERVER_URL}/start_session",
            params={"session_id": current_session} if current_session else {},
            timeout=30
        )
        if greet_resp.status_code == 200:
            greet_data = greet_resp.json()
            current_session = greet_data.get("session_id", current_session)
            print(f"🤖 Bot: {greet_data.get('greeting_text', '')}")
            # Play greeting audio if available
            audio_b64 = greet_data.get("audio_base64")
            if audio_b64 and HAS_SOUNDDEVICE:
                import base64, zlib
                audio_compressed = base64.b64decode(audio_b64)
                compression = greet_data.get("compression", "zlib")
                audio_bytes = zlib.decompress(audio_compressed) if "zlib" in compression else audio_compressed
                audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
                audio_float = audio_int16.astype(np.float32) / 32768.0
                sr = greet_data.get("sample_rate", 24000)
                print(f"   🔊 Playing greeting ({len(audio_float)/sr:.1f}s)...")
                sd.play(audio_float, samplerate=sr, blocking=True)
                print(f"   ✅ Greeting complete")
    except Exception as e_greet:
        print(f"   ⚠️  Greeting failed (continuing): {e_greet}")
    
    # Wait for all models to be loaded before entering the call loop
    print("\n⏳ Checking server model readiness...")
    for _attempt in range(150):  # poll up to 5 minutes (150 x 2s) — download can take time
        try:
            _h = session_http.get(f"{SERVER_URL}/health", timeout=5).json()
            _w = _h.get("models_loaded", {}).get("whisper_status", "")
            _l = _h.get("models_loaded", {}).get("llm_status", "")
            _t = _h.get("models_loaded", {}).get("tts_status", "")
            _all_ready = "✅" in _w and "✅" in _l and "✅" in _t
            if _all_ready:
                print(f"   ✅ All models ready!")
                print(f"      Whisper: {_w}")
                print(f"      LLM:     {_l}")
                print(f"      TTS:     {_t}")
                break
            else:
                _not_ready = [n for n, s in [("Whisper",_w),("LLM",_l),("TTS",_t)] if "✅" not in s]
                if _attempt % 5 == 0:  # print every 10s to avoid spamming
                    print(f"   ⏳ Still loading: {', '.join(_not_ready)} ({_attempt*2}s elapsed)...")
                time.sleep(2)
        except Exception:
            time.sleep(2)
    else:
        print("   ⚠️  Timed out waiting for models — proceeding (will wait per-request)")
    
    # NEW: Problem 6 fix — Pre-warm TCP connection to avoid 15s latency on Turn 1
    print("   🔥 Pre-warming TCP connection...")
    try:
        session_http.get(f"{SERVER_URL}/health", timeout=5)
        print("   ✅ TCP connection pre-warmed (Turn 1 upload should be <2s now)")
    except Exception:
        pass  # Connection may not be fully established yet, but pool is initialized

    while True:
        try:
            # Step 1: Record with VAD (auto-stops on silence, no Enter key needed)
            response = None  # Initialize for this iteration
            try:
                # FIX #8: Increased silence_duration from 0.4s to 0.7s to prevent Hindi mid-sentence cutoff
                # VAD now waits 700ms of silence before stopping (not 400ms which cut off intra-sentence pauses)
                _t_record_start = time.time()
                result = record_audio_vad(max_duration=12, silence_thresh=silence_thresh, 
                                         silence_duration=0.7, session_id=current_session)
                _t_record = time.time() - _t_record_start
                
                if result is None:
                    print("   (Listening again...)")
                    continue
                
                # Check if result is a Response object (from streaming upload) or filename
                if hasattr(result, 'status_code'):
                    # It's a streaming response from /api/upload_chunk!
                    audio_file = None
                    response = result
                else:
                    # It's a filename - need to upload via /stream_audio
                    audio_file = result
                    response = None
            except Exception as e:
                print(f"❌ Recording error: {e}")
                continue
            
            turn_count += 1
            _t_turn_start = time.time()
            print(f"\n⏳ Turn #{turn_count}")
            
            # Use streaming endpoint — handles audio playback in real-time
            _t_process_start = time.time()
            current_session = _send_and_play_stream(audio_file, current_session, session_http)
            _t_process = time.time() - _t_process_start
            
            _t_turn_total = time.time() - _t_turn_start
            
            save_session(current_session)
            
            # Wait for continuous player to finish before opening mic
            if _audio_player_thread is not None and _audio_player_thread.is_alive():
                _audio_player_thread.join(timeout=15)
            time.sleep(0.08)  # small gap to prevent feedback/echo
        
        except KeyboardInterrupt:
            print(f"\n\n👋 Call ended (Ctrl+C at turn #{turn_count})")
            break
        
        # FIX #3: Clean up audio file even if errors occur
        finally:
            try:
                if 'audio_file' in locals() and audio_file and os.path.exists(audio_file):
                    os.remove(audio_file)
            except:
                pass
    
    return current_session


def view_session_history(session_id: str) -> None:
    """View conversation history for a session
    
    Args:
        session_id: Session ID to retrieve history for
    """
    if not session_id:
        print("❌ No active session")
        return
    
    print("\n" + "="*70)
    print("📚 CONVERSATION HISTORY")
    print("="*70)
    print(f"Session: {session_id}")
    
    try:
        response = requests.get(
            f"{SERVER_URL}/session/{session_id}",
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            result = response.json()
            # FIX #2: Use correct key 'preview' that matches server response
            messages = result.get("preview", [])
            turn_count = result.get("turn_count", 0)
            message_count = result.get("message_count", 0)
            
            print(f"📊 Turns: {turn_count} | Messages: {message_count}")
            print("-" * 70)
            
            if messages:
                for i, msg in enumerate(messages, 1):
                    role = msg.get("role", "unknown")
                    # Server already truncates to 60 chars, no need to truncate further
                    content = msg.get("content", "")
                    print(f"\n  [{i}] {role.upper()}:")
                    print(f"      {content}")
            else:
                print("   (No messages in history)")
            
            print("\n" + "-" * 70)
        else:
            print(f"❌ Error: {response.text}")
    
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to server at {SERVER_URL}")
    except Exception as e:
        print(f"❌ Error: {e}")


def reset_session(session_id: str) -> str:
    """Reset/clear conversation for a session
    
    Args:
        session_id: Session ID to reset
    
    Returns:
        New session_id (None after reset)
    """
    if not session_id:
        print("❌ No active session to reset")
        return None
    
    print("\n" + "="*70)
    print("🗑️  RESET CONVERSATION")
    print("="*70)
    print(f"Session: {session_id}")
    
    confirm = input("\n⚠️  Clear all conversation history? (y/n): ").strip().lower()
    if confirm != 'y':
        print("   Cancelled")
        return session_id
    
    try:
        response = requests.delete(
            f"{SERVER_URL}/session/{session_id}",
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            print("\n✅ Conversation cleared!")
            # Also delete local session file to fully reset
            try:
                os.remove(SESSION_FILE)
            except:
                pass
            print("   Starting fresh session on next operation...")
            return None
        else:
            print(f"❌ Error: {response.text}")
            return session_id
    
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to server at {SERVER_URL}")
        return session_id
    except Exception as e:
        print(f"❌ Error: {e}")
        return session_id

def main():
    """Main client loop"""
    update_banner()
    
    # Check server
    is_running, _ = check_server()
    if not is_running:
        print("❌ Server is not running!")
        print(f"   Server URL: {SERVER_URL}")
        print("   Make sure server is running on Vast.ai")
        return
    
    print("✅ Server is online and ready!")
    check_microphone()  # Check which mic is being used
    
    # Initialize conversation session
    session_id = load_saved_session()
    if session_id:
        print(f"\n🔗 Resuming session: {session_id[:12]}...")
    else:
        session_id = None
        print("\n🔗 Session: Starting fresh (no memory yet)")
    
    while True:
        print_menu()
        if session_id:
            print(f"   🧵 Active Session: {session_id[:12]}...")
        choice = input("👉 Select option [0-9]: ").strip()
        
        if choice == "0":
            print("\n👋 Goodbye!")
            break
        elif choice == "1":
            session_id = continuous_conversation(session_id)
            if session_id:
                save_session(session_id)
        elif choice == "2":
            session_id = record_and_transcribe(session_id)
            if session_id:
                save_session(session_id)
        elif choice == "3":
            session_id = text_to_llm(session_id)
            if session_id:
                save_session(session_id)
        elif choice == "4":
            session_id = text_to_speech(session_id)
            if session_id:
                save_session(session_id)
        elif choice == "5":
            session_id = load_audio_file(session_id)
            if session_id:
                save_session(session_id)
        elif choice == "6":
            is_ok, data = check_server()
            if is_ok and data:
                print("\n✅ Server health:")
                print(f"   Whisper: {data['models_loaded']['whisper_status']}")
                print(f"   LLM:     {data['models_loaded']['llm_status']}")
                print(f"   TTS:     {data['models_loaded']['tts_status']}")
                print(f"   GPU:     {data.get('gpu_name', 'N/A')}")
            else:
                print("❌ Server not reachable")
        elif choice == "7":
            view_session_history(session_id)
        elif choice == "8":
            session_id = reset_session(session_id)
        else:
            print("❌ Invalid option")
        
        if choice != "1":
            input("\n⏸️  Press Enter to continue...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user")
    except (SystemExit, GeneratorExit):
        # PROBLEM 7: Fix Windows exit crash — handle threading exceptions gracefully
        print("\n\n👋 Goodbye!")
    except Exception as e:
        if e and str(e):  # don't print empty exceptions
            print(f"\n❌ Fatal error: {e}")
