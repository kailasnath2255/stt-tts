#!/usr/bin/env python
"""Quick test of STT only."""

import logging
import sys
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
sys.path.insert(0, str(Path(__file__).parent))

from stt.whisper_stt import WhisperSTT

print("\n=== STT Test ===\n")

try:
    print("1️⃣  Loading Whisper model...")
    stt = WhisperSTT(model_size="base", device="cpu")
    print("✅ Whisper loaded\n")
    
    print("2️⃣  Creating test audio (silent)...")
    audio = np.zeros(16000 * 2, dtype=np.float32)  # 2 seconds silence
    
    print("3️⃣  Transcribing...")
    text = stt.transcribe(audio)
    print(f"✅ Result: '{text}'\n")
    
    print("STT Test Complete!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
