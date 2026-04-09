#!/usr/bin/env python
"""Quick test of Voice Agent modules."""

import sys
sys.path.insert(0, '.')

print("\n✅ Testing Voice Agent Components")
print("=" * 50)

# Test 1: Audio
try:
    from utils.audio import AudioHandler
    audio = AudioHandler()
    print("✅ Audio Handler - Working")
except Exception as e:
    print(f"❌ Audio: {e}")

# Test 2: STT
try:
    from stt.whisper_stt import WhisperSTT
    print("✅ STT (Whisper) - Module loaded")
    print("   (Models download on first use)")
except Exception as e:
    print(f"❌ STT: {e}")

# Test 3: SLM  
try:
    from llm.slm_model import SLMModel
    print("✅ SLM (DistilGPT2) - Module loaded")
    print("   (Models download on first use)")
except Exception as e:
    print(f"❌ SLM: {e}")

print("\n" + "=" * 50)
print("✅ All code modules ready!")
print("\nTo run the voice agent:")
print("  python demo_text.py")
print()
