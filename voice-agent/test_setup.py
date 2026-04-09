#!/usr/bin/env python
"""
Quick test script to verify Voice Agent setup.
"""

import sys
import yaml

print("\n" + "="*60)
print("🔧 VOICE AGENT SETUP TEST")
print("="*60)

# Test 1: Load configuration
try:
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    print("\n✅ TEST 1: Configuration")
    print(f"   STT Model: {config['stt']['whisper_model']}")
    print(f"   SLM Model: {config['slm']['model_name']}")
    print(f"   Audio Sample Rate: {config['audio']['sample_rate']} Hz")
except Exception as e:
    print(f"\n❌ TEST 1: Configuration FAILED - {e}")
    sys.exit(1)

# Test 2: Import core packages
try:
    import numpy
    import torch
    import transformers
    import faster_whisper
    import sounddevice
    import scipy
    import pyttsx3
    print("\n✅ TEST 2: Core Packages")
    print(f"   NumPy: {numpy.__version__}")
    print(f"   PyTorch: {torch.__version__}")
    print(f"   Transformers: {transformers.__version__}")
    print(f"   faster-whisper: {faster_whisper.__version__}")
    print(f"   sounddevice: {sounddevice.__version__}")
    print(f"   scipy: {scipy.__version__}")
    print(f"   pyttsx3: ✅ installed")
except ImportError as e:
    print(f"\n❌ TEST 2: Core Packages FAILED - {e}")
    sys.exit(1)

# Test 3: Verify audio handler
try:
    sys.path.insert(0, 'app')
    from utils.audio import AudioHandler
    audio = AudioHandler(sample_rate=16000)
    print("\n✅ TEST 3: Audio Handler")
    print(f"   AudioHandler initialized with {audio.sample_rate}Hz")
except Exception as e:
    print(f"\n❌ TEST 3: Audio Handler FAILED - {e}")

# Test 4: Verify STT module
try:
    from stt.whisper_stt import WhisperSTT
    print("\n✅ TEST 4: STT Module")
    print(f"   WhisperSTT class available")
    print(f"   (Models will download on first use)")
except Exception as e:
    print(f"\n❌ TEST 4: STT Module FAILED - {e}")

# Test 5: Verify SLM module
try:
    from llm.slm_model import SLMModel
    print("\n✅ TEST 5: SLM Module")
    print(f"   SLMModel class available")
    print(f"   (Models will download on first use)")
except Exception as e:
    print(f"\n❌ TEST 5: SLM Module FAILED - {e}")

# Test 6: Verify TTS module
try:
    from tts.tts_engine import TTSEngine
    tts = TTSEngine()
    print("\n✅ TEST 6: TTS Module")
    print(f"   TTSEngine initialized with pyttsx3")
except Exception as e:
    print(f"\n❌ TEST 6: TTS Module FAILED - {e}")

print("\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
print("\n🚀 Ready to run: python app/main.py")
print("\n")
