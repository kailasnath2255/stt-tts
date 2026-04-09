"""
Voice Agent Demo - Text-only version (no TTS for testing).
Tests STT → SLM → shows response as text.
"""

# Set environment variables BEFORE importing libraries
import os
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import logging
import sys
import yaml
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s"
)

logger = logging.getLogger(__name__)

# Add app to path
sys.path.insert(0, str(Path(__file__).parent))

from stt.whisper_stt import WhisperSTT
from llm.slm_model import SLMModel
from utils.audio import AudioHandler


def main():
    try:
        print("\n" + "="*70)
        print("🎤 VOICE AGENT - Text Demo (No TTS)")
        print("="*70)
        
        # Load config
        config_path = Path(__file__).parent.parent / "config" / "config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        print("\n📥 Loading components:")
        
        # STT
        print("  - Loading Whisper...", end="", flush=True)
        stt = WhisperSTT(
            model_size=config['stt']['whisper_model'],
            device=config['stt']['device']
        )
        print(" ✅")
        
        # SLM
        print("  - Loading SLM...", end="", flush=True)
        slm = SLMModel(
            model_name=config['slm']['model_name'],
            device=config['slm']['device'],
            use_quantization=config['slm']['use_quantization'],
            max_tokens=config['slm']['max_tokens']
        )
        print(" ✅")
        
        # Audio
        audio = AudioHandler(sample_rate=config['audio']['sample_rate'])
        
        print("\n" + "="*70)
        print("✅ READY!")
        print("="*70)
        print("\nInstructions:")
        print("  1. Press ENTER to start recording")
        print("  2. Speak for up to 5 seconds")
        print("  3. System will transcribe and respond")
        print("  4. Response shown as text (no TTS)")
        print("  5. Press Ctrl+C to exit\n")
        
        # Main loop
        try:
            while True:
                input("> Press ENTER to record (or Ctrl+C to exit)...")
                
                # Record
                print("\n🎙️  Recording...")
                audio_data = audio.record_audio(
                    duration=config['audio']['duration'],
                    device=config['audio']['device']
                )
                
                # Transcribe
                print("\n📝 Transcribing...")
                user_text = stt.transcribe(audio_data)
                print(f"   You: {user_text.strip()}")
                
                # Generate response
                print("\n🧠 Thinking...")
                response = slm.generate_response(
                    prompt=user_text,
                    max_length=config['slm']['max_tokens'],
                    temperature=config['slm']['temperature']
                )
                print(f"   AI: {response.strip()}")
                
                print("\n" + "-"*70 + "\n")
        
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋\n")
    
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
