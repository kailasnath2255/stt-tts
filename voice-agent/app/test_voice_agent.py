#!/usr/bin/env python
"""
Voice Agent Test - Uses pre-recorded audio for testing.
No microphone input required.
"""

import logging
import sys
import numpy as np
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"
)

logger = logging.getLogger(__name__)
sys.path.insert(0, str(Path(__file__).parent))

from pipeline import VoiceAgentPipeline


def create_test_audio():
    """
    Create mock audio data (silence or very quiet sound).
    In real use, this would be recorded from microphone.
    """
    sample_rate = 16000
    duration = 2  # 2 seconds
    
    # Create silent audio
    audio_data = np.zeros(sample_rate * duration, dtype=np.float32)
    
    return audio_data


def main():
    """Test the pipeline with mock audio."""
    print("\n" + "="*70)
    print("🔧 VOICE AGENT - Test Mode")
    print("="*70)
    
    try:
        # Initialize pipeline
        config_path = Path(__file__).parent.parent / "config" / "config.yaml"
        print("\n📂 Loading configuration...")
        pipeline = VoiceAgentPipeline(config_path=str(config_path))
        
        print("\n✅ Pipeline initialized successfully!")
        print("\n" + "-"*70)
        print("Testing with mock audio input...")
        print("-"*70)
        
        # Create test audio (will transcribe as silence/empty)
        print("\n🎙️  Creating test audio (2 seconds of silence)...")
        test_audio = create_test_audio()
        
        print("\n📝 Processing through pipeline:")
        print("  1. Transcribing audio...")
        print("  2. Generating response...")
        print("  3. Speaking response...\n")
        
        # Process through pipeline
        results = pipeline.process(audio_data=test_audio)
        
        print("\n" + "="*70)
        print("✅ TEST COMPLETE!")
        print("="*70)
        print(f"\n📥 User Input: {results['user_input']}")
        print(f"📤 AI Response: {results['response']}")
        print(f"🔊 Audio Generated: {results['audio'].shape if results['audio'] is not None else 'None'}")
        
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        sys.exit(0)
    
    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
