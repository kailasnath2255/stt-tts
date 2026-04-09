"""
You are building a simple voice assistant pipeline in Python.

Requirements:
1. Capture audio from microphone
2. Convert speech to text using faster-whisper
3. Send text to a small language model (SLM) like Phi-2 or Gemma
4. Generate a short conversational response
5. Convert response to speech using Coqui TTS or Piper
6. Play the generated audio

Constraints:
- Keep everything modular (STT, LLM, TTS separated)
- Use clean class-based design
- Should run locally
- Add basic logging
- Keep responses short and fast

Goal:
User speaks → system replies via voice in real-time
"""

# Set environment variables BEFORE importing libraries
import os
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import logging
import sys
from pathlib import Path
from pipeline import VoiceAgentPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"
)

logger = logging.getLogger(__name__)


def main():
    """Main entry point for voice agent."""
    try:
        # Initialize pipeline
        config_path = Path(__file__).parent.parent / "config" / "config.yaml"
        pipeline = VoiceAgentPipeline(config_path=str(config_path))
        
        # Run interactive mode
        pipeline.run_interactive()
    
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        sys.exit(0)
    
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
