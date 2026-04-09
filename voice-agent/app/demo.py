"""
Lightweight Voice Agent Demo - Uses smaller models for faster testing.
"""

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
    """Main entry point for voice agent demo."""
    try:
        # Initialize pipeline with demo config
        config_path = Path(__file__).parent.parent / "config" / "config.yaml"
        
        print("\n" + "="*70)
        print("🎤 VOICE AGENT - Demo Mode")
        print("="*70)
        print("\nLoading components...")
        print("  - STT: faster-whisper (base)")
        print("  - SLM: Phi-2 (downloading if first time - ~5.5GB)")
        print("  - TTS: pyttsx3 (Windows native)")
        print("\nFirst run downloads models. Subsequent runs are faster.\n")
        
        pipeline = VoiceAgentPipeline(config_path=str(config_path))
        
        print("\n" + "="*70)
        print("✅ Pipeline Ready!")
        print("="*70)
        print("\n🎙️  Instructions:")
        print("  1. Press ENTER to start recording")
        print("  2. Speak clearly for up to 10 seconds")
        print("  3. Release and the AI will respond")
        print("  4. Press Ctrl+C to exit\n")
        
        # Run interactive mode
        pipeline.run_interactive()
    
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        print("\n\nGoodbye! 👋")
        sys.exit(0)
    
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
