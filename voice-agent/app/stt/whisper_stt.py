"""
Speech-to-Text using OpenAI Whisper (faster-whisper).
"""

import logging
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


class WhisperSTT:
    """Speech-to-Text engine using faster-whisper."""
    
    def __init__(self, model_size="base", device="cuda", language=None):
        """
        Initialize Whisper model.
        
        Args:
            model_size (str): Model size - tiny, base, small, medium, large
            device (str): Device to run on - cuda or cpu
            language (str): Language code (None = auto-detect)
        """
        self.model_size = model_size
        self.device = device
        self.language = language
        
        logger.info(f"Loading Whisper model: {model_size} on {device}")
        self.model = WhisperModel(model_size, device=device)
        logger.info("Whisper model loaded successfully")
    
    def transcribe(self, audio_data, language=None):
        """
        Transcribe audio to text.
        
        Args:
            audio_data (np.ndarray): Audio data (mono, 16kHz)
            language (str): Language code (uses default if None)
        
        Returns:
            str: Transcribed text
        """
        logger.info("Transcribing audio...")
        
        try:
            segments, info = self.model.transcribe(
                audio_data,
                language=language or self.language,
                beam_size=5
            )
            
            # Combine all segments into single text
            text = " ".join(segment.text for segment in segments)
            logger.info(f"Transcription: {text}")
            
            return text
        
        except Exception as e:
            logger.error(f"Error during transcription: {e}")
            raise
