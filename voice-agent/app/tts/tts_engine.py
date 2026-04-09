"""
Text-to-Speech engine using pyttsx3 (Windows-compatible, no C++ compilation needed).
"""

import logging
import numpy as np
import pyttsx3

logger = logging.getLogger(__name__)


class TTSEngine:
    """Text-to-Speech engine using pyttsx3."""
    
    def __init__(self, rate=150, volume=0.9):
        """
        Initialize TTS engine.
        
        Args:
            rate (int): Speak rate (words per minute)
            volume (float): Volume (0.0-1.0)
        """
        self.rate = rate
        self.volume = volume
        self.engine = None
        
        logger.info("TTS engine initialized (engine will load on first use)")
    
    def synthesize(self, text):
        """
        Synthesize text to audio.
        
        Args:
            text (str): Text to synthesize
        
        Returns:
            np.ndarray: Audio data (mono, 22050 Hz)
        """
        logger.info(f"Synthesizing: {text}")
        
        try:
            # Lazy init engine on first use
            if self.engine is None:
                logger.info("Initializing pyttsx3 engine...")
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', self.rate)
                self.engine.setProperty('volume', self.volume)
            
            # Save to temporary file
            temp_file = "temp_speech.wav"
            self.engine.save_to_file(text, temp_file)
            self.engine.runAndWait()
            
            # Load audio file
            from scipy.io import wavfile
            sample_rate, audio_data = wavfile.read(temp_file)
            
            # Convert to float32
            wav = audio_data.astype('float32') / 32768.0
            
            logger.info(f"Synthesis complete. Audio shape: {wav.shape}")
            return wav
        
        except Exception as e:
            logger.error(f"Error synthesizing audio: {e}")
            raise
    
    def synthesize_to_file(self, text, filepath):
        """
        Synthesize text and save to file.
        
        Args:
            text (str): Text to synthesize
            filepath (str): Output file path
        """
        logger.info(f"Synthesizing to file: {filepath}")
        
        try:
            self.engine.save_to_file(text, filepath)
            self.engine.runAndWait()
            logger.info(f"Audio saved to {filepath}")
        
        except Exception as e:
            logger.error(f"Error synthesizing to file: {e}")
            raise
