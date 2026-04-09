"""
Audio utilities for recording and playback.
"""

import logging
import numpy as np
import sounddevice as sd
from scipy.io import wavfile
import os

logger = logging.getLogger(__name__)


class AudioHandler:
    """Handle audio recording and playback."""
    
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
    
    def record_audio(self, duration=5, device=None):
        """
        Record audio from microphone.
        
        Args:
            duration (int): Duration of recording in seconds
            device (int): Audio device index (None = default)
        
        Returns:
            np.ndarray: Audio data as numpy array
        """
        logger.info(f"Recording audio for {duration} seconds...")
        
        try:
            audio_data = sd.rec(
                int(duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32',
                device=device
            )
            sd.wait()  # Wait for recording to finish
            logger.info("Recording complete")
            return audio_data.squeeze()
        
        except Exception as e:
            logger.error(f"Error recording audio: {e}")
            raise
    
    def play_audio(self, audio_data, device=None):
        """
        Play audio from numpy array.
        
        Args:
            audio_data (np.ndarray): Audio data to play
            device (int): Audio device index (None = default)
        """
        logger.info("Playing audio...")
        
        try:
            sd.play(audio_data, samplerate=self.sample_rate, device=device)
            sd.wait()
            logger.info("Playback complete")
        
        except Exception as e:
            logger.error(f"Error playing audio: {e}")
            raise
    
    def save_audio(self, audio_data, filepath):
        """
        Save audio to WAV file.
        
        Args:
            audio_data (np.ndarray): Audio data
            filepath (str): Path to save WAV file
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        wavfile.write(filepath, self.sample_rate, 
                     (audio_data * 32767).astype(np.int16))
        logger.info(f"Audio saved to {filepath}")
    
    def load_audio(self, filepath):
        """
        Load audio from WAV file.
        
        Args:
            filepath (str): Path to WAV file
        
        Returns:
            np.ndarray: Audio data
        """
        sample_rate, audio_data = wavfile.read(filepath)
        if sample_rate != self.sample_rate:
            logger.warning(f"Sample rate mismatch: {sample_rate} != {self.sample_rate}")
        return audio_data.astype('float32') / 32768.0
