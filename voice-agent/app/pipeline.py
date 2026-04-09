"""
Main pipeline orchestration for voice agent.
Coordinates: Audio Recording → STT → LLM → TTS → Playback
"""

import logging
import yaml
from pathlib import Path

from stt.whisper_stt import WhisperSTT
from llm.slm_model import SLMModel
from tts.tts_engine import TTSEngine
from utils.audio import AudioHandler

logger = logging.getLogger(__name__)


class VoiceAgentPipeline:
    """
    Main voice agent pipeline.
    
    Flow:
    1. Record audio from microphone
    2. Transcribe to text using Whisper
    3. Generate response using SLM
    4. Synthesize response using TTS
    5. Play audio
    """
    
    def __init__(self, config_path="config/config.yaml"):
        """
        Initialize pipeline with configuration.
        
        Args:
            config_path (str): Path to configuration file
        """
        logger.info("Initializing Voice Agent Pipeline...")
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize components
        self.audio_handler = AudioHandler(
            sample_rate=self.config['audio']['sample_rate']
        )
        
        self.stt = WhisperSTT(
            model_size=self.config['stt']['whisper_model'],
            device=self.config['stt']['device'],
            language=self.config['stt']['language']
        )
        
        self.slm = SLMModel(
            model_name=self.config['slm']['model_name'],
            device=self.config['slm']['device'],
            use_quantization=self.config['slm']['use_quantization'],
            max_tokens=self.config['slm']['max_tokens']
        )
        
        # Lazy init TTS (will initialize on first use)
        self.tts = TTSEngine(
            rate=self.config['tts'].get('rate', 150),
            volume=self.config['tts'].get('volume', 0.9)
        )
        logger.info("Pipeline initialized successfully")
    
    def process(self, audio_data=None, duration=None):
        """
        Process audio through complete pipeline.
        
        Args:
            audio_data (np.ndarray): Pre-recorded audio (None = record from mic)
            duration (int): Recording duration in seconds
        
        Returns:
            dict: Results with transcription, response, and audio
        """
        results = {}
        
        # Step 1: Record or use provided audio
        if audio_data is None:
            duration = duration or self.config['audio']['duration']
            audio_data = self.audio_handler.record_audio(
                duration=duration,
                device=self.config['audio']['device']
            )
        
        # Step 2: Transcribe audio
        user_text = self.stt.transcribe(audio_data)
        results['user_input'] = user_text
        logger.info(f"User: {user_text}")
        
        # Step 3: Generate response
        response_text = self.slm.generate_response(
            prompt=user_text,
            max_length=self.config['slm']['max_tokens'],
            temperature=self.config['slm']['temperature']
        )
        results['response'] = response_text
        logger.info(f"Assistant: {response_text}")
        
        # Step 4: Synthesize response
        response_audio = self.tts.synthesize(response_text)
        results['audio'] = response_audio
        
        # Step 5: Play audio
        self.audio_handler.play_audio(response_audio)
        
        return results
    
    def run_interactive(self):
        """Run interactive voice conversation loop."""
        logger.info("Starting interactive voice agent...")
        print("\n🎤 Voice Agent Ready! Speak into your microphone...")
        print("Press Ctrl+C to exit.\n")
        
        try:
            while True:
                input("> Press ENTER to record (or Ctrl+C to exit)...")
                self.process()
        
        except KeyboardInterrupt:
            logger.info("Voice agent stopped")
            print("\n\nGoodbye!")
