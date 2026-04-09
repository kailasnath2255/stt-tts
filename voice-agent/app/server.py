#!/usr/bin/env python3
"""
GPU Server - Runs on Vast.ai
REST API for STT-TTS voice processing
Accepts audio or text → Returns AI response
"""

import os
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import logging
import torch
import numpy as np
from pathlib import Path
import sys
import yaml
from datetime import datetime

# FastAPI
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

# Audio processing
import soundfile as sf
from io import BytesIO

# Add app to path
sys.path.insert(0, str(Path(__file__).parent))

from stt.whisper_stt import WhisperSTT
from llm.slm_model import SLMModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(title="Voice Agent GPU Server")

# Global models (loaded once at startup)
models = {
    'stt': None,
    'slm': None,
    'config': None
}


@app.on_event("startup")
async def startup_event():
    """Load models on server startup."""
    logger.info("🚀 Starting GPU Voice Agent Server...")
    
    # Load configuration
    config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(config_path, 'r') as f:
        models['config'] = yaml.safe_load(f)
    
    device = models['config']['stt'].get('device', 'cuda')
    
    # Check GPU
    if device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available, falling back to CPU")
        device = 'cpu'
    
    if torch.cuda.is_available():
        logger.info(f"✅ GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"✅ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load STT
    logger.info("Loading Whisper STT...")
    models['stt'] = WhisperSTT(
        model_size=models['config']['stt']['whisper_model'],
        device=device,
        language=models['config']['stt']['language']
    )
    
    # Load SLM
    logger.info(f"Loading SLM: {models['config']['slm']['model_name']}...")
    models['slm'] = SLMModel(
        model_name=models['config']['slm']['model_name'],
        device=device,
        use_quantization=models['config']['slm']['use_quantization'],
        max_tokens=models['config']['slm']['max_tokens']
    )
    
    logger.info("✅ Server ready!")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "models_loaded": all(models[k] is not None for k in ['stt', 'slm', 'config'])
    }


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    """
    Transcribe audio to text.
    
    Request: POST /transcribe with audio file (WAV, MP3, etc)
    Response: {"text": "transcribed text"}
    """
    try:
        logger.info(f"Transcribing: {file.filename}")
        
        # Read audio file
        audio_bytes = await file.read()
        audio_data, sr = sf.read(BytesIO(audio_bytes), dtype='float32')
        
        # Resample if needed
        if sr != 16000:
            from librosa import resample
            audio_data = resample(audio_data, orig_sr=sr, target_sr=16000)
        
        # Ensure mono
        if len(audio_data.shape) > 1:
            audio_data = audio_data.mean(axis=1)
        
        # Transcribe
        text = models['stt'].transcribe(audio_data)
        
        return {"text": text, "success": True}
    
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/generate")
async def generate_response(prompt: str):
    """
    Generate AI response from text.
    
    Request: POST /generate?prompt="your text"
    Response: {"response": "AI response"}
    """
    try:
        logger.info(f"Generating response for: {prompt[:50]}...")
        
        response = models['slm'].generate_response(
            prompt=prompt,
            max_length=models['config']['slm']['max_tokens'],
            temperature=models['config']['slm']['temperature']
        )
        
        return {"response": response, "success": True}
    
    except Exception as e:
        logger.error(f"Generation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process_audio")
async def process_audio(file: UploadFile = File(...)):
    """
    Full pipeline: Transcribe audio → Generate response
    
    Request: POST /process_audio with audio file
    Response: {"transcribed": "...", "response": "..."}
    """
    try:
        logger.info(f"Processing audio: {file.filename}")
        
        # Read audio
        audio_bytes = await file.read()
        audio_data, sr = sf.read(BytesIO(audio_bytes), dtype='float32')
        
        # Resample if needed
        if sr != 16000:
            from librosa import resample
            audio_data = resample(audio_data, orig_sr=sr, target_sr=16000)
        
        # Ensure mono
        if len(audio_data.shape) > 1:
            audio_data = audio_data.mean(axis=1)
        
        # Step 1: Transcribe
        logger.info("Step 1: Transcribing...")
        text = models['stt'].transcribe(audio_data)
        logger.info(f"Transcribed: {text}")
        
        # Step 2: Generate response
        logger.info("Step 2: Generating response...")
        response = models['slm'].generate_response(
            prompt=text,
            max_length=models['config']['slm']['max_tokens'],
            temperature=models['config']['slm']['temperature']
        )
        logger.info(f"Response: {response}")
        
        return {
            "transcribed": text,
            "response": response,
            "success": True,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Processing error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/process_text")
async def process_text(text: str):
    """
    Process text (skip STT, go straight to SLM)
    
    Request: POST /process_text?text="your message"
    Response: {"response": "..."}
    """
    try:
        logger.info(f"Processing text: {text[:50]}...")
        
        response = models['slm'].generate_response(
            prompt=text,
            max_length=models['config']['slm']['max_tokens'],
            temperature=models['config']['slm']['temperature']
        )
        
        return {
            "input": text,
            "response": response,
            "success": True,
            "timestamp": datetime.now().isoformat()
        }
    
    except Exception as e:
        logger.error(f"Processing error: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/info")
async def info():
    """Get server information."""
    if torch.cuda.is_available():
        gpu_info = {
            "device": torch.cuda.get_device_name(0),
            "memory_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
            "memory_allocated_gb": torch.cuda.memory_allocated() / 1e9,
            "memory_reserved_gb": torch.cuda.memory_reserved() / 1e9,
        }
    else:
        gpu_info = {"device": "CPU", "available": False}
    
    return {
        "status": "running",
        "models": {
            "stt": models['config']['stt']['whisper_model'] if models['config'] else None,
            "slm": models['config']['slm']['model_name'] if models['config'] else None,
        },
        "gpu": gpu_info,
        "endpoints": [
            "GET /health",
            "GET /info",
            "POST /transcribe (audio file)",
            "POST /generate (text)",
            "POST /process_audio (audio → response)",
            "POST /process_text (text → response)",
        ]
    }


if __name__ == "__main__":
    # Run server
    # Access at: http://localhost:8000
    # Docs at: http://localhost:8000/docs
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
