# Voice Agent - Speech-to-Text-to-Speech Pipeline

A modular, local-friendly voice assistant that captures speech, understands it, generates responses, and speaks back.

## Architecture

```
[User Speech]
      ↓
🎙️ STT (Whisper) → Text Transcription
      ↓
🧠 SLM (Phi-2) → Response Generation
      ↓
🔊 TTS (Coqui) → Speech Synthesis
      ↓
[Voice Output]
```

## Components

| Layer | Tool | Purpose |
|-------|------|---------|
| STT | faster-whisper | Accurate speech-to-text, runs locally |
| SLM | Phi-2 / Qwen 1.8B | Small, fast language model |
| TTS | Coqui TTS | Lightweight voice synthesis |
| Audio I/O | sounddevice, scipy | Mic recording & playback |

## Setup

### 1. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** First run will download models (~2-5 GB depending on selected model sizes)

### 3. Configure Settings

Edit `config/config.yaml`:

- **Audio**: Sample rate, recording duration, device
- **STT**: Whisper model size (tiny → large), language
- **LLM**: Model name, quantization, max tokens
- **TTS**: Voice model, device settings

### 4. Run Pipeline

```bash
cd app
python main.py
```

Then:
1. Press ENTER to record
2. Speak your message (up to 10 seconds)
3. System transcribes, generates response, and speaks back

## Configuration

### Quick Presets

**Fast (Low Resource)**
```yaml
STT: whisper tiny
SLM: Phi-2 with quantization
TTS: Tacotron2-DDC
```

**Balanced (Recommended)**
```yaml
STT: whisper base
SLM: Phi-2 or Qwen 1.8B
TTS: Coqui default
```

**High Quality (GPU Required)**
```yaml
STT: whisper small
SLM: Qwen 7B
TTS: Glow-TTS
```

## Performance Tips

1. **GPU Acceleration**: Ensure CUDA is installed for faster inference
2. **Model Quantization**: Enable 8-bit quantization in config for lower memory
3. **Smaller Models**: Use `whisper base` instead of `large`
4. **Batch Processing**: For multiple utterances, process in sequence

## Project Structure

```
voice-agent/
├── app/
│   ├── main.py              # Entry point
│   ├── pipeline.py          # Orchestration
│   ├── stt/
│   │   └── whisper_stt.py   # STT implementation
│   ├── llm/
│   │   └── slm_model.py     # LLM implementation
│   ├── tts/
│   │   └── tts_engine.py    # TTS implementation
│   └── utils/
│       └── audio.py         # Audio utilities
├── config/
│   └── config.yaml          # Configuration
├── models/                  # Downloaded models (auto-created)
├── requirements.txt
└── README.md
```

## Common Issues

| Issue | Cause | Fix |
|-------|-------|-----|
| Slow response | Model too large | Reduce model size in config |
| Out of memory | Large models + no quantization | Enable 8-bit quantization |
| No audio input | Device not found | Set device ID in config.yaml |
| Garbled speech | Low quality TTS | Try different TTS model |

## Next Steps (Future Enhancements)

- [ ] Add streaming responses (real-time speech)
- [ ] Add conversation memory (chat history)
- [ ] Add wake word detection
- [ ] REST API deployment
- [ ] Multi-language support
- [ ] Custom voice profiles

## Dependencies

- **faster-whisper**: OpenAI's optimized Whisper
- **transformers**: HuggingFace model loading
- **TTS**: Coqui text-to-speech
- **sounddevice**: Audio I/O
- **torch**: Deep learning backend

## License

MIT

## Author

Voice Assistant Team - Built for local, private inference
