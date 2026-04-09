# 🎤 STT-TTS Voice Agent

Premium multilingual speech recognition and text-to-speech pipeline with Hindi/English/Hinglish support.

## 🌟 Features

- **STT (Speech-to-Text)**: Whisper base model - auto-detects 99+ languages
- **SLM (Small Language Model)**: IndicBART - specifically designed for Hindi/English generation
- **TTS (Text-to-Speech)**: XTTS v2 multilingual - supports Hindi/English/Hinglish
- **GPU Optimized**: Fine-tuned for RTX 3060 (12.5GB VRAM)
- **Language-Aware Pipeline**: Detected language flows through entire pipeline
- **REST API**: FastAPI with complete documentation

## 📋 Requirements

- Python 3.10+
- CUDA 12.1 (for GPU support)
- 12.5GB+ VRAM (RTX 3060 or better)
- 30GB+ disk space (for models)

## 🚀 Quick Start

### 1. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate  # Windows
```

### 2. Install Dependencies (One-Time Setup)
```bash
# Install from requirements.txt (recommended)
pip install -r requirements.txt

# OR manually (if requirements.txt not available):
pip install --force-reinstall --ignore-installed setuptools==69.5.1
pip install numpy==1.22.0 --force-reinstall
pip install TTS==0.22.0 --no-deps
pip install transformers==4.35.2 --force-reinstall
pip install openai-whisper langdetect soundfile scipy librosa
pip install fastapi uvicorn torch torchvision torchaudio
```

### 3. Verify Setup
```bash
python -c "import pkg_resources; import setuptools; import numpy; import whisper; from transformers import AutoTokenizer; from TTS.api import TTS; print('✅ All packages loaded successfully')"
```

### 4. Start Server
```bash
python SERVER_UPGRADED_PREMIUM.py
```

Server will start at `http://localhost:8080`

API Documentation: `http://localhost:8080/docs`

## 🔌 API Endpoints

### Health Check
```
GET /health
```
Returns model status and capabilities.

### Full Pipeline (Audio → Text → SLM → Speech)
```
POST /process_audio
```
Upload audio file, get AI response as audio. Whisper detects language → SLM responds → TTS speaks.

### Text Processing Only
```
POST /process_text?text=your text
```
Process text with IndicBART SLM (Text → SLM → Text).

### Transcription Only
```
POST /transcribe
```
Convert audio to text (Whisper STT only).

### Text Generation
```
POST /generate?text=your question&language=auto
```
Generate response using IndicBART SLM with optional language specification.

### Text-to-Speech
```
POST /synthesize?text=your text&language=auto
```
Convert text to speech (XTTS v2). Supports 'en', 'hi', 'mix' (Hinglish), or 'auto' detection.

## 🌐 Language Support

| Language | Input | Output | Auto-Detect |
|----------|-------|--------|------------|
| English | ✅ | ✅ | ✅ |
| Hindi | ✅ | ✅ | ✅ |
| Hinglish | ✅ | ✅ | ✅ |
| 50+ others | ✅ (STT) | - | ✅ |

## 🔧 Troubleshooting

### CUDA Not Available
```bash
pip uninstall torch -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python SERVER_UPGRADED_PREMIUM.py
```

### pkg_resources Missing
```bash
pip install --force-reinstall --ignore-installed setuptools==69.5.1
pip install pkgutil_resolve_name importlib-resources distribute
```

### Models Not Loading
- Check disk space: `df -h` (need 30GB+ for all models)
- Clear HuggingFace cache: `rm -rf ~/.cache/huggingface` (Linux/macOS) or `rmdir /s %USERPROFILE%\.cache\huggingface` (Windows)
- Check internet connection: `curl https://huggingface.co`
- First model download takes 10-15 minutes (download from HuggingFace)

## 📊 Architecture

```
Audio Input
    ↓
[Whisper STT] → Detects Language
    ↓
[Language Propagation]
    ↓
[IndicBART SLM] → Response in Same Language
    ↓
[XTTS v2 TTS] → Speech Output
```

## 🎯 Performance

| Component | Model | Params | Memory (float16) |
|-----------|-------|--------|------------------|
| STT | Whisper base | 74M | ~300MB |
| SLM | IndicBART | 140M | ~1.5GB |
| TTS | XTTS v2 | 2B | ~3GB |
| **Total** (simultaneous) | - | - | **~2.5-3GB typical** |

**Latency Breakdown** (RTX 3060):
- Transcription: 5-15s (depends on audio length)
- SLM Response: 10-30s (depends on input complexity)
- TTS Synthesis: 5-10s (depends on text length)
- **Total end-to-end**: 20-55s per request

## 📦 Model Details

### Whisper Base (OpenAI)
- Auto-detects input language
- Accepts audio in 99+ languages
- Optimized decoder for accuracy

### IndicBART SLM (AI4Bharat - Small Language Model)
- Instruction-tuned for Indian languages
- Language tokens: `<2hi>` (Hindi), `<2en>` (English)
- Supports code-switching (Hinglish)
- Lightweight and efficient (140M parameters)

### XTTS v2 (Coqui)
- Multilingual: English, Hindi, and 50+ more
- Neural vocoder for natural speech
- Voice cloning capable (with speaker.wav)

## 🔐 Important Notes

1. **One-Time Setup**: The pip install commands only need to run once per venv
2. **Model Download**: First run takes 10-15 minutes (models download from HuggingFace)
3. **GPU Memory**: Don't run other GPU tasks while server is active
4. **API Rate Limiting**: None built-in (add in production)

## 📝 License

MIT

## 🤝 Contributing

Pull requests welcome. For major changes, open an issue first.

## 📞 Support

- Check `http://localhost:8080/docs` for interactive API docs
- Server startup shows detailed diagnostics
- All errors include suggested fixes

---

**Tested on**: RTX 3060, CUDA 12.1, Python 3.10.x, Windows/Linux/macOS
