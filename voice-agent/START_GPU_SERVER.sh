#!/bin/bash
# 🚀 GPU Voice Agent Server - Vast.ai Launcher
# Run this in your Vast.ai terminal to start everything!

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}🚀 GPU VOICE AGENT - VAST.AI STARTUP${NC}"
echo -e "${BLUE}========================================${NC}"

# Check if in correct directory
if [ ! -f "app/server.py" ]; then
    echo -e "${YELLOW}⚠️  Not in voice-agent directory. Changing path...${NC}"
    cd /workspace/voice-agent || cd /root/voice-agent || exit 1
fi

echo -e "${BLUE}📍 Working directory: $(pwd)${NC}"

# Activate venv
echo -e "${YELLOW}📦 Activating virtual environment...${NC}"
source /venv/main/bin/activate

# Install dependencies
echo -e "${YELLOW}📥 Installing server dependencies...${NC}"
pip install -q fastapi uvicorn librosa soundfile pydantic python-dotenv 2>/dev/null

# Check GPU
echo -e "${YELLOW}🎮 Checking GPU...${NC}"
nvidia-smi --query-gpu=name --format=csv,noheader

# Start server
echo -e "${GREEN}✅ Starting GPU Voice Agent Server...${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Run server
python3 app/server.py

# If server crashes, show error
echo -e "${YELLOW}Server stopped. To restart: python3 app/server.py${NC}"
