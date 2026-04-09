#!/usr/bin/env python
"""Quick test of SLM only."""

import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
sys.path.insert(0, str(Path(__file__).parent))

from llm.slm_model import SLMModel

print("\n=== SLM Test ===\n")

try:
    print("1️⃣  Loading TinyLlama model...")
    slm = SLMModel(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        device="cpu",
        use_quantization=True,
        max_tokens=60
    )
    print("✅ TinyLlama loaded\n")
    
    print("2️⃣  Generating response...")
    prompt = "Hello, how are you?"
    response = slm.generate_response(prompt=prompt, temperature=0.7)
    print(f"✅ Response: '{response}'\n")
    
    print("SLM Test Complete!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
