#!/usr/bin/env python3
"""
Voice Agent Demo - Text Input Mode (GPU-optimized)
Perfect for Vast.ai remote deployment (no microphone needed).
Tests STT → SLM pipeline in text mode.
"""

# Set environment variables BEFORE importing libraries
import os
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import logging
import sys
import yaml
import time
import torch
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s"
)

logger = logging.getLogger(__name__)

# Add app to path
sys.path.insert(0, str(Path(__file__).parent))

from llm.slm_model import SLMModel


def print_gpu_info():
    """Print GPU information."""
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"  CUDA: {torch.version.cuda}")
    else:
        print("  ⚠️  CUDA not available - running on CPU")


def load_config(config_path="config/config.yaml"):
    """Load configuration from YAML."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.error(f"Config file not found: {config_path}")
        return None


def main():
    try:
        print("\n" + "="*70)
        print("🎤 VOICE AGENT - Text Input Demo (GPU)")
        print("="*70)
        print()

        # Load config
        print("📥 Loading configuration...")
        config = load_config()
        if not config:
            return
        
        device = config['stt'].get('device', 'cuda')
        print(f"  Device: {device.upper()}")
        print_gpu_info()
        print()

        # Initialize SLM
        print("📥 Loading components:")
        print(f"  - Loading SLM: {config['slm']['model_name']}...", end="", flush=True)
        
        start_time = time.time()
        
        slm = SLMModel(
            model_name=config['slm']['model_name'],
            device=device,
            use_quantization=config['slm']['use_quantization'],
            max_tokens=config['slm']['max_tokens']
        )
        
        load_time = time.time() - start_time
        print(f" ✅ ({load_time:.1f}s)")
        print()

        # GPU memory info
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            print(f"📊 GPU Memory:")
            print(f"  Allocated: {allocated:.2f} GB")
            print(f"  Reserved: {reserved:.2f} GB")
            print()

        print("="*70)
        print("✅ READY!")
        print("="*70)
        print()
        print("Commands:")
        print("  - Type your message and press ENTER")
        print("  - Type 'clear' to reset conversation")
        print("  - Type 'quit' or 'exit' to stop")
        print("  - Type 'gpu' to show GPU stats")
        print()

        # Interactive loop
        conversation_history = []

        while True:
            try:
                # Get user input
                user_input = input("\n> ").strip()

                if not user_input:
                    continue

                # Handle commands
                if user_input.lower() in ['quit', 'exit']:
                    print("\n👋 Goodbye!")
                    break

                if user_input.lower() == 'clear':
                    conversation_history = []
                    print("  🗑️  Conversation cleared")
                    continue

                if user_input.lower() == 'gpu':
                    if torch.cuda.is_available():
                        print(f"  GPU: {torch.cuda.get_device_name(0)}")
                        print(f"  Memory Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
                        print(f"  Memory Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
                    else:
                        print("  CUDA not available")
                    continue

                # Process user input
                print("🧠 Processing...", end="", flush=True)
                
                start_time = time.time()
                response = slm.generate_response(
                    prompt=user_input,
                    max_length=config['slm']['max_tokens'],
                    temperature=config['slm']['temperature']
                )
                inference_time = time.time() - start_time

                print(f"\r", end="")  # Clear loading message
                print(f"  You: {user_input}")
                print(f"  AI: {response}")
                print(f"  ⏱️  Response time: {inference_time:.2f}s")

                # Add to history
                conversation_history.append({
                    'user': user_input,
                    'ai': response,
                    'time': inference_time
                })

            except KeyboardInterrupt:
                print("\n\n👋 Interrupted by user")
                break
            except Exception as e:
                logger.error(f"Error processing input: {e}")
                continue

        # Summary
        if conversation_history:
            print("\n" + "="*70)
            print("📊 Session Summary")
            print("="*70)
            avg_time = sum(h['time'] for h in conversation_history) / len(conversation_history)
            print(f"  Total interactions: {len(conversation_history)}")
            print(f"  Average response time: {avg_time:.2f}s")
            print(f"  Total time: {sum(h['time'] for h in conversation_history):.2f}s")

    except Exception as e:
        logger.error(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
