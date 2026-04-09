#!/usr/bin/env python3
"""
Quick GPU test and benchmarking script.
Verifies GPU setup and measures inference speed.
"""

import torch
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from llm.slm_model import SLMModel


def print_separator(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def test_gpu_basics():
    """Test basic GPU functionality."""
    print_separator("1️⃣  GPU SETUP TEST")
    
    if not torch.cuda.is_available():
        print("❌ CUDA not available!")
        return False
    
    print(f"✅ CUDA Available: True")
    print(f"✅ GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"✅ GPU Compute Capability: {torch.cuda.get_device_capability(0)}")
    print(f"✅ Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Test memory allocation
    test_tensor = torch.randn(1000, 1000).cuda()
    print(f"✅ Memory Allocation: OK")
    del test_tensor
    torch.cuda.empty_cache()
    
    return True


def test_model_loading():
    """Test model loading on GPU."""
    print_separator("2️⃣  MODEL LOADING TEST")
    
    models = [
        ("DistilGPT2 (small)", "distilgpt2"),
        ("Phi-3 Mini (recommended)", "microsoft/Phi-3-mini-4k-instruct"),
    ]
    
    for model_label, model_name in models:
        try:
            print(f"\nLoading {model_label}...")
            print(f"  Model: {model_name}")
            
            start = time.time()
            slm = SLMModel(
                model_name=model_name,
                device="cuda",
                use_quantization=False,
                max_tokens=50
            )
            load_time = time.time() - start
            
            # Memory usage
            if torch.cuda.is_available():
                mem_allocated = torch.cuda.memory_allocated() / 1e9
                mem_reserved = torch.cuda.memory_reserved() / 1e9
                print(f"  ✅ Loaded in {load_time:.2f}s")
                print(f"  ✅ Memory Allocated: {mem_allocated:.2f} GB")
                print(f"  ✅ Memory Reserved: {mem_reserved:.2f} GB")
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)[:100]}")


def test_inference_speed():
    """Test inference speed on GPU."""
    print_separator("3️⃣  INFERENCE SPEED TEST")
    
    print("\nLoading Phi-3 Mini...")
    slm = SLMModel(
        model_name="microsoft/Phi-3-mini-4k-instruct",
        device="cuda",
        use_quantization=False,
        max_tokens=50
    )
    
    test_prompts = [
        "What is artificial intelligence?",
        "Tell me a joke",
        "How does machine learning work?",
    ]
    
    times = []
    
    for prompt in test_prompts:
        print(f"\nPrompt: '{prompt}'")
        
        start = time.time()
        response = slm.generate_response(
            prompt=prompt,
            max_length=50,
            temperature=0.7
        )
        inference_time = time.time() - start
        times.append(inference_time)
        
        print(f"Response: {response[:80]}...")
        print(f"⏱️  Time: {inference_time:.2f}s")
    
    print(f"\n📊 Average inference time: {sum(times)/len(times):.2f}s")


def test_memory_efficiency():
    """Test GPU memory efficiency."""
    print_separator("4️⃣  MEMORY EFFICIENCY TEST")
    
    if not torch.cuda.is_available():
        print("GPU not available, skipping memory test")
        return
    
    # Test with quantization
    print("\nTesting model with 8-bit quantization...")
    
    try:
        start = time.time()
        slm = SLMModel(
            model_name="microsoft/Phi-3-mini-4k-instruct",
            device="cuda",
            use_quantization=True,
            max_tokens=50
        )
        load_time = time.time() - start
        
        mem_allocated = torch.cuda.memory_allocated() / 1e9
        mem_reserved = torch.cuda.memory_reserved() / 1e9
        
        print(f"✅ 8-bit Quantization Loaded")
        print(f"  Load time: {load_time:.2f}s")
        print(f"  Memory Allocated: {mem_allocated:.2f} GB")
        print(f"  Memory Reserved: {mem_reserved:.2f} GB")
        
    except Exception as e:
        print(f"⚠️  8-bit quantization not available: {str(e)[:80]}")


def main():
    print("\n" + "╔" + "="*68 + "╗")
    print("║" + " "*15 + "GPU SETUP VERIFICATION SUITE" + " "*26 + "║")
    print("╚" + "="*68 + "╝")
    
    # Run tests
    if not test_gpu_basics():
        print("\n❌ GPU tests failed. Cannot continue.")
        sys.exit(1)
    
    test_model_loading()
    test_inference_speed()
    test_memory_efficiency()
    
    # Summary
    print_separator("✅ TESTS COMPLETE")
    print("\nYour GPU setup is ready! Next steps:")
    print("  1. Run: python3 app/demo_gpu.py")
    print("  2. Or upload your voice agent code and run main pipeline")
    print()


if __name__ == "__main__":
    main()
