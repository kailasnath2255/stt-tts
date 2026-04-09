"""
Simple test script to verify project structure and basic imports.
No heavy ML dependencies required.
"""

import sys
import logging
import yaml
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s"
)

logger = logging.getLogger(__name__)


def test_config():
    """Test if config file loads correctly."""
    logger.info("Testing configuration file...")
    
    try:
        config_path = Path(__file__).parent / "config" / "config.yaml"
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info("✅ Configuration loaded successfully")
        
        # Print config summary
        print("\n" + "="*50)
        print("CONFIGURATION SUMMARY")
        print("="*50)
        
        print(f"\n🎙️  Audio Settings:")
        print(f"   Sample Rate: {config['audio']['sample_rate']} Hz")
        print(f"   Duration: {config['audio']['duration']} seconds")
        
        print(f"\n📝 STT Settings:")
        print(f"   Model: {config['stt']['whisper_model']}")
        print(f"   Device: {config['stt']['device']}")
        
        print(f"\n🧠 SLM Settings:")
        print(f"   Model: {config['slm']['model_name']}")
        print(f"   Device: {config['slm']['device']}")
        print(f"   Max Tokens: {config['slm']['max_tokens']}")
        print(f"   Quantization: {config['slm']['use_quantization']}")
        
        print(f"\n🔊 TTS Settings:")
        print(f"   Model: {config['tts']['model']}")
        print(f"   Device: {config['tts']['device']}")
        
        return True
    
    except Exception as e:
        logger.error(f"❌ Error loading config: {e}")
        return False


def test_project_structure():
    """Test if all required files and folders exist."""
    logger.info("\nTesting project structure...")
    
    base_path = Path(__file__).parent
    required_files = [
        "app/main.py",
        "app/pipeline.py",
        "app/stt/whisper_stt.py",
        "app/llm/slm_model.py",
        "app/tts/tts_engine.py",
        "app/utils/audio.py",
        "config/config.yaml",
        "requirements.txt",
        "README.md",
    ]
    
    print("\n" + "="*50)
    print("PROJECT STRUCTURE CHECK")
    print("="*50)
    
    all_exist = True
    for file_path in required_files:
        full_path = base_path / file_path
        exists = full_path.exists()
        status = "✅" if exists else "❌"
        print(f"{status} {file_path}")
        if not exists:
            all_exist = False
    
    if all_exist:
        logger.info("✅ All required files present")
    else:
        logger.error("❌ Some files missing")
    
    return all_exist


def test_imports():
    """Test which packages can be imported."""
    logger.info("\nTesting package imports...")
    
    print("\n" + "="*50)
    print("PACKAGE IMPORT TEST")
    print("="*50)
    
    packages = {
        "yaml": "PyYAML",
        "torch": "PyTorch",
        "sounddevice": "sounddevice",
        "scipy": "SciPy",
        "transformers": "Transformers",
        "faster_whisper": "faster-whisper",
        "TTS": "Coqui TTS",
    }
    
    results = {}
    for module_name, display_name in packages.items():
        try:
            __import__(module_name)
            print(f"✅ {display_name}")
            results[module_name] = True
        except ImportError as e:
            print(f"❌ {display_name} - {e}")
            results[module_name] = False
    
    return results


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("🧪 VOICE AGENT PROJECT - TEST SUITE")
    print("="*60)
    
    results = {
        "structure": test_project_structure(),
        "config": test_config(),
    }
    
    import_results = test_imports()
    results["imports"] = import_results
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    print(f"\n✅ Project Structure: {'PASS' if results['structure'] else 'FAIL'}")
    print(f"✅ Configuration: {'PASS' if results['config'] else 'FAIL'}")
    
    installed = sum(1 for v in import_results.values() if v)
    total = len(import_results)
    print(f"✅ Packages: {installed}/{total} installed")
    
    print("\n" + "="*60)
    print("\n📋 Next Steps:")
    print("1. ✅ Project structure is ready")
    print("2. ⏳ Install dependencies: pip install -r requirements.txt")
    print("3. ⏳ Run: python app/main.py")
    print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()
