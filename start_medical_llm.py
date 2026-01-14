#!/usr/bin/env python3
"""
Startup script for Enhanced Medical LLM with Numeric Reasoning
"""
import os
import sys
import subprocess
from pathlib import Path

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'streamlit',
        'torch',
        'transformers',
        'peft'
    ]
    
    print("🔍 Checking dependencies...")
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install " + " ".join(missing_packages))
        return False
    
    print("✅ All dependencies satisfied!")
    return True

def check_model():
    """Check if the trained model exists"""
    model_path = Path("./models/medical_llm_finetuned")
    
    print("\n🔍 Checking model...")
    if model_path.exists():
        print(f"  ✅ Model found at: {model_path}")
        return True
    else:
        print(f"  ⚠️  Finetuned adapter not found at: {model_path}")
        print("  Continuing in base-model mode (will download the base model from Hugging Face).")
        return True

def start_streamlit():
    """Start the Streamlit application"""
    print("\n🚀 Starting Enhanced Medical LLM...")
    print("📱 Streamlit will open in your browser")
    print("🔗 Local URL: http://localhost:8501")
    print("\n💡 Features:")
    print("  • Disease-specific medical knowledge")
    print("  • Numeric/lab value interpretation")
    print("  • Blood pressure, HbA1c, eGFR analysis")
    print("  • Structured Answer + Explanation + Counterfactuals")
    print("  • Professional medical responses")
    
    try:
        # Start Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "frontend/app.py",
            "--server.port", "8501",
            "--server.headless", "false"
        ])
    except KeyboardInterrupt:
        print("\n👋 Medical LLM stopped by user")
    except Exception as e:
        print(f"\n❌ Error starting Streamlit: {e}")

def main():
    """Main startup function"""
    print("🏥 Enhanced Medical LLM Startup")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Check model
    if not check_model():
        return
    
    # Start application
    start_streamlit()

if __name__ == "__main__":
    main()
