#!/usr/bin/env python3
"""Setup script for Agentic AI Tutorial with OpenAI
This script helps users set up their environment correctly
"""

import os
import sys
import subprocess
from pathlib import Path

def check_python_version():
    """Check if Python version is suitable"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("❌ Python 3.9+ is required")
        print(f"   Current version: {sys.version}")
        return False
    print(f"✅ Python {version.major}.{version.minor} detected")
    return True

def check_openai_api_key():
    """Check whether an OpenAI API key is configured."""
    if os.getenv("OPENAI_API_KEY"):
        print("✅ OPENAI_API_KEY detected")
        return True
    print("⚠️ OPENAI_API_KEY is not set")
    print("   Add it to .env or export it before running the application")
    return False

def create_directories():
    """Create necessary directories"""
    dirs = [
        "data",
        "data/vector_store",
        "data/traces",
        "logs",
        "docs"
    ]

    print("\n📁 Creating directories...")
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"  ✅ {dir_path}")

def install_dependencies():
    """Install Python dependencies"""
    print("\n📚 Installing Python dependencies...")

    # Upgrade pip first
    subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])

    # Install requirements
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        capture_output=False
    )

    if result.returncode == 0:
        print("✅ Dependencies installed")
        return True
    else:
        print("❌ Failed to install dependencies")
        return False

def create_env_file():
    """Create .env file if it doesn't exist"""
    env_file = Path(".env")

    if env_file.exists():
        print("✅ .env file exists")
        return

    print("\n📝 Creating .env file...")

    env_content = """# OpenAI Configuration
OPENAI_API_KEY=your_key_here
# OPENAI_BASE_URL=https://api.openai.com/v1

# Model Selection
LLM_PROVIDER=openai
REASONING_MODEL=gpt-4o-mini
ANALYSIS_MODEL=gpt-4o-mini
CODING_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small

# Application Settings
LOG_LEVEL=INFO
VECTOR_STORE_TYPE=chroma
"""

    env_file.write_text(env_content)
    print("✅ .env file created")

def test_setup():
    """Test the setup with a simple script"""
    print("\n🧪 Testing setup...")

    test_code = """
import sys
sys.path.insert(0, '.')

from src.config import OpenAIConfig

config = OpenAIConfig()
if config.validate():
    print("✅ Setup test passed!")
    print(f"   Using models: {config.reasoning_model}")
else:
    print("❌ Setup test failed")
    sys.exit(1)
"""

    result = subprocess.run(
        [sys.executable, "-c", test_code],
        capture_output=True,
        text=True
    )

    print(result.stdout)
    if result.stderr:
        print("Errors:", result.stderr)

    return result.returncode == 0

def main():
    """Main setup process"""
    print("🚀 Agentic AI Tutorial Setup")
    print("=" * 50)

    # Check prerequisites
    checks = [
        ("Python Version", check_python_version),
    ]

    for name, check_func in checks:
        if not check_func():
            print(f"\n❌ Setup failed at: {name}")
            print("Please fix the issue and run setup again.")
            sys.exit(1)

    # Create directories
    create_directories()

    # Create .env file
    create_env_file()

    # Install dependencies
    if not install_dependencies():
        print("\n❌ Failed to install dependencies")
        sys.exit(1)

    # Test setup
    test_success = test_setup()

    # Final summary
    print("\n" + "=" * 50)
    print("📊 Setup Summary")
    print("=" * 50)

    if test_success:
        print("✅ Setup completed successfully!")
        print("\nYou can now run:")
        print("  streamlit run src/main.py")
        print("\nOr use the CLI:")
        print("  python src/cli.py --help")
    else:
        print("⚠️ Setup completed with warnings")
        print("\nBefore running the application:")
        print("1. Set OPENAI_API_KEY in .env")
        print("2. Run: streamlit run src/main.py")

if __name__ == "__main__":
    main()
