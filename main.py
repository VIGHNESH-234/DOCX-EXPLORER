"""
Main entry point for the Multimodal RAG Chat System.
This file provides easy access to the reorganized application structure.
"""

import subprocess
import sys
import os
from pathlib import Path

# Add src directory to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

def run_streamlit_app():
    """Launch the Streamlit application."""
    import subprocess
    
    app_path = src_path / "ui" / "app.py"
    
    print("[STARTING] Multimodal RAG Chat System...")
    print(f"[APP] App location: {app_path}")
    print("[BROWSER] Opening in browser...")
    
    try:
        # Run streamlit with the app file
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", str(app_path)
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Error starting Streamlit: {e}")
        print("[TIP] Try running manually: streamlit run src/ui/app.py")
    except KeyboardInterrupt:
        print("\n[STOPPED] Application stopped by user")

def run_tests():
    """Run the system tests."""
    test_path = Path(__file__).parent / "tests" / "test_system.py"
    
    print("[TESTING] Running system tests...")
    
    try:
        subprocess.run([sys.executable, str(test_path)], check=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Tests failed with exit code: {e.returncode}")
    except FileNotFoundError:
        print(f"[ERROR] Test file not found: {test_path}")

def setup_system():
    """Run the setup script."""
    setup_path = Path(__file__).parent / "setup.py"
    
    print("⚙️ Running system setup...")
    
    try:
        subprocess.run([sys.executable, str(setup_path)], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Setup failed with exit code: {e.returncode}")
    except FileNotFoundError:
        print(f"❌ Setup file not found: {setup_path}")

def show_help():
    """Show help information."""
    print("""
[RAG] Multimodal RAG Chat System - Main Entry Point

Available commands:
  python main.py app      - Start the Streamlit application
  python main.py test     - Run system tests
  python main.py setup    - Run initial setup
  python main.py help     - Show this help message

Project Structure:
  src/
    |-- core/           - Configuration and utilities
    |-- processors/     - Document processing modules
    |-- storage/        - Vector storage and retrieval
    |-- ui/            - Streamlit user interface
    |-- integrations/  - LLM and API integrations
  
  tests/               - System tests
  docs/                - Documentation
  config/              - Configuration files

Quick Start:
  1. python main.py setup
  2. Edit config/.env with your API keys
  3. python main.py test
  4. python main.py app

For detailed documentation, see docs/README.md
    """)

def main():
    """Main function to handle command line arguments."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Multimodal RAG Chat System",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "command",
        nargs="?",
        default="help",
        choices=["app", "test", "setup", "help"],
        help="Command to run"
    )
    
    args = parser.parse_args()
    
    if args.command == "app":
        run_streamlit_app()
    elif args.command == "test":
        run_tests()
    elif args.command == "setup":
        setup_system()
    else:
        show_help()

if __name__ == "__main__":
    main()
