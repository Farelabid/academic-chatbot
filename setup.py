"""
Setup script for academic chatbot.
Downloads necessary dependencies, models, and configurations.
"""
import subprocess
import sys
import os
import logging
import platform
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("setup")

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 9):
        logger.error("Python 3.9 or higher is required")
        return False
    return True

def install_dependencies():
    """Install dependencies from requirements.txt."""
    try:
        logger.info("Installing dependencies from requirements.txt")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        logger.info("Dependencies installed successfully")
        return True
    except Exception as e:
        logger.error(f"Error installing dependencies: {e}")
        return False

def check_ollama():
    """Check if Ollama is installed and running."""
    try:
        logger.info("Checking Ollama installation")
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        if result.returncode != 0:
            logger.error("Ollama is installed but not running. Start with 'ollama serve'")
            return False
        
        logger.info("Ollama is installed and running")
        return True
    except FileNotFoundError:
        logger.error("Ollama is not installed")
        logger.info("Please download Ollama from https://ollama.ai/download")
        return False
    except Exception as e:
        logger.error(f"Error checking Ollama: {e}")
        return False

def check_model(model_name="llama3.1:8b"):
    """Check if the required model is available."""
    try:
        logger.info(f"Checking if {model_name} is available")
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        if result.returncode != 0:
            logger.error("Cannot list models. Make sure Ollama is running")
            return False
        
        if model_name in result.stdout:
            logger.info(f"Model {model_name} is available")
            return True
        else:
            logger.warning(f"Model {model_name} is not available")
            logger.info(f"Downloading model {model_name}. This may take a while...")
            download_result = subprocess.run(["ollama", "pull", model_name], capture_output=False, text=True)
            if download_result.returncode != 0:
                logger.error(f"Error downloading model {model_name}")
                return False
            logger.info(f"Model {model_name} downloaded successfully")
            return True
    except Exception as e:
        logger.error(f"Error checking model: {e}")
        return False

def create_directories():
    """Create necessary directories."""
    try:
        logger.info("Creating necessary directories")
        directories = ["data", "cache", "logs", "evaluation", "evaluation/visualizations"]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
        logger.info("Directories created successfully")
        return True
    except Exception as e:
        logger.error(f"Error creating directories: {e}")
        return False

def download_nltk_data():
    """Download required NLTK data."""
    try:
        logger.info("Downloading NLTK data")
        import nltk
        nltk.download('punkt')
        logger.info("NLTK data downloaded successfully")
        return True
    except Exception as e:
        logger.error(f"Error downloading NLTK data: {e}")
        return False

def download_embedding_model():
    """Pre-download the embedding model to avoid first-time delay."""
    try:
        logger.info("Pre-downloading embedding model")
        from sentence_transformers import SentenceTransformer
        # This will download the model to the cache
        model = SentenceTransformer("intfloat/multilingual-e5-small")
        logger.info("Embedding model downloaded successfully")
        return True
    except Exception as e:
        logger.error(f"Error downloading embedding model: {e}")
        return False

def setup():
    """Complete chatbot setup."""
    print("🔹 Memulai proses setup chatbot akademik...")
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("⚠️ Setup tidak lengkap karena kesalahan instalasi dependensi.")
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Download NLTK data
    download_nltk_data()
    
    # Download embedding model
    download_embedding_model()
    
    # Check Ollama
    if not check_ollama():
        print("⚠️ Ollama belum terinstal atau tidak berjalan.")
        print("   Unduh dari: https://ollama.ai/download")
        print("   Setelah instalasi, jalankan 'ollama serve'")
    else:
        # Check model
        check_model()
    
    print("\n✅ Setup selesai! Jalankan chatbot dengan: `streamlit run app.py`")

if __name__ == "__main__":
    setup()