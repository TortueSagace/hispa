"""Environment setup and configuration"""

import os
import sys
import pathlib
from dotenv import load_dotenv

import warnings; warnings.filterwarnings("ignore")

def setup_environment():
    """Setup environment variables and cache directories"""
    
    # Check Python environment
    EXPECTED_PYTHON_PATH = "/project_ghent/allemerc/env/llm/bin/python"
    if sys.executable != EXPECTED_PYTHON_PATH:
        print(f"Warning: Expected Python at {EXPECTED_PYTHON_PATH}, got {sys.executable}")
    
    # Set up base paths
    BASE = "/project_ghent/allemerc"
    
    # Cache directories
    HF_HOME = f"{BASE}/.cache/huggingface"
    TRANSFORMERS_CACHE = f"{BASE}/.cache/huggingface/transformers"
    TORCH_HOME = f"{BASE}/.cache/torch"
    PIP_CACHE_DIR = f"{BASE}/.cache/pip"
    
    # Set environment variables
    os.environ.setdefault("HF_HOME", HF_HOME)
    os.environ.setdefault("TRANSFORMERS_CACHE", TRANSFORMERS_CACHE)
    os.environ.setdefault("HF_HUB_CACHE", f"{HF_HOME}/hub")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", f"{HF_HOME}/hub")
    os.environ.setdefault("TORCH_HOME", TORCH_HOME)
    os.environ.setdefault("PIP_CACHE_DIR", PIP_CACHE_DIR)
    os.environ.setdefault("XDG_CACHE_HOME", f"{BASE}/.cache")
    
    # Change to base directory
    os.chdir(BASE)
    
    # Load .env file
    env_path = os.path.join(BASE, ".env")
    load_dotenv(env_path, override=True)
    
    # Create cache directories
    for d in [HF_HOME, TRANSFORMERS_CACHE, TORCH_HOME, PIP_CACHE_DIR]:
        pathlib.Path(d).mkdir(parents=True, exist_ok=True)
    
    return BASE

def get_hf_token():
    """Get HuggingFace token from environment"""
    return os.getenv("HF_TOKEN")