"""Configuration settings for ROBOA"""

import os

import warnings; warnings.filterwarnings("ignore")

# Model loading flags
LOAD_JAMBA = True
LOAD_LLAMA_70B = True
LOAD_LLAMA_8B = True
LOAD_PYTHIA = True
LOAD_PYTHIA_6_9B = True
LOAD_MAMBA_7B = True
LOAD_MAMBA2 = True
LOAD_DEEPSEEK = False
LOAD_HUNYUAN = False
LOAD_GEMMA = False
LOAD_FALCON = False
LOAD_MIXTRAL = True
LOAD_NEMOTRON3 = True

# Quantization settings
FULL_JAMBA_PRECISION = False
FULL_LLAMA_PRECISION = False
FULL_HUNYUAN_PRECISION = False
FULL_GEMMA_PRECISION = False
FULL_FALCON_PRECISION = False
FULL_MIXTRAL_PRECISION = False
FULL_NEMOTRON3_PRECISION = True

# Results settings
NAME = "results"
DEBUG = False

# Colors for terminal output
BLUE = "\033[94m"
BLACK = "\033[0m"
GREEN = "\033[92m"
RED = "\033[91m"
CYAN = "\033[96m"
MAGENTA = "\033[95m"
YELLOW = "\033[93m"

# HuggingFace model identifiers
HF_MODELS = {
    "mamba": "state-spaces/mamba-2.8b-hf",
    "mamba_7b": "TRI-ML/mamba-7b-rw",
    "mamba2": "benchang1110/mamba2-2.7b-hf",
    "smol": "HuggingFaceTB/SmolLM3-3B",
    "llama": "meta-llama/Llama-3.3-70B-Instruct",
    "llama_8b": "meta-llama/Llama-3.1-8B-Instruct",
    "jamba": "ai21labs/AI21-Jamba-Mini-1.7",
    "pythia": "EleutherAI/pythia-2.8b",
    "pythia_6_9b": "EleutherAI/pythia-6.9b",
    "deepseek": "deepseek-ai/DeepSeek-V2-Lite-Chat",
    "hunyuan": "tencent-community/Hunyuan-A52B-Instruct",
    "gemma": "google/gemma-3-27b-it",
    "falcon": "tiiuae/Falcon-H1-34B-Instruct",
    "mixtral": "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "nemotron3": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
}

# Cache paths (set by env.py)
def get_cache_paths():
    """Get cache directory paths"""
    BASE = os.environ.get("HF_HOME", "/project_ghent/allemerc/.cache/huggingface")
    return {
        "HF_HOME": BASE,
        "TRANSFORMERS_CACHE": os.environ.get("TRANSFORMERS_CACHE", f"{BASE}/transformers")
    }