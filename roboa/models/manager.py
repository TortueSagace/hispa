"""Model manager with lazy loading and automatic memory management"""

import time
import torch
from typing import Dict, List, Optional
from roboa.models.types import ModelBundle
from roboa.models.gpu_utils import cleanup_gpu_memory, get_gpu_memory_info
from roboa import config

import warnings; warnings.filterwarnings("ignore")


class ModelManager:
    """Manages model loading with lazy per-model loading and memory management"""
    _instance = None
    _bundles = None
    _available_models = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
            cls._instance._bundles = {}
            cls._instance._initialize_available_models()
        return cls._instance
    
    def _initialize_available_models(self):
        """Define available models and their loading functions"""
        from roboa.models.loaders import (
            load_mamba, load_smol, load_pythia, load_pythia_6_9b, load_deepseek,
            load_llama, load_llama_8b, load_jamba, load_mixtral, load_hunyuan,
            load_gemma, load_falcon, load_mamba_7b, load_mamba2, load_nemotron3
        )
        
        self._available_models = {
            "mamba": load_mamba,
            "mamba_7b": load_mamba_7b,
            "mamba2": load_mamba2,
            "smol": load_smol,
            "llama": load_llama,
            "llama_8b": load_llama_8b,
            "jamba": load_jamba,
            "pythia": load_pythia,
            "pythia_6_9b": load_pythia_6_9b,
            #"deepseek": load_deepseek,  <-- removed broken models for now
            #"hunyuan": load_hunyuan,
            #"gemma": load_gemma,
            #"falcon": load_falcon,
            "mixtral": load_mixtral,
            "nemotron3": load_nemotron3,
        }
    
    def _check_memory_before_load(self, model_key: str):
        """Check if there's enough memory to load a model"""
        if not torch.cuda.is_available():
            return
        
        gpu_info = get_gpu_memory_info()
        if not gpu_info:
            return
        
        # Estimate required memory based on model
        model_memory_gb = {
            "mamba": 6,      # 2.8B model
            "mamba_7b": 15,  # 7B model
            "mamba2": 6,     # 2.7B model
            "smol": 7,       # 3B model  
            "pythia": 6,     # 2.8B model
            "pythia_6_9b": 15,  # 6.9B model
            "llama": 140 if getattr(config, 'FULL_LLAMA_PRECISION', False) else 40,  # 70B
            "llama_8b": 18,  # 8B model
            "jamba": 130 if getattr(config, 'FULL_JAMBA_PRECISION', False) else 30,  # 52B
            "mixtral": 130 if getattr(config, 'FULL_MIXTRAL_PRECISION', False) else 30 # 49B
        }
        
        required_gb = model_memory_gb.get(model_key, 10)  # Default 10GB
        
        # Check available memory
        total_free = sum(info['free_gb'] for info in gpu_info.values())
        
        if total_free < required_gb * 1.2:  # 20% safety margin
            print(f"{config.YELLOW}Warning: Low GPU memory for {model_key}{config.BLACK}")
            print(f"  Available: {total_free:.1f}GB, Recommended: {required_gb*1.2:.1f}GB")
            
            # Suggest cleanup
            if self._bundles:
                print(f"{config.CYAN}Consider unloading other models with unload_model(){config.BLACK}")
    
    def get_bundle(self, model_key: str) -> ModelBundle:
        """Get a single model bundle, loading it if necessary"""
        if model_key not in self._available_models:
            raise ValueError(f"Model '{model_key}' not available. Available: {list(self._available_models.keys())}")
        
        if model_key not in self._bundles:
            # Check memory before loading
            self._check_memory_before_load(model_key)
            
            # Clean GPU memory if configured
            if getattr(config, 'AUTO_CLEANUP_GPU_MEMORY', True):
                cleanup_gpu_memory()
            
            print(f"\n{config.CYAN}{'='*70}{config.BLACK}")
            print(f"{config.CYAN}Loading {model_key} model (on demand){config.BLACK}")
            print(f"{config.CYAN}{'='*70}{config.BLACK}\n")
            
            try:
                self._bundles[model_key] = self._available_models[model_key]()
                print(f"{config.GREEN}Model '{model_key}' loaded and cached{config.BLACK}\n")
                
                # Run cleanup after loading to free temporary buffers
                if getattr(config, 'AUTO_CLEANUP_GPU_MEMORY', True):
                    cleanup_gpu_memory()
                    
            except torch.cuda.OutOfMemoryError as e:
                print(f"{config.RED}GPU OOM Error loading {model_key}!{config.BLACK}")
                print(f"{config.YELLOW}Try:{config.BLACK}")
                print(f"  1. Unload other models: manager.unload_model('model_name')")
                print(f"  2. Use quantized version (set FULL_*_PRECISION=False)")
                print(f"  3. Reduce batch size or sequence length")
                raise e
        else:
            if config.DEBUG:
                print(f"{config.MAGENTA}Model '{model_key}' already loaded, using cached version{config.BLACK}")
        
        return self._bundles[model_key]
    
    def unload_model(self, model_key: str):
        """Unload a specific model to free memory"""
        if model_key in self._bundles:
            bundle = self._bundles[model_key]
            
            # Delete model and tokenizer
            del bundle.model
            del bundle.tok
            del self._bundles[model_key]
            
            # Force cleanup
            cleanup_gpu_memory()
            
            print(f"{config.GREEN}Model '{model_key}' unloaded and memory freed{config.BLACK}")
        else:
            print(f"{config.YELLOW}Model '{model_key}' not loaded{config.BLACK}")
    
    def unload_all_models(self):
        """Unload all models to free memory"""
        models_to_unload = list(self._bundles.keys())
        for model_key in models_to_unload:
            self.unload_model(model_key)
        print(f"{config.GREEN}All models unloaded{config.BLACK}")
    
    def get_memory_status(self) -> Dict:
        """Get current GPU memory status"""
        if not torch.cuda.is_available():
            return {"status": "No CUDA available"}
        
        gpu_info = get_gpu_memory_info()
        loaded_models = list(self._bundles.keys())
        
        status = {
            "loaded_models": loaded_models,
            "gpu_memory": {}
        }
        
        for gpu_id, info in gpu_info.items():
            used_pct = (info['used_gb'] / info['total_gb']) * 100
            status["gpu_memory"][f"GPU{gpu_id}"] = {
                "name": info['name'],
                "used_gb": round(info['used_gb'], 1),
                "free_gb": round(info['free_gb'], 1),
                "total_gb": round(info['total_gb'], 1),
                "used_percent": round(used_pct, 1)
            }
        
        return status
    
    def print_memory_status(self):
        """Print formatted memory status"""
        status = self.get_memory_status()
        
        print(f"\n{config.CYAN}=== Memory Status ==={config.BLACK}")
        
        if status.get("loaded_models"):
            print(f"Loaded models: {', '.join(status['loaded_models'])}")
        else:
            print("No models loaded")
        
        print(f"\n{config.CYAN}GPU Memory:{config.BLACK}")
        for gpu_name, info in status.get("gpu_memory", {}).items():
            used_pct = info['used_percent']
            color = config.GREEN if used_pct < 70 else config.YELLOW if used_pct < 90 else config.RED
            
            print(f"  {gpu_name} ({info['name']}): "
                  f"{info['used_gb']}/{info['total_gb']}GB "
                  f"({color}{used_pct}%{config.BLACK} used)")
    
    def get_bundles(self) -> Dict[str, ModelBundle]:
        """Get all currently loaded models"""
        return self._bundles
    
    def get_loaded_models(self) -> List[str]:
        """Return list of currently loaded model keys"""
        return list(self._bundles.keys())
    
    def get_available_models(self) -> List[str]:
        """Return list of all available model keys"""
        return list(self._available_models.keys())