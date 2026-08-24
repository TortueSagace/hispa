"""Memory-aware GPU distribution utilities using HuggingFace Accelerate"""

import os
import torch
from typing import Dict, Optional, Union, List
from accelerate import infer_auto_device_map
from accelerate.utils import get_balanced_memory
from roboa import config

import warnings; warnings.filterwarnings("ignore")


# Set CUDA memory allocator for better handling of long sequences
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def get_gpu_memory_info() -> Dict[int, Dict[str, float]]:
    """
    Get detailed memory information about available GPUs.
    
    Returns:
        Dict mapping GPU ID to memory info in GiB
    """
    gpu_info = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            total_memory = torch.cuda.get_device_properties(i).total_memory
            # Get actual free memory, not just cached
            free_memory, _ = torch.cuda.mem_get_info(i)
            
            gpu_info[i] = {
                "name": torch.cuda.get_device_name(i),
                "total_gb": total_memory / (1024**3),
                "free_gb": free_memory / (1024**3),
                "used_gb": (total_memory - free_memory) / (1024**3)
            }
    return gpu_info


def get_max_memory_dict(
    safety_margin: float = 0.9,
    cpu_memory_gb: int = 48,
    max_gpus: Optional[int] = None,
    reserve_gb_per_gpu: float = 2.0
) -> Dict[Union[int, str], str]:
    """
    Create max_memory dict for model loading based on actual free memory.
    
    Args:
        safety_margin: Fraction of free memory to actually use (0.9 = use 90%)
        cpu_memory_gb: CPU memory limit in GB
        max_gpus: Maximum number of GPUs to use (None = use all)
        reserve_gb_per_gpu: Additional GB to reserve for KV cache per GPU
        
    Returns:
        Dict mapping device to memory limit string
    """
    max_memory = {}
    
    if torch.cuda.is_available():
        gpu_info = get_gpu_memory_info()
        num_gpus = min(len(gpu_info), max_gpus) if max_gpus else len(gpu_info)
        
        # For single GPU, be more aggressive with memory usage
        if num_gpus == 1:
            safety_margin = max(safety_margin, 0.98)  # Use 98% for single GPU
            reserve_gb_per_gpu = min(reserve_gb_per_gpu, 0.5)  # Minimal reserve
        
        print(f"\n{config.CYAN}GPU Memory Status:{config.BLACK}")
        for i in range(num_gpus):
            info = gpu_info[i]
            # Use free memory with safety margin and reserve for KV cache
            usable_memory = (info["free_gb"] * safety_margin) - reserve_gb_per_gpu
            usable_memory = max(usable_memory, 1.0)  # Minimum 1GB
            
            max_memory[i] = f"{usable_memory:.1f}GiB"
            
            print(f"  GPU {i} ({info['name']}): "
                  f"{info['total_gb']:.1f}GB total, "
                  f"{info['free_gb']:.1f}GB free, "
                  f"allocating {usable_memory:.1f}GB")
    
    # Add CPU memory
    max_memory["cpu"] = f"{cpu_memory_gb}GiB"
    
    return max_memory


def get_no_split_module_classes(model_name: str) -> List[str]:
    """
    Get list of module classes that should not be split across devices.
    
    Args:
        model_name: Name of the model to determine architecture
        
    Returns:
        List of module class names that should remain intact
    """
    model_lower = model_name.lower()
    
    # Base transformer blocks that should never be split
    no_split = []
    
    if "mixtral" in model_lower:
        # Mixtral-specific: keep MoE blocks and decoder layers intact
        no_split = [
            "MixtralDecoderLayer",
            "MixtralSparseMoeBlock",
            "MixtralBLockSparseTop2MLP",
            "MixtralExpertLayer"
        ]
    elif "llama" in model_lower:
        no_split = [
            "LlamaDecoderLayer",
            "LlamaRMSNorm",
            "LlamaRotaryEmbedding"
        ]
    elif "mamba" in model_lower:
        # Mamba state-space blocks
        no_split = [
            "MambaBlock",
            "MambaMixer",
            "MambaRMSNorm"
        ]
    elif "pythia" in model_lower:
        no_split = [
            "GPTNeoXLayer",
            "GPTNeoXMLP"
        ]
    elif "jamba" in model_lower:
        # Jamba hybrid architecture: Transformer + Mamba + MoE
        no_split = [
            "JambaAttentionDecoderLayer",
            "JambaMambaDecoderLayer",
            "JambaSparseMoeBlock",
            "HybridMambaAttentionDynamicCache"
        ]
    elif "smol" in model_lower:
        no_split = [
            "LlamaDecoderLayer",  # SmolLM uses Llama architecture
            "LlamaRMSNorm"
        ]
    else:
        # Generic transformer blocks
        no_split = [
            "TransformerBlock",
            "DecoderLayer",
            "EncoderLayer",
            "AttentionBlock"
        ]
    
    if config.DEBUG:
        print(f"{config.MAGENTA}No-split modules for {model_name}: {no_split}{config.BLACK}")
    
    return no_split


def create_memory_aware_device_map(
    model,
    model_name: str,
    max_memory: Optional[Dict] = None,
    no_split_module_classes: Optional[List[str]] = None
) -> Dict[str, Union[int, str]]:
    """
    Create a memory-aware device map using Accelerate's inference utilities.
    
    Args:
        model: The model or model config
        model_name: Name of the model for logging
        max_memory: Optional max memory dict, will be computed if not provided
        no_split_module_classes: Optional list of modules not to split
        
    Returns:
        Device map dictionary
    """
    try:
        # Get max memory if not provided
        if max_memory is None:
            # Get from config if available, otherwise use defaults
            safety_margin = getattr(config, 'GPU_MEMORY_SAFETY_MARGIN', 0.9)
            reserve_gb = getattr(config, 'KV_CACHE_RESERVE_GB', 2.0)
            max_memory = get_max_memory_dict(
                safety_margin=safety_margin,
                reserve_gb_per_gpu=reserve_gb
            )
        
        # Get no-split modules if not provided
        if no_split_module_classes is None:
            no_split_module_classes = get_no_split_module_classes(model_name)
        
        print(f"\n{config.CYAN}Computing memory-aware device map for {model_name}...{config.BLACK}")
        
        # Use Accelerate's intelligent device mapping
        device_map = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=no_split_module_classes,
            dtype=torch.bfloat16  # Assume bfloat16 for memory calculations
        )
        
        print(f"{config.GREEN}Device map computed successfully{config.BLACK}")
        return device_map
        
    except Exception as e:
        if config.DEBUG:
            print(f"{config.YELLOW}Failed to compute memory-aware device map: {e}{config.BLACK}")
        
        # Fallback strategies
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        
        if num_gpus > 1:
            print(f"{config.YELLOW}Falling back to 'balanced_low_0' strategy{config.BLACK}")
            return "balanced_low_0"  # Better than "auto" for multi-GPU
        else:
            return "auto"


def get_device_map_for_model(
    model_name: str,
    model_or_config=None,
    force_single_gpu: bool = False,
    is_quantized: bool = False
) -> Union[str, Dict]:
    """
    Get the optimal device map for a model based on available resources.
    
    Args:
        model_name: Name of the model
        model_or_config: Model instance or config
        force_single_gpu: Force use of single GPU even if multiple available
        is_quantized: Whether the model will be quantized (affects strategy)
        
    Returns:
        Device map (string strategy or dict)
    """
    if not torch.cuda.is_available():
        print(f"{config.RED}No CUDA devices available - using CPU{config.BLACK}")
        return "cpu"
    
    gpu_info = get_gpu_memory_info()
    num_gpus = len(gpu_info)
    
    if num_gpus == 0:
        print(f"{config.RED}No GPUs detected - using CPU{config.BLACK}")
        return "cpu"
    
    if force_single_gpu or num_gpus == 1:
        if config.DEBUG:
            info = gpu_info[0]
            print(f"{config.CYAN}Single GPU mode: {info['name']} "
                  f"({info['free_gb']:.1f}/{info['total_gb']:.1f}GB free){config.BLACK}")
        return "auto"
    
    # Multiple GPUs available
    if is_quantized:
        # For quantized models, use balanced strategy
        print(f"{config.CYAN}Using 'balanced' strategy for quantized model on {num_gpus} GPUs{config.BLACK}")
        return "balanced"
    elif model_or_config is not None:
        # For full precision with model/config available
        device_map = create_memory_aware_device_map(model_or_config, model_name)
        return device_map
    else:
        # No model provided, use balanced strategy
        print(f"{config.CYAN}Using 'balanced_low_0' for {num_gpus} GPUs{config.BLACK}")
        return "balanced_low_0"


def print_actual_device_distribution(model, model_name: str = "Model"):
    """
    Print the actual device distribution from a loaded model.
    
    Args:
        model: The loaded model with hf_device_map attribute
        model_name: Name for display
    """
    if not hasattr(model, 'hf_device_map'):
        return
    
    device_map = model.hf_device_map
    if not device_map:
        return
    
    # Group components by device
    device_components = {}
    for component, device in device_map.items():
        if device not in device_components:
            device_components[device] = []
        device_components[device].append(component)
    
    print(f"\n{config.GREEN}Actual {model_name} distribution:{config.BLACK}")
    
    for device in sorted(device_components.keys(), key=lambda x: (isinstance(x, str), x)):
        components = device_components[device]
        
        # Count different types of components
        layers = [c for c in components if any(x in c for x in ['layer', 'h.', 'block'])]
        embeddings = [c for c in components if 'embed' in c.lower() or 'wte' in c or 'wpe' in c]
        heads = [c for c in components if 'head' in c.lower() or 'lm_' in c]
        others = [c for c in components if c not in layers + embeddings + heads]
        
        # Format device name
        if isinstance(device, int):
            gpu_info = get_gpu_memory_info()
            if device in gpu_info:
                device_name = f"GPU {device} ({gpu_info[device]['name']})"
                # Show memory usage after loading
                used_before = gpu_info[device]['used_gb']
                torch.cuda.synchronize()  # Ensure memory is allocated
                _, current_free = torch.cuda.mem_get_info(device)
                current_used = gpu_info[device]['total_gb'] - (current_free / (1024**3))
                loaded_gb = current_used - used_before
                device_name += f" [{loaded_gb:.1f}GB loaded]"
            else:
                device_name = f"GPU {device}"
        elif device == "cpu":
            device_name = "CPU (offload)"
        else:
            device_name = str(device)
        
        # Build summary
        summary_parts = []
        if layers:
            summary_parts.append(f"{len(layers)} layers")
        if embeddings:
            summary_parts.append(f"{len(embeddings)} embeddings")
        if heads:
            summary_parts.append(f"{len(heads)} heads")
        if others:
            summary_parts.append(f"{len(others)} other")
        
        print(f"  {device_name}: {', '.join(summary_parts)}")
        
        # In debug mode, show some component names
        if config.DEBUG and len(components) <= 10:
            for comp in components[:5]:
                print(f"    - {comp}")
            if len(components) > 5:
                print(f"    ... and {len(components)-5} more")
    
    # Show memory summary
    if torch.cuda.is_available():
        print(f"\n{config.CYAN}GPU Memory after loading:{config.BLACK}")
        for i in range(torch.cuda.device_count()):
            mem_info = get_gpu_memory_info()[i]
            used_pct = (mem_info['used_gb'] / mem_info['total_gb']) * 100
            status = config.GREEN if used_pct < 80 else config.YELLOW if used_pct < 90 else config.RED
            print(f"  GPU {i}: {mem_info['used_gb']:.1f}/{mem_info['total_gb']:.1f}GB "
                  f"({status}{used_pct:.0f}%{config.BLACK} used)")


def cleanup_gpu_memory():
    """
    Clean up GPU memory caches - useful between model loads or after OOM.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        if config.DEBUG:
            print(f"{config.MAGENTA}GPU memory caches cleared{config.BLACK}")


def estimate_kv_cache_memory(
    batch_size: int,
    seq_length: int,
    num_layers: int,
    hidden_size: int,
    num_attention_heads: int,
    dtype: torch.dtype = torch.bfloat16
) -> float:
    """
    Estimate KV-cache memory requirements in GB.
    
    Args:
        batch_size: Batch size
        seq_length: Maximum sequence length
        num_layers: Number of transformer layers
        hidden_size: Hidden dimension size
        num_attention_heads: Number of attention heads
        dtype: Data type (for size calculation)
        
    Returns:
        Estimated KV-cache size in GB
    """
    # Each layer needs K and V caches
    head_dim = hidden_size // num_attention_heads
    
    # KV cache size per layer: 2 * batch * heads * seq_len * head_dim
    cache_per_layer = 2 * batch_size * num_attention_heads * seq_length * head_dim
    
    # Total for all layers
    total_cache = cache_per_layer * num_layers
    
    # Convert to bytes based on dtype
    bytes_per_element = 2 if dtype in [torch.float16, torch.bfloat16] else 4
    total_bytes = total_cache * bytes_per_element
    
    # Convert to GB
    total_gb = total_bytes / (1024**3)
    
    return total_gb