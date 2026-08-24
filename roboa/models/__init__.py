"""Model management module with memory-aware multi-GPU support"""

import warnings; warnings.filterwarnings("ignore")

from roboa.models.types import ModelBundle
from roboa.models.manager import ModelManager
from roboa.models.gpu_utils import (
    get_gpu_memory_info,
    get_max_memory_dict,
    get_device_map_for_model,
    print_actual_device_distribution,
    cleanup_gpu_memory,
    estimate_kv_cache_memory
)

__all__ = [
    "ModelBundle", 
    "ModelManager",
    "get_gpu_memory_info",
    "get_max_memory_dict",
    "get_device_map_for_model", 
    "print_actual_device_distribution",
    "cleanup_gpu_memory",
    "estimate_kv_cache_memory"
]