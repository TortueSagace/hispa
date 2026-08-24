"""Model loading functions with memory-aware multi-GPU support"""

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from roboa import config
from roboa.env import get_hf_token
from roboa.models.types import ModelBundle
from roboa.models.gpu_utils import (
    get_device_map_for_model,
    print_actual_device_distribution,
    cleanup_gpu_memory,
    get_max_memory_dict,
    get_no_split_module_classes,
    get_gpu_memory_info
)

import warnings; warnings.filterwarnings("ignore")


def _set_pad(tok):
    """Set padding token if not present"""
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id


def _get_cache_dir():
    """Get transformer cache directory"""
    return config.get_cache_paths()["TRANSFORMERS_CACHE"]


def _check_flash_attention(model, model_name):
    """Check if flash attention is enabled for the model"""
    if hasattr(model.config, "_attn_implementation"):
        print(f"{config.MAGENTA}Attention implementation for {model_name}: {model.config._attn_implementation}{config.BLACK}")
    else:
        print(f"{config.RED}Warning: Flash attention is not enabled for {model_name}. This will lead to suboptimal performance.{config.BLACK}")


def load_mamba() -> ModelBundle:
    """Load Mamba 2.8B model"""
    t0 = time.time()
    cache_dir = _get_cache_dir()

    # Clean GPU memory before loading
    cleanup_gpu_memory()

    mamba_tok = AutoTokenizer.from_pretrained(
        config.HF_MODELS["mamba"],
        cache_dir=cache_dir
    )
    _set_pad(mamba_tok)

    print(f"{config.CYAN}Loading Mamba-2.8B (full precision)...{config.BLACK}")

    # Load config first for device mapping
    mamba_config = AutoConfig.from_pretrained(
        config.HF_MODELS["mamba"],
        cache_dir=cache_dir,
        trust_remote_code=True
    )

    # Get device map (Mamba uses special handling as state-space model)
    device_map = get_device_map_for_model("Mamba-2.8B", mamba_config)

    mamba = AutoModelForCausalLM.from_pretrained(
        config.HF_MODELS["mamba"],
        cache_dir=cache_dir,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    # Print actual device distribution
    print_actual_device_distribution(mamba, "Mamba-2.8B")

    if config.DEBUG:
        print(f"{config.MAGENTA}Being a state space model, Mamba does not support flash attention.{config.BLACK}")

    print(f"{config.GREEN}Mamba ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle("mamba-2.8b-hf", mamba, mamba_tok)


def load_mamba_7b() -> ModelBundle:
    """Load Mamba 7B model"""
    if not config.LOAD_MAMBA_7B:
        raise ValueError("Mamba 7B loading is disabled. Set LOAD_MAMBA_7B=True to enable.")

    t0 = time.time()
    cache_dir = _get_cache_dir()

    # Clean GPU memory before loading
    cleanup_gpu_memory()

    mamba_7b_tok = AutoTokenizer.from_pretrained(
        config.HF_MODELS["mamba_7b"],
        cache_dir=cache_dir
    )
    _set_pad(mamba_7b_tok)

    print(f"{config.CYAN}Loading Mamba-7B (full precision)...{config.BLACK}")

    # Load config first for device mapping
    mamba_7b_config = AutoConfig.from_pretrained(
        config.HF_MODELS["mamba_7b"],
        cache_dir=cache_dir,
        trust_remote_code=True
    )

    # Get device map (Mamba uses special handling as state-space model)
    device_map = get_device_map_for_model("Mamba-7B", mamba_7b_config)

    mamba_7b = AutoModelForCausalLM.from_pretrained(
        config.HF_MODELS["mamba_7b"],
        cache_dir=cache_dir,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    # Print actual device distribution
    print_actual_device_distribution(mamba_7b, "Mamba-7B")

    if config.DEBUG:
        print(f"{config.MAGENTA}Being a state space model, Mamba does not support flash attention.{config.BLACK}")

    print(f"{config.GREEN}Mamba-7B ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle("mamba-7b-rw", mamba_7b, mamba_7b_tok)


def load_smol() -> ModelBundle:
    """Load SmolLM3 3B model"""
    t0 = time.time()
    cache_dir = _get_cache_dir()
    token = get_hf_token()

    # Clean GPU memory before loading
    cleanup_gpu_memory()

    print(f"{config.CYAN}Loading SmolLM3-3B (full precision)...{config.BLACK}")

    smol_tok = AutoTokenizer.from_pretrained(
        config.HF_MODELS["smol"],
        token=token,
        cache_dir=cache_dir
    )
    _set_pad(smol_tok)

    # Load config first for device mapping
    smol_config = AutoConfig.from_pretrained(
        config.HF_MODELS["smol"],
        token=token,
        cache_dir=cache_dir
    )

    # Get device map
    device_map = get_device_map_for_model("SmolLM3-3B", smol_config)

    smol = AutoModelForCausalLM.from_pretrained(
        config.HF_MODELS["smol"],
        token=token,
        cache_dir=cache_dir,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )

    smol.config.pad_token_id = smol.config.eos_token_id
    smol.config.bos_token_id = getattr(smol.config, "bos_token_id", None) or smol_tok.bos_token_id

    # Print actual device distribution
    print_actual_device_distribution(smol, "SmolLM3-3B")

    if config.DEBUG:
        _check_flash_attention(smol, "SmolLM3-3B")

    print(f"{config.GREEN}Smol ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle("SmolLM3-3B", smol, smol_tok)


def load_pythia() -> ModelBundle:
    """Load Pythia 2.8B model"""
    if not config.LOAD_PYTHIA:
        raise ValueError("Pythia loading is disabled. Set LOAD_PYTHIA=True to enable.")

    t0 = time.time()
    cache_dir = _get_cache_dir()
    token = get_hf_token()

    # Clean GPU memory before loading
    cleanup_gpu_memory()

    print(f"{config.CYAN}Loading Pythia-2.8B (full precision)...{config.BLACK}")

    pythia_tok = AutoTokenizer.from_pretrained(
        config.HF_MODELS["pythia"],
        token=token,
        cache_dir=cache_dir
    )
    _set_pad(pythia_tok)

    # Load config first for device mapping
    pythia_config = AutoConfig.from_pretrained(
        config.HF_MODELS["pythia"],
        token=token,
        cache_dir=cache_dir
    )

    # Get device map
    device_map = get_device_map_for_model("Pythia-2.8B", pythia_config)

    pythia = AutoModelForCausalLM.from_pretrained(
        config.HF_MODELS["pythia"],
        token=token,
        cache_dir=cache_dir,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )

    # Print actual device distribution
    print_actual_device_distribution(pythia, "Pythia-2.8B")

    if config.DEBUG:
        _check_flash_attention(pythia, "Pythia-2.8B")

    print(f"{config.GREEN}Pythia ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle("pythia-2.8b", pythia, pythia_tok)


def load_pythia_6_9b() -> ModelBundle:
    """Load Pythia 6.9B model"""
    if not getattr(config, 'LOAD_PYTHIA_6_9B', True):
        raise ValueError("Pythia 6.9B loading is disabled. Set LOAD_PYTHIA_6_9B=True to enable.")

    t0 = time.time()
    cache_dir = _get_cache_dir()
    token = get_hf_token()

    # Clean GPU memory before loading
    cleanup_gpu_memory()

    print(f"{config.CYAN}Loading Pythia-6.9B (full precision)...{config.BLACK}")

    pythia_6_9b_tok = AutoTokenizer.from_pretrained(
        config.HF_MODELS["pythia_6_9b"],
        token=token,
        cache_dir=cache_dir
    )
    _set_pad(pythia_6_9b_tok)

    # Load config first for device mapping
    pythia_6_9b_config = AutoConfig.from_pretrained(
        config.HF_MODELS["pythia_6_9b"],
        token=token,
        cache_dir=cache_dir
    )

    # Get device map
    device_map = get_device_map_for_model("Pythia-6.9B", pythia_6_9b_config)

    pythia_6_9b = AutoModelForCausalLM.from_pretrained(
        config.HF_MODELS["pythia_6_9b"],
        token=token,
        cache_dir=cache_dir,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )

    # Print actual device distribution
    print_actual_device_distribution(pythia_6_9b, "Pythia-6.9B")

    if config.DEBUG:
        _check_flash_attention(pythia_6_9b, "Pythia-6.9B")

    print(f"{config.GREEN}Pythia 6.9B ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle("pythia-6.9b", pythia_6_9b, pythia_6_9b_tok)


def load_deepseek() -> ModelBundle:
    """Load DeepSeek V2 Lite Chat model"""
    raise NotImplementedError("DeepSeek loading is not yet implemented.")


def load_llama() -> ModelBundle:
    """Load Llama 3.3 70B Instruct model"""
    if not config.LOAD_LLAMA_70B:
        raise ValueError("Llama 70B loading is disabled. Set LOAD_LLAMA_70B=True to enable.")

    t0 = time.time()
    cache_dir = _get_cache_dir()
    token = get_hf_token()

    # Clean GPU memory before loading
    cleanup_gpu_memory()

    # Load config first for device mapping
    llama_config = AutoConfig.from_pretrained(
        config.HF_MODELS["llama"],
        token=token,
        cache_dir=cache_dir
    )

    # Get device map - especially important for 70B model
    device_map = get_device_map_for_model("Llama-3.3-70B", llama_config)

    if config.FULL_LLAMA_PRECISION:
        print(f"{config.CYAN}Loading Llama-3.3-70B-Instruct (full precision)...{config.BLACK}")
        llama_tok = AutoTokenizer.from_pretrained(
            config.HF_MODELS["llama"],
            token=token,
            cache_dir=cache_dir
        )
        _set_pad(llama_tok)

        llama = AutoModelForCausalLM.from_pretrained(
            config.HF_MODELS["llama"],
            token=token,
            cache_dir=cache_dir,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            low_cpu_mem_usage=True,
        )
    else:
        print(f"{config.CYAN}Loading Llama-3.3-70B-Instruct (4-bit quantization)...{config.BLACK}")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

        llama_tok = AutoTokenizer.from_pretrained(
            config.HF_MODELS["llama"],
            token=token,
            cache_dir=cache_dir
        )
        _set_pad(llama_tok)

        # Get max memory for quantized model
        max_memory = get_max_memory_dict(safety_margin=0.85, reserve_gb_per_gpu=3.0)

        llama = AutoModelForCausalLM.from_pretrained(
            config.HF_MODELS["llama"],
            token=token,
            cache_dir=cache_dir,
            quantization_config=bnb_config,
            device_map=device_map,
            max_memory=max_memory,
            low_cpu_mem_usage=True,
        )

    llama.config.pad_token_id = llama.config.eos_token_id
    llama.config.bos_token_id = getattr(llama.config, "bos_token_id", None) or llama_tok.bos_token_id

    # Print actual device distribution
    print_actual_device_distribution(llama, "Llama-3.3-70B-Instruct")

    if config.DEBUG:
        _check_flash_attention(llama, "Llama-3.3-70B-Instruct")

    print(f"{config.GREEN}Llama ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle("Llama-3.3-70B-Instruct", llama, llama_tok)


def load_llama_8b() -> ModelBundle:
    """Load Llama 3.1 8B Instruct model"""
    t0 = time.time()
    cache_dir = _get_cache_dir()
    token = get_hf_token()

    # Clean GPU memory before loading
    cleanup_gpu_memory()

    print(f"{config.CYAN}Loading Llama-3.1-8B-Instruct (full precision)...{config.BLACK}")

    llama_8b_tok = AutoTokenizer.from_pretrained(
        config.HF_MODELS["llama_8b"],
        token=token,
        cache_dir=cache_dir
    )
    _set_pad(llama_8b_tok)

    # Load config first for device mapping
    llama_8b_config = AutoConfig.from_pretrained(
        config.HF_MODELS["llama_8b"],
        token=token,
        cache_dir=cache_dir
    )

    # Get device map
    device_map = get_device_map_for_model("Llama-3.1-8B", llama_8b_config)

    llama_8b = AutoModelForCausalLM.from_pretrained(
        config.HF_MODELS["llama_8b"],
        token=token,
        cache_dir=cache_dir,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )

    llama_8b.config.pad_token_id = llama_8b.config.eos_token_id
    llama_8b.config.bos_token_id = getattr(llama_8b.config, "bos_token_id", None) or llama_8b_tok.bos_token_id

    # Print actual device distribution
    print_actual_device_distribution(llama_8b, "Llama-3.1-8B-Instruct")

    if config.DEBUG:
        _check_flash_attention(llama_8b, "Llama-3.1-8B-Instruct")

    print(f"{config.GREEN}Llama 8B ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle("Llama-3.1-8B-Instruct", llama_8b, llama_8b_tok)


def load_nemotron3() -> ModelBundle:
    """
    Load NVIDIA Nemotron 3 model (supports both Nemotron-3 8B and Nemotron-3 Nano style repos).

    Expected config entries:
      - config.HF_MODELS["nemotron3"] : HF model id
      - optional config.LOAD_NEMOTRON3 : gate (defaults to True if missing)
      - optional config.FULL_NEMOTRON3_PRECISION : full precision vs 4-bit (defaults to True if missing)
    """
    if not getattr(config, "LOAD_NEMOTRON3", True):
        raise ValueError("Nemotron 3 loading is disabled. Set LOAD_NEMOTRON3=True to enable.")

    t0 = time.time()
    cache_dir = _get_cache_dir()
    token = get_hf_token()

    # Clean GPU memory before loading
    cleanup_gpu_memory()

    model_id = config.HF_MODELS["nemotron3"]
    model_name = "Nemotron-3"

    # Tokenizer (some Nemotron repos may require remote code; keep this robust)
    try:
        nemotron_tok = AutoTokenizer.from_pretrained(
            model_id,
            token=token,
            cache_dir=cache_dir,
            trust_remote_code=True
        )
    except TypeError:
        nemotron_tok = AutoTokenizer.from_pretrained(
            model_id,
            token=token,
            cache_dir=cache_dir
        )
    _set_pad(nemotron_tok)

    # Config first (robust to repos that do/don't need remote code)
    try:
        nemotron_config = AutoConfig.from_pretrained(
            model_id,
            token=token,
            cache_dir=cache_dir,
            trust_remote_code=True
        )
    except TypeError:
        nemotron_config = AutoConfig.from_pretrained(
            model_id,
            token=token,
            cache_dir=cache_dir
        )

    device_map = get_device_map_for_model(model_name, nemotron_config)

    full_precision = getattr(config, "FULL_NEMOTRON3_PRECISION", True)
    if full_precision:
        print(f"{config.CYAN}Loading {model_name} (full precision)...{config.BLACK}")
        try:
            nemotron = AutoModelForCausalLM.from_pretrained(
                model_id,
                token=token,
                cache_dir=cache_dir,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
        except TypeError:
            nemotron = AutoModelForCausalLM.from_pretrained(
                model_id,
                token=token,
                cache_dir=cache_dir,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
                low_cpu_mem_usage=True,
            )
    else:
        print(f"{config.CYAN}Loading {model_name} (4-bit quantization)...{config.BLACK}")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

        # For quantized multi-GPU, be explicit with max_memory
        max_memory = get_max_memory_dict(safety_margin=0.85, reserve_gb_per_gpu=3.0)

        try:
            nemotron = AutoModelForCausalLM.from_pretrained(
                model_id,
                token=token,
                cache_dir=cache_dir,
                quantization_config=bnb_config,
                device_map=device_map,
                max_memory=max_memory,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                offload_buffers=True,
            )
        except TypeError:
            nemotron = AutoModelForCausalLM.from_pretrained(
                model_id,
                token=token,
                cache_dir=cache_dir,
                quantization_config=bnb_config,
                device_map=device_map,
                max_memory=max_memory,
                low_cpu_mem_usage=True,
                offload_buffers=True,
            )

    nemotron.config.pad_token_id = nemotron.config.eos_token_id
    nemotron.config.bos_token_id = getattr(nemotron.config, "bos_token_id", None) or nemotron_tok.bos_token_id

    # Print actual device distribution
    print_actual_device_distribution(nemotron, model_name)

    if config.DEBUG:
        _check_flash_attention(nemotron, model_name)

    print(f"{config.GREEN}{model_name} ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle(model_name, nemotron, nemotron_tok)


def load_jamba() -> ModelBundle:
    """Load Jamba Mini model - Hybrid Transformer-SSM-MoE (52B params, 12B active)"""
    if not config.LOAD_JAMBA:
        raise ValueError("Jamba loading is disabled. Set LOAD_JAMBA=True to enable.")

    t0 = time.time()
    cache_dir = _get_cache_dir()
    token = get_hf_token()

    if config.DEBUG:
        print(f"{config.MAGENTA}[DEBUG] Starting Jamba loading process...{config.BLACK}")
        print(f"{config.MAGENTA}[DEBUG] Cache dir: {cache_dir}{config.BLACK}")

    # Clean GPU memory before loading - critical for MoE models
    cleanup_gpu_memory()

    if config.DEBUG:
        print(f"{config.MAGENTA}[DEBUG] Loading Jamba config from HuggingFace...{config.BLACK}")

    # Load config first for device mapping
    jamba_config = AutoConfig.from_pretrained(
        config.HF_MODELS["jamba"],
        token=token,
        cache_dir=cache_dir,
        trust_remote_code=True
    )

    if config.DEBUG:
        print(f"{config.MAGENTA}[DEBUG] Jamba config loaded successfully{config.BLACK}")
        print(f"{config.MAGENTA}[DEBUG] Model has {getattr(jamba_config, 'num_hidden_layers', 'unknown')} layers{config.BLACK}")

    if config.FULL_JAMBA_PRECISION:
        print(f"{config.CYAN}Loading Jamba-Mini (full precision)...{config.BLACK}")
        print(f"{config.YELLOW}Warning: Full precision Jamba MoE (52B params) requires significant memory!{config.BLACK}")

        if config.DEBUG:
            print(f"{config.MAGENTA}[DEBUG] Loading tokenizer...{config.BLACK}")

        jamba_tok = AutoTokenizer.from_pretrained(
            config.HF_MODELS["jamba"],
            token=token,
            cache_dir=cache_dir
        )
        _set_pad(jamba_tok)

        if config.DEBUG:
            print(f"{config.MAGENTA}[DEBUG] Getting device map for full precision model...{config.BLACK}")

        # Get device map with special MoE handling
        device_map = get_device_map_for_model("Jamba-Mini", jamba_config)

        # For full precision MoE, be conservative with memory
        max_memory = get_max_memory_dict(safety_margin=0.8, reserve_gb_per_gpu=4.0)

        if config.DEBUG:
            print(f"{config.MAGENTA}[DEBUG] Device map: {device_map}{config.BLACK}")
            print(f"{config.MAGENTA}[DEBUG] Max memory: {max_memory}{config.BLACK}")
            print(f"{config.MAGENTA}[DEBUG] Loading full precision model...{config.BLACK}")

        jamba = AutoModelForCausalLM.from_pretrained(
            config.HF_MODELS["jamba"],
            token=token,
            cache_dir=cache_dir,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            max_memory=max_memory,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    else:
        print(f"{config.CYAN}Loading Jamba-Mini (4-bit quantization)...{config.BLACK}")
        print(f"{config.GREEN}Using 4-bit quantization for better memory efficiency with hybrid MoE{config.BLACK}")

        if config.DEBUG:
            print(f"{config.MAGENTA}[DEBUG] Setting up 4-bit quantization config...{config.BLACK}")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,  # Extra compression for MoE
            bnb_4bit_quant_type="nf4"
        )

        if config.DEBUG:
            print(f"{config.MAGENTA}[DEBUG] Loading tokenizer...{config.BLACK}")

        jamba_tok = AutoTokenizer.from_pretrained(
            config.HF_MODELS["jamba"],
            token=token,
            cache_dir=cache_dir
        )
        _set_pad(jamba_tok)

        # For quantized MoE models on multi-GPU, we need explicit control
        num_gpus = torch.cuda.device_count()

        if config.DEBUG:
            print(f"{config.MAGENTA}[DEBUG] Detected {num_gpus} GPUs{config.BLACK}")

        if num_gpus > 1:
            if config.DEBUG:
                print(f"{config.MAGENTA}[DEBUG] Multi-GPU setup detected, calculating memory distribution...{config.BLACK}")

            # Force distribution across GPUs with explicit max_memory
            # Be more aggressive with memory limits to force splitting
            max_memory = {}
            gpu_info = get_gpu_memory_info()

            if config.DEBUG:
                print(f"{config.MAGENTA}[DEBUG] GPU memory info retrieved:{config.BLACK}")
                for gpu_id, info in gpu_info.items():
                    print(f"{config.MAGENTA}[DEBUG]   GPU {gpu_id}: {info['free_gb']:.1f}GB free / {info['total_gb']:.1f}GB total{config.BLACK}")

            # Calculate per-GPU allocation for quantized model
            # Jamba quantized is ~13GB, so split evenly + reserve for KV cache
            per_gpu_allocation = 25.0  # GB per GPU for model weights
            kv_cache_reserve = 4.0     # GB reserved for KV cache with 32k context

            if config.DEBUG:
                print(f"{config.MAGENTA}[DEBUG] Target allocation: {per_gpu_allocation}GB model + {kv_cache_reserve}GB KV cache per GPU{config.BLACK}")

            for i in range(num_gpus):
                available = gpu_info[i]["free_gb"]
                # Allocate min of available memory or our target allocation
                allocated = min(available * 0.85, per_gpu_allocation + kv_cache_reserve)
                max_memory[i] = f"{allocated:.1f}GiB"
                print(f"{config.CYAN}GPU {i}: Allocating {allocated:.1f}GB for Jamba{config.BLACK}")

                if config.DEBUG:
                    print(f"{config.MAGENTA}[DEBUG]   GPU {i}: {available:.1f}GB available -> {allocated:.1f}GB allocated{config.BLACK}")

            # Add CPU memory for offloading if needed
            max_memory["cpu"] = "48GiB"

            if config.DEBUG:
                print(f"{config.MAGENTA}[DEBUG] Final max_memory dict: {max_memory}{config.BLACK}")

            # Use balanced to force multi-GPU usage
            device_map = "balanced"
            print(f"{config.CYAN}Forcing balanced distribution across {num_gpus} GPUs{config.BLACK}")

            if config.DEBUG:
                print(f"{config.MAGENTA}[DEBUG] Using device_map='balanced' strategy{config.BLACK}")
        else:
            if config.DEBUG:
                print(f"{config.MAGENTA}[DEBUG] Single GPU setup, using standard allocation{config.BLACK}")

            # Single GPU - use standard approach
            max_memory = get_max_memory_dict(
                safety_margin=0.85,
                reserve_gb_per_gpu=4.0
            )
            device_map = "auto"

            if config.DEBUG:
                print(f"{config.MAGENTA}[DEBUG] Single GPU max_memory: {max_memory}{config.BLACK}")
                print(f"{config.MAGENTA}[DEBUG] Using device_map='auto'{config.BLACK}")

        if config.DEBUG:
            print(f"{config.MAGENTA}[DEBUG] Starting model loading from HuggingFace...{config.BLACK}")
            print(f"{config.MAGENTA}[DEBUG] Model path: {config.HF_MODELS['jamba']}{config.BLACK}")

        jamba = AutoModelForCausalLM.from_pretrained(
            config.HF_MODELS["jamba"],
            token=token,
            cache_dir=cache_dir,
            quantization_config=bnb_config,
            device_map=device_map,
            max_memory=max_memory,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            offload_buffers=True,  # Enable buffer offloading for memory efficiency
        )

        if config.DEBUG:
            print(f"{config.MAGENTA}[DEBUG] Model loaded successfully{config.BLACK}")

    jamba.config.pad_token_id = jamba.config.eos_token_id
    jamba.config.bos_token_id = getattr(jamba.config, "bos_token_id", None) or jamba_tok.bos_token_id

    # Print actual device distribution - especially important for MoE
    print_actual_device_distribution(jamba, "Jamba-Mini 1.7")

    if config.DEBUG:
        _check_flash_attention(jamba, "Jamba-Mini 1.7")
        print(f"{config.MAGENTA}Hybrid MoE model loaded (52B params, 12B active per token){config.BLACK}")

    print(f"{config.GREEN}Jamba ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle("AI21-Jamba-Mini", jamba, jamba_tok)


def load_mixtral() -> ModelBundle:
    """Load Mixtral 8x7B Instruct model - MoE architecture with special handling"""
    if not config.LOAD_MIXTRAL:
        raise ValueError("Mixtral loading is disabled. Set LOAD_MIXTRAL=True to enable.")

    t0 = time.time()
    cache_dir = _get_cache_dir()
    token = get_hf_token()

    # Clean GPU memory before loading - critical for MoE models
    cleanup_gpu_memory()

    # Load config first for device mapping
    mixtral_config = AutoConfig.from_pretrained(
        config.HF_MODELS["mixtral"],
        token=token,
        cache_dir=cache_dir
    )

    if config.FULL_MIXTRAL_PRECISION:
        print(f"{config.CYAN}Loading Mixtral-8x7B-Instruct (full precision)...{config.BLACK}")
        print(f"{config.YELLOW}Warning: Full precision Mixtral requires significant memory!{config.BLACK}")

        mixtral_tok = AutoTokenizer.from_pretrained(
            config.HF_MODELS["mixtral"],
            token=token,
            cache_dir=cache_dir
        )
        _set_pad(mixtral_tok)

        # Get device map with special MoE handling
        device_map = get_device_map_for_model("Mixtral-8x7B", mixtral_config)

        # For full precision MoE, be conservative with memory
        max_memory = get_max_memory_dict(safety_margin=0.8, reserve_gb_per_gpu=4.0)

        mixtral = AutoModelForCausalLM.from_pretrained(
            config.HF_MODELS["mixtral"],
            token=token,
            cache_dir=cache_dir,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            max_memory=max_memory,
            low_cpu_mem_usage=True,
        )
    else:
        print(f"{config.CYAN}Loading Mixtral-8x7B-Instruct (4-bit quantization)...{config.BLACK}")
        print(f"{config.GREEN}Using 4-bit quantization for better memory efficiency with MoE{config.BLACK}")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,  # Extra compression for MoE
            bnb_4bit_quant_type="nf4"
        )

        mixtral_tok = AutoTokenizer.from_pretrained(
            config.HF_MODELS["mixtral"],
            token=token,
            cache_dir=cache_dir
        )
        _set_pad(mixtral_tok)

        # For quantized MoE models on multi-GPU, we need explicit control
        num_gpus = torch.cuda.device_count()
        if num_gpus > 1:
            # Force distribution across GPUs with explicit max_memory
            # Be more aggressive with memory limits to force splitting
            max_memory = {}
            gpu_info = get_gpu_memory_info()

            # Calculate per-GPU allocation for quantized model
            # Mixtral quantized is ~24GB, so split evenly + reserve for KV cache
            per_gpu_allocation = 25.0  # GB per GPU for model weights
            kv_cache_reserve = 4.0     # GB reserved for KV cache with 32k context

            for i in range(num_gpus):
                available = gpu_info[i]["free_gb"]
                # Allocate min of available memory or our target allocation
                allocated = min(available * 0.85, per_gpu_allocation + kv_cache_reserve)
                max_memory[i] = f"{allocated:.1f}GiB"
                print(f"{config.CYAN}GPU {i}: Allocating {allocated:.1f}GB for Mixtral{config.BLACK}")

            # Add CPU memory for offloading if needed
            max_memory["cpu"] = "48GiB"

            # Use balanced to force multi-GPU usage
            device_map = "balanced"
            print(f"{config.CYAN}Forcing balanced distribution across {num_gpus} GPUs{config.BLACK}")
        else:
            # Single GPU - use standard approach
            max_memory = get_max_memory_dict(
                safety_margin=0.85,
                reserve_gb_per_gpu=4.0
            )
            device_map = "auto"

        mixtral = AutoModelForCausalLM.from_pretrained(
            config.HF_MODELS["mixtral"],
            token=token,
            cache_dir=cache_dir,
            quantization_config=bnb_config,
            device_map=device_map,
            max_memory=max_memory,
            low_cpu_mem_usage=True,
            offload_buffers=True,  # Enable buffer offloading for memory efficiency
        )

    mixtral.config.pad_token_id = mixtral.config.eos_token_id
    mixtral.config.bos_token_id = getattr(mixtral.config, "bos_token_id", None) or mixtral_tok.bos_token_id

    # Print actual device distribution - especially important for MoE
    print_actual_device_distribution(mixtral, "Mixtral-8x7B-Instruct")

    if config.DEBUG:
        _check_flash_attention(mixtral, "Mixtral-8x7B-Instruct")
        print(f"{config.MAGENTA}MoE model loaded with expert parallelism support{config.BLACK}")

    print(f"{config.GREEN}Mixtral ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle("Mixtral-8x7B-Instruct-v0.1", mixtral, mixtral_tok)


def load_mamba2() -> ModelBundle:
    """Load Mamba2 2.7B model"""
    if not config.LOAD_MAMBA2:
        raise ValueError("Mamba2 loading is disabled. Set LOAD_MAMBA2=True to enable.")

    t0 = time.time()
    cache_dir = _get_cache_dir()

    # Clean GPU memory before loading
    cleanup_gpu_memory()

    mamba2_tok = AutoTokenizer.from_pretrained(
        config.HF_MODELS["mamba2"],
        cache_dir=cache_dir,
        trust_remote_code=True
    )
    _set_pad(mamba2_tok)

    print(f"{config.CYAN}Loading Mamba2-2.7B (full precision)...{config.BLACK}")

    # Load config first for device mapping
    mamba2_config = AutoConfig.from_pretrained(
        config.HF_MODELS["mamba2"],
        cache_dir=cache_dir,
        trust_remote_code=True
    )

    # Get device map (Mamba2 uses special handling as state-space model)
    device_map = get_device_map_for_model("Mamba2-2.7B", mamba2_config)

    mamba2 = AutoModelForCausalLM.from_pretrained(
        config.HF_MODELS["mamba2"],
        cache_dir=cache_dir,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    # Print actual device distribution
    print_actual_device_distribution(mamba2, "Mamba2-2.7B")

    if config.DEBUG:
        print(f"{config.MAGENTA}Being a state space model, Mamba2 does not support flash attention.{config.BLACK}")

    print(f"{config.GREEN}Mamba2 ready{config.BLACK} in {config.RED}{time.time()-t0:.1f}s{config.BLACK}")
    return ModelBundle("mamba2-2.7b-hf", mamba2, mamba2_tok)


def load_hunyuan() -> ModelBundle:
    """Load Hunyuan A52B Instruct model"""
    raise NotImplementedError("Hunyuan loading is not yet implemented.")


def load_gemma() -> ModelBundle:
    """Load Gemma 3 27B IT model"""
    raise NotImplementedError("Gemma loading is not yet implemented.")


def load_falcon() -> ModelBundle:
    """Load Falcon H1 34B Instruct model"""
    raise NotImplementedError("Falcon loading is not yet implemented.")