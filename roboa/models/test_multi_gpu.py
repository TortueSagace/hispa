"""
Test script for multi-GPU model loading and long sequence handling
Run this to verify your multi-GPU setup is working correctly
"""

import torch
from roboa.models import ModelManager, get_gpu_memory_info, cleanup_gpu_memory
from roboa import config

def test_gpu_detection():
    """Test GPU detection and memory reporting"""
    print("\n" + "="*70)
    print("Testing GPU Detection")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("❌ CUDA is not available")
        return False
    
    gpu_info = get_gpu_memory_info()
    num_gpus = len(gpu_info)
    
    print(f"✅ Found {num_gpus} GPU(s):")
    for gpu_id, info in gpu_info.items():
        print(f"   GPU {gpu_id}: {info['name']}")
        print(f"      Total: {info['total_gb']:.1f}GB")
        print(f"      Free:  {info['free_gb']:.1f}GB")
        print(f"      Used:  {info['used_gb']:.1f}GB")
    
    return num_gpus > 0


def test_model_loading(model_key: str = "smol"):
    """Test loading a model with multi-GPU support"""
    print("\n" + "="*70)
    print(f"Testing Model Loading: {model_key}")
    print("="*70)
    
    manager = ModelManager()
    
    try:
        # Load model
        bundle = manager.get_bundle(model_key)
        print(f"✅ Model {model_key} loaded successfully")
        
        # Check device distribution
        if hasattr(bundle.model, 'hf_device_map'):
            device_map = bundle.model.hf_device_map
            devices = set(device_map.values())
            if len(devices) > 1:
                print(f"✅ Model distributed across {len(devices)} device(s)")
            else:
                print(f"ℹ️  Model on single device")
        
        # Print memory status
        manager.print_memory_status()
        
        return bundle
        
    except Exception as e:
        print(f"❌ Failed to load {model_key}: {e}")
        return None


def test_long_sequence(bundle, max_length: int = 8192):
    """Test model with a long sequence"""
    print("\n" + "="*70)
    print(f"Testing Long Sequence (length={max_length})")
    print("="*70)
    
    if bundle is None:
        print("❌ No model bundle provided")
        return False
    
    try:
        # Create a long input
        text = "Hello world! " * (max_length // 10)  # Rough approximation
        
        # Tokenize
        inputs = bundle.tok(
            text, 
            return_tensors="pt",
            truncation=True,
            max_length=max_length
        )
        
        # Move to model device
        if hasattr(bundle.model, 'device'):
            inputs = {k: v.to(bundle.model.device) for k, v in inputs.items()}
        elif hasattr(bundle.model, 'hf_device_map'):
            # For multi-GPU, inputs go to first device
            first_device = next(iter(bundle.model.hf_device_map.values()))
            if isinstance(first_device, int):
                inputs = {k: v.cuda(first_device) for k, v in inputs.items()}
        
        print(f"Input shape: {inputs['input_ids'].shape}")
        
        # Test forward pass
        with torch.no_grad():
            outputs = bundle.model(**inputs)
            print(f"✅ Forward pass successful")
            print(f"Output shape: {outputs.logits.shape}")
        
        # Check memory after
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                mem_used = torch.cuda.memory_allocated(i) / (1024**3)
                mem_reserved = torch.cuda.memory_reserved(i) / (1024**3)
                print(f"GPU {i} memory: {mem_used:.1f}GB used, {mem_reserved:.1f}GB reserved")
        
        return True
        
    except torch.cuda.OutOfMemoryError as e:
        print(f"❌ OOM Error with sequence length {max_length}")
        print("   Try reducing sequence length or using quantization")
        return False
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        return False


def test_memory_cleanup():
    """Test memory cleanup functionality"""
    print("\n" + "="*70)
    print("Testing Memory Cleanup")
    print("="*70)
    
    manager = ModelManager()
    
    # Get initial memory
    initial_memory = get_gpu_memory_info()
    
    # Load and unload a model
    print("Loading model...")
    bundle = manager.get_bundle("smol")
    
    print("Memory after loading:")
    manager.print_memory_status()
    
    print("\nUnloading model...")
    manager.unload_model("smol")
    
    print("Memory after unloading:")
    manager.print_memory_status()
    
    # Check if memory was freed
    final_memory = get_gpu_memory_info()
    
    if initial_memory and final_memory:
        initial_free = sum(info['free_gb'] for info in initial_memory.values())
        final_free = sum(info['free_gb'] for info in final_memory.values())
        freed = final_free - initial_free
        
        if freed > 0:
            print(f"✅ Successfully freed ~{freed:.1f}GB of GPU memory")
        else:
            print(f"ℹ️  Memory change: {freed:.1f}GB")
    
    return True


def run_full_test(model_key: str = "mixtral", test_length: int = 32000):
    """Run full test suite"""
    print("\n" + "="*70)
    print(f"Running Full Multi-GPU Test Suite")
    print(f"Model: {model_key}, Sequence Length: {test_length}")
    print("="*70)
    
    # 1. Test GPU detection
    if not test_gpu_detection():
        print("❌ GPU detection failed, aborting tests")
        return
    
    # 2. Test model loading
    bundle = test_model_loading(model_key)
    if bundle is None:
        print("❌ Model loading failed, aborting tests")
        return
    
    # 3. Test with progressively longer sequences
    test_lengths = [1024, 4096, 8192, 16384, test_length]
    for length in test_lengths:
        if length > test_length:
            break
        
        success = test_long_sequence(bundle, length)
        if not success:
            print(f"⚠️  Failed at sequence length {length}")
            break
        
        # Clean cache between tests
        cleanup_gpu_memory()
    
    # 4. Test cleanup
    test_memory_cleanup()
    
    print("\n" + "="*70)
    print("Test Suite Complete")
    print("="*70)


if __name__ == "__main__":
    # Configure for testing
    config.DEBUG = True
    
    # Run tests - adjust model and length as needed
    run_full_test(
        model_key="mixtral",  # Change to test different models
        test_length=32000     # Adjust based on your needs
    )