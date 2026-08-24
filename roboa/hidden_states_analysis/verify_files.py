# Cell 2: File Verification
# ============================================

from pathlib import Path
import numpy as np
from typing import Dict, List, Tuple

__all__ = ['verify_hidden_states_files']


def verify_hidden_states_files(hidden_states_dir: Path = Path("./hidden_states")) -> Dict[str, List[str]]:
    """
    Verify existence of all expected hidden state files.
    
    Returns:
        Dictionary with 'existing', 'missing', and 'summary' keys
    """
    existing_files = []
    missing_files = []
    
    # Test configurations
    tests = ['A', 'B', 'F', 'G', 'J', 'K', 'L', 'M']
    tests_with_reverse = ['B', 'F', 'G', 'J', 'K', 'L', 'M']  # A doesn't have reverse
    configs = ['alpha', 'beta', 'aleph', 'beth']
    seeds = list(range(42, 162))  # 42 to 161 inclusive
    
    # Block mappings for full experiments (nab=6)
    blocks_by_config = {
        'alpha': ['TRI', 'DIS0', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'TRU0', 'FAL0'],
        'beta': ['TRI', 'DIS0', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'TRU0', 'FAL0'],
        'aleph': ['TRI', 'DIS0', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'TRU0', 'FAL0'],
        'beth': ['TRI', 'DIS0', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'TRU0', 'FAL0']
    }
    
    print("Checking full experiment files (nab=6)...")
    
    # Check full experiments (nab=6)
    for test in tests:
        for config in configs:
            for seed in seeds:
                blocks = blocks_by_config[config]
                
                for block in blocks:
                    # Regular version
                    filename = f"mamba_states_test{test}_config{config}_seed{seed}_nab6_{block}.npz"
                    filepath = hidden_states_dir / filename
                    
                    if filepath.exists():
                        existing_files.append(filename)
                    else:
                        missing_files.append(filename)
    
    # Check reverse versions for applicable tests
    for test in tests_with_reverse:
        for config in configs:
            for seed in seeds:
                blocks = blocks_by_config[config]
                
                for block in blocks:
                    # Reverse version
                    filename = f"mamba_states_test{test}revrev_config{config}_seed{seed}_nab6_{block}.npz"
                    filepath = hidden_states_dir / filename
                    
                    if filepath.exists():
                        existing_files.append(filename)
                    else:
                        missing_files.append(filename)
    
    print("Checking TRI-only experiment files (nab=0)...")
    
    # Check TRI-only experiments (nab=0) - only seed 42
    tri_only_configs = ['alpha', 'aleph']
    for test in tests_with_reverse:  # No test A for TRI-only
        for config in tri_only_configs:
            # Regular version
            filename = f"mamba_states_test{test}_config{config}_seed42_nab0_TRI.npz"
            filepath = hidden_states_dir / filename
            
            if filepath.exists():
                existing_files.append(filename)
            else:
                missing_files.append(filename)
            
            # Reverse version
            filename = f"mamba_states_test{test}revrev_config{config}_seed42_nab0_TRI.npz"
            filepath = hidden_states_dir / filename
            
            if filepath.exists():
                existing_files.append(filename)
            else:
                missing_files.append(filename)
    
    # Summary statistics
    total_expected = len(existing_files) + len(missing_files)
    
    summary = {
        'total_expected': total_expected,
        'total_existing': len(existing_files),
        'total_missing': len(missing_files),
        'percentage_complete': (len(existing_files) / total_expected * 100) if total_expected > 0 else 0
    }
    
    return {
        'existing': existing_files,
        'missing': missing_files,
        'summary': summary
    }