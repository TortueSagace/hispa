# Cell 3: Data Management Strategy - Updated with INF0 -> A-TRI mapping
# =====================================================================

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import os

__all__ = ['analyze_data_requirements', 'create_efficient_loader']


def analyze_data_requirements():
    """
    Analyze the memory and storage requirements for the full dataset.
    """
    print("="*60)
    print("DATA MANAGEMENT STRATEGY ANALYSIS")
    print("="*60)
    
    # Calculate expected data dimensions
    n_tests_regular = 8  # A, B, F, G, J, K, L, M
    n_tests_reverse = 7  # B-M (no A)
    n_configs = 4  # alpha, beta, aleph, beth
    n_seeds = 120  # 42 to 161
    n_blocks_max = 12  # AWA, INF1, TRI, DIS1-6, REC, TRU1, FAL1
    n_layers = 64
    n_dims = 2560
    
    # Full experiments (nab=6)
    n_full_experiments = (n_tests_regular + n_tests_reverse) * n_configs * n_seeds
    n_full_files = n_full_experiments * n_blocks_max  # Approximate
    
    # TRI-only experiments (nab=0)
    n_tri_only_experiments = n_tests_reverse * 2 * 2  # 7 tests * 2 configs * 2 (regular + reverse)
    
    total_files_estimate = n_full_files + n_tri_only_experiments
    
    # Memory calculations
    bytes_per_float32 = 4
    data_per_file = n_layers * n_dims * bytes_per_float32
    total_data_size_gb = (total_files_estimate * data_per_file) / (1024**3)
    
    # File size estimates
    file_size_mb = 0.5  # Given
    total_disk_size_gb = (total_files_estimate * file_size_mb) / 1024
    
    print(f"\nDataset Statistics:")
    print(f"  Estimated total files: {total_files_estimate:,}")
    print(f"  Dimensions per file: {n_layers} layers × {n_dims} dimensions")
    print(f"  Total data points: {total_files_estimate * n_layers * n_dims:,}")
    print(f"\nMemory Requirements:")
    print(f"  Raw data size (float32): ~{total_data_size_gb:.1f} GB")
    print(f"  Disk storage (.npz): ~{total_disk_size_gb:.1f} GB")
    print(f"  DataFrame overhead (with metadata): ~{total_data_size_gb * 1.5:.1f} GB")
    
    print("\n" + "="*60)
    print("RECOMMENDATION: Use Direct NPZ Access")
    print("="*60)
    print("\nReasons:")
    print("1. Memory Efficiency: ~50+ GB is too large for most systems")
    print("2. Flexibility: Load only needed data for each analysis")
    print("3. Performance: Avoid initial loading overhead")
    print("4. Scalability: Can handle larger datasets in the future")
    
    print("\nImplementation Strategy:")
    print("✓ Create helper functions for efficient data loading")
    print("✓ Use caching for frequently accessed data")
    print("✓ Implement batch processing for cross-seed analyses")
    print("✓ Create index file for quick lookups if needed")
    
    return False  # Don't create dataframe


def create_efficient_loader():
    """
    Create an efficient data loader class for working with NPZ files directly.
    Updated to map INF0/INF1 requests to test A's TRI block.
    """
    
    class HiddenStateLoader:
        """Efficient loader for Mamba hidden states with INF0 -> A-TRI mapping."""
        
        def __init__(self, hidden_states_dir: Path = Path("./hidden_states")):
            self.hidden_states_dir = hidden_states_dir
            self._cache = {}  # Simple caching mechanism
            self.max_cache_size = 100  # Limit cache size
            
        def get_filename(self, test: str, config: str, seed: int, nab: int, 
                        block: str, is_reverse: bool = False) -> str:
            """Generate filename from parameters."""
            test_str = f"test{test}revrev" if is_reverse and test != 'A' else f"test{test}"
            return f"mamba_states_{test_str}_config{config}_seed{seed}_nab{nab}_{block}.npz"
        
        def _handle_inf_block(self, test: str, config: str, seed: int, nab: int,
                            block: str, is_reverse: bool, layers: Optional[List[int]]) -> Optional[np.ndarray]:
            """
            Handle INF0/INF1 block requests by mapping to test A's TRI block.
            This ensures we use the same seed's informative content.
            """
            if block in ['INF0', 'INF1']:
                # Map to test A's TRI block with the same seed
                # Test A has no reverse version and represents clean informative content
                return self._load_state_raw('A', config, seed, nab, 'TRI', False, layers)
            else:
                # Normal loading for other blocks
                return self._load_state_raw(test, config, seed, nab, block, is_reverse, layers)
        
        def _load_state_raw(self, test: str, config: str, seed: int, nab: int,
                          block: str, is_reverse: bool = False,
                          layers: Optional[List[int]] = None) -> Optional[np.ndarray]:
            """
            Raw loading function without INF mapping.
            """
            filename = self.get_filename(test, config, seed, nab, block, is_reverse)
            cache_key = (filename, tuple(layers) if layers else 'all')
            
            # Check cache
            if cache_key in self._cache:
                return self._cache[cache_key]
            
            # Manage cache size
            if len(self._cache) >= self.max_cache_size:
                # Remove oldest entry (simple FIFO)
                self._cache.pop(next(iter(self._cache)))
            
            filepath = self.hidden_states_dir / filename
            if not filepath.exists():
                return None
            
            with np.load(filepath, allow_pickle=True) as data:
                if layers is None:
                    layers = list(range(64))
                
                states = []
                for layer in layers:
                    key = f"layer_{layer}"
                    if key in data:
                        states.append(data[key].flatten())
                
                if states:
                    result = np.array(states)
                    self._cache[cache_key] = result
                    return result
                
            return None
        
        def load_state(self, test: str, config: str, seed: int, nab: int,
                       block: str, is_reverse: bool = False,
                       layers: Optional[List[int]] = None) -> Optional[np.ndarray]:
            """
            Load specific layers from a hidden state file.
            Maps INF0/INF1 blocks to test A's TRI block for the same seed.
            
            Args:
                layers: List of layer indices to load (None = all layers)
                
            Returns:
                Array of shape (n_layers, 2560) or None if not found
            """
            return self._handle_inf_block(test, config, seed, nab, block, is_reverse, layers)
        
        def load_batch(self, test: str, config: str, seeds: List[int], nab: int,
                       block: str, is_reverse: bool = False,
                       layers: Optional[List[int]] = None) -> Tuple[np.ndarray, List[int]]:
            """
            Load states for multiple seeds.
            Maps INF0/INF1 blocks to test A's TRI block for each seed.
            
            Returns:
                Tuple of (states array of shape (n_seeds, n_layers, 2560), successful_seeds)
            """
            states = []
            successful_seeds = []
            
            for seed in seeds:
                state = self.load_state(test, config, seed, nab, block, is_reverse, layers)
                if state is not None:
                    states.append(state)
                    successful_seeds.append(seed)
            
            if states:
                return np.array(states), successful_seeds
            return np.array([]), []
        
        def get_temporal_sequence(self, test: str, config: str, seed: int,
                                   nab: int = 6, layers: Optional[List[int]] = None) -> Dict[str, np.ndarray]:
            """
            Load full temporal sequence for an experiment.
            INF blocks are mapped to test A's TRI block.
            
            Returns:
                Dictionary mapping block names to hidden states
            """
            # Define block sequence based on config
            # Note: We still use INF1 in the sequence but it will be mapped to A-TRI
            if config == 'alpha':
                blocks = ['INF1', 'TRI', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'DIS6', 'TRU1', 'FAL1']
            elif config == 'beta':
                blocks = ['INF1', 'TRI', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'DIS6', 'REC', 'TRU1', 'FAL1']
            elif config == 'aleph':
                blocks = ['AWA', 'INF1', 'TRI', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'DIS6', 'TRU1', 'FAL1']
            else:  # beth
                blocks = ['AWA', 'INF1', 'TRI', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'DIS6', 'REC', 'TRU1', 'FAL1']
            
            sequence = {}
            for block in blocks:
                state = self.load_state(test, config, seed, nab, block, layers=layers)
                if state is not None:
                    sequence[block] = state
            
            return sequence
        
        def normalize_block_name(self, block: str, config: str) -> str:
            """
            Normalize block names to handle various naming conventions.
            Handles the INF0/INF1 -> A-TRI mapping.
            """
            # Map INF blocks to indicate they should use A-TRI
            if block in ['INF0', 'INF1']:
                return 'INF1'  # We'll handle this in load functions
            
            # Map various distractor naming conventions
            block_mappings = {
                'DIS0': 'DIS1',
                'DIS1': 'DIS1', 
                'DIS2': 'DIS2',
                'DIS3': 'DIS3',
                'DIS4': 'DIS4',
                'DIS5': 'DIS5',
                'DIS6': 'DIS6',
                'LAST': 'DIS6',  # Last distractor
                'TRU0': 'TRU1',
                'FAL0': 'FAL1',
                'TRU1': 'TRU1',
                'FAL1': 'FAL1',
            }
            
            return block_mappings.get(block, block)
    
    return HiddenStateLoader