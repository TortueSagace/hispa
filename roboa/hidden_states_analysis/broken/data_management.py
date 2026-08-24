# data_management.py — hidden + SSM loader (copy-paste this whole file)

# Cell 3: Data Management Strategy - handles both data formats and SSM
# =====================================================================
# Supports:
# 1) Old format: 'layer_X' keys with tuples
# 2) New format: 'hidden_states' dict with 'block_X' keys
# 3) New SSM format: 'ssm_states' dict with 'ssm_state_layer_i' and 'conv_state_layer_i'

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

__all__ = ['analyze_data_requirements', 'create_efficient_loader']

def analyze_data_requirements():
    """Quick sizing for the dataset."""
    print("="*60)
    print("DATA MANAGEMENT STRATEGY ANALYSIS")
    print("="*60)
    n_tests_regular = 8   # A, B, F, G, J, K, L, M
    n_tests_reverse = 7   # B-M (no A)
    n_configs = 4         # alpha, beta, aleph, beth
    n_seeds = 120         # 42..161
    n_blocks_max = 12
    n_layers = 64
    n_hidden_dims = 16 * 5120  # 81,920

    n_full_experiments = (n_tests_regular + n_tests_reverse) * n_configs * n_seeds
    n_full_files = n_full_experiments * n_blocks_max
    n_tri_only_experiments = n_tests_reverse * 2 * 2  # rough extra

    total_files_estimate = n_full_files + n_tri_only_experiments

    bytes_per_float32 = 4
    data_per_file = n_layers * n_hidden_dims * bytes_per_float32
    total_data_size_gb = (total_files_estimate * data_per_file) / (1024**3)

    file_size_mb = 0.5
    total_disk_size_gb = (total_files_estimate * file_size_mb) / 1024

    print(f"\nDataset Statistics:")
    print(f"  Estimated total files: {total_files_estimate:,}")
    print(f"  Dimensions per file: {n_layers} × {n_hidden_dims}")
    print(f"  Total data points: {total_files_estimate * n_layers * n_hidden_dims:,}")
    print(f"\nMemory Requirements:")
    print(f"  Raw data size (float32): ~{total_data_size_gb:.1f} GB")
    print(f"  Disk storage (.npz): ~{total_disk_size_gb:.1f} GB")
    print("\nRecommendation: load on demand, not into one big DataFrame.")
    return False

def create_efficient_loader():
    """
    Efficient loader for NPZ files, now with SSM support.

    New argument:
        source: "hidden" (default) or "ssm"
            - "hidden": reads data['hidden_states']['block_{i}'] flattened to 81,920
            - "ssm":    reads data['ssm_states']['ssm_state_layer_{i}'] flattened to 81,920
    """

    class HiddenStateLoader:
        # Position mapping used by filenames
        POSITION_MAP = {
            'INF0': 'after_last_informative_info_0',
            'INF1': 'after_last_informative_info_0',
            'TRI': 'after_trigger',
            'DIS0': 'after_each_distractive_dis_0',
            'DIS1': 'after_each_distractive_dis_1',
            'DIS2': 'after_each_distractive_dis_2',
            'DIS3': 'after_each_distractive_dis_3',
            'DIS4': 'after_each_distractive_dis_4',
            'DIS5': 'after_each_distractive_dis_5',
            'DIS6': 'after_each_distractive_dis_5',  # map to 5
            'TRU0': 'after_each_query_query_0_pol_True',
            'TRU1': 'after_each_query_query_0_pol_True',
            'FAL0': 'after_each_query_query_0_pol_False',
            'FAL1': 'after_each_query_query_0_pol_False',
            'REC':  'after_each_query_query_0_pol_True',
            'AWA':  'after_trigger',
        }

        def __init__(self, hidden_states_dir: Path = Path("./hidden_states")):
            self.hidden_states_dir = hidden_states_dir
            self._cache: Dict[str, np.ndarray] = {}
            self.max_cache_size = 100

        # ---------- filename + routing ----------

        def get_filename(self, test: str, config: str, seed: int, nab: int,
                         position: str, is_reverse: bool = False) -> str:
            # Informative blocks always come from test A and mapped configs
            if position == 'after_last_informative_info_0':
                test = 'A'
                is_reverse = False
                if config == 'beta':
                    config = 'alpha'
                elif config == 'beth':
                    config = 'aleph'
            if position in self.POSITION_MAP:
                position = self.POSITION_MAP[position]
            test_str = f"{test}_rev" if is_reverse and test != 'A' else test
            return f"hs_test_{test_str}_config_{config}_seed_{seed}_nab_{nab}_pos_{position}.npz"

        def _handle_special_blocks(self, test: str, config: str, seed: int, nab: int,
                                   block: str, is_reverse: bool,
                                   layers: Optional[List[int]],
                                   source: str) -> Optional[np.ndarray]:
            position = self.POSITION_MAP.get(block, block)
            if position == 'after_last_informative_info_0' or block in ['INF0', 'INF1']:
                effective_config = {'beta':'alpha','beth':'aleph'}.get(config, config)
                return self._load_state_raw('A', effective_config, seed, nab,
                                            'after_last_informative_info_0', False, layers, source)
            return self._load_state_raw(test, config, seed, nab, position, is_reverse, layers, source)

        # ---------- core loaders ----------

        def _load_state_raw(self, test: str, config: str, seed: int, nab: int,
                            block: str, is_reverse: bool = False,
                            layers: Optional[List[int]] = None,
                            source: str = "hidden") -> Optional[np.ndarray]:
            cache_key = f"{source}|{test}_{config}_{seed}_{nab}_{block}_{is_reverse}_{layers}"
            if cache_key in self._cache:
                return self._cache[cache_key]
            if len(self._cache) >= self.max_cache_size:
                self._cache.pop(next(iter(self._cache)))

            filename = self.get_filename(test, config, seed, nab, block, is_reverse)
            filepath = self.hidden_states_dir / filename
            if not filepath.exists():
                return None

            try:
                with np.load(filepath, allow_pickle=True) as data:
                    if source == "ssm":
                        # ---- SSM path ----
                        if 'ssm_states' not in data:
                            return None
                        raw = data['ssm_states']
                        # np.savez can store None => raw is 0-d object array with .item()==None
                        ssm_dict: Optional[Dict[str, Any]] = None
                        if getattr(raw, 'dtype', None) is object:
                            raw = raw.item()
                            if isinstance(raw, dict):
                                ssm_dict = raw
                        elif isinstance(raw, dict):
                            ssm_dict = raw
                        if not ssm_dict:
                            return None

                        if layers is None:
                            layers = list(range(64))

                        states: List[np.ndarray] = []
                        for layer in layers:
                            k = f"ssm_state_layer_{layer}"
                            if k not in ssm_dict:
                                continue
                            a = np.asarray(ssm_dict[k])  # expected (1, 5120, 16)
                            # Normalize shapes
                            if a.ndim == 3 and a.shape[0] == 1:
                                a = a[0]                # (5120,16)
                            if a.shape == (5120, 16):
                                a = a.T                 # (16,5120)
                            elif a.shape == (16, 5120):
                                pass
                            elif a.size == 81920:
                                a = a.reshape(16, 5120)
                            else:
                                # Unexpected shape; flatten best-effort
                                a = a.reshape(-1)
                                states.append(a)
                                continue
                            states.append(a.reshape(-1))  # 81,920
                        if states:
                            result = np.vstack(states)
                            self._cache[cache_key] = result
                            return result
                        return None

                    # ---- Hidden-state path (legacy and new) ----
                    if 'hidden_states' in data:
                        hidden_dict = data['hidden_states'].item()
                        if layers is None:
                            layers = list(range(64))
                        states: List[np.ndarray] = []
                        for layer in layers:
                            bk = f"block_{layer}"
                            if bk not in hidden_dict:
                                continue
                            block_data = np.asarray(hidden_dict[bk])
                            # Remove batch dim if present (1, D) or (1, 16, 5120)
                            if block_data.ndim >= 2 and block_data.shape[0] == 1:
                                block_data = block_data[0]
                            # Normalize to 81,920
                            if block_data.size == 81920 and block_data.shape != (81920,):
                                if block_data.shape == (5120, 16):
                                    block_data = block_data.T
                                elif block_data.shape != (16, 5120):
                                    block_data = block_data.reshape(16, 5120)
                                states.append(block_data.reshape(-1))
                            else:
                                states.append(block_data.reshape(-1))
                        if states:
                            result = np.vstack(states)
                            self._cache[cache_key] = result
                            return result

                    elif 'layer_0' in data:
                        # Old per-layer keys with tuples
                        if layers is None:
                            layers = list(range(64))
                        states: List[np.ndarray] = []
                        for layer in layers:
                            key = f"layer_{layer}"
                            if key not in data:
                                continue
                            layer_data = data[key]
                            if isinstance(layer_data, tuple) and len(layer_data) >= 1:
                                hidden_state = np.asarray(layer_data[0])
                            else:
                                hidden_state = np.asarray(layer_data)
                            states.append(hidden_state.reshape(-1))
                        if states:
                            result = np.vstack(states)
                            self._cache[cache_key] = result
                            return result

                    else:
                        print(f"Unknown data format in {filename}. Keys: {list(data.keys())}")
                        return None

            except Exception as e:
                print(f"Error loading {filename}: {e}")
                return None

            return None

        # ---------- public API ----------

        def load_state(self, test: str, config: str, seed: int, nab: int,
                       block: str, is_reverse: bool = False,
                       layers: Optional[List[int]] = None,
                       source: str = "hidden") -> Optional[np.ndarray]:
            """
            Returns array of shape (n_layers, 81920) from 'hidden' or 'ssm'.
            """
            return self._handle_special_blocks(test, config, seed, nab, block,
                                               is_reverse, layers, source)

        def load_batch(self, test: str, config: str, seeds: List[int], nab: int,
                       block: str, is_reverse: bool = False,
                       layers: Optional[List[int]] = None,
                       source: str = "hidden") -> Tuple[np.ndarray, List[int]]:
            states: List[np.ndarray] = []
            successful_seeds: List[int] = []
            for seed in seeds:
                state = self.load_state(test, config, seed, nab, block,
                                        is_reverse, layers, source)
                if state is not None:
                    states.append(state)
                    successful_seeds.append(seed)
            if states:
                return np.array(states), successful_seeds
            return np.array([]), []

        def get_temporal_sequence(self, test: str, config: str, seed: int,
                                  nab: int = 6, layers: Optional[List[int]] = None,
                                  source: str = "hidden") -> Dict[str, np.ndarray]:
            """Load a standard block sequence for a config."""
            if config == 'alpha':
                blocks = ['INF1', 'TRI', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'DIS6', 'TRU1', 'FAL1']
            elif config == 'beta':
                blocks = ['INF1', 'TRI', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'DIS6', 'TRU1', 'FAL1']
            elif config == 'aleph':
                blocks = ['INF1', 'TRI', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'TRU1', 'FAL1']
            else:  # beth
                blocks = ['INF1', 'TRI', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'TRU1', 'FAL1']

            sequence: Dict[str, np.ndarray] = {}
            for block in blocks:
                state = self.load_state(test, config, seed, nab, block,
                                        is_reverse=False, layers=layers, source=source)
                if state is not None:
                    sequence[block] = state
            return sequence

        # ---------- helpers ----------

        def normalize_block_name(self, block: str, config: str) -> str:
            mapping = {
                'INF0':'INF0','INF1':'INF1','DIS0':'DIS0','DIS1':'DIS1','DIS2':'DIS2',
                'DIS3':'DIS3','DIS4':'DIS4','DIS5':'DIS5','DIS6':'DIS6','LAST':'DIS5',
                'TRU0':'TRU0','FAL0':'FAL0','TRU1':'TRU1','FAL1':'FAL1'
            }
            return mapping.get(block, block)

        def debug_file_format(self, test: str, config: str, seed: int, nab: int, block: str):
            filename = self.get_filename(test, config, seed, nab, block, False)
            filepath = self.hidden_states_dir / filename
            print(f"\n=== Debug File Format ===\nFile: {filename}")
            if not filepath.exists():
                print("✗ File does not exist")
                return
            with np.load(filepath, allow_pickle=True) as data:
                keys = list(data.keys())
                print(f"Keys: {keys}")
                if 'hidden_states' in keys:
                    print("✓ NEW format (hidden_states dict)")
                    hidden_dict = data['hidden_states'].item()
                    print(f"  Blocks sample: {list(hidden_dict.keys())[:5]}")
                if 'ssm_states' in keys:
                    raw = data['ssm_states']
                    obj = raw.item() if getattr(raw, 'dtype', None) is object else raw
                    kind = "dict" if isinstance(obj, dict) else str(type(obj))
                    print(f"✓ SSM present: {kind}")
                elif 'layer_0' in keys:
                    print("✓ OLD format (layer_X keys)")

    return HiddenStateLoader


# Example usage
if __name__ == "__main__":
    print("="*60)
    print("Efficient NPZ Loader with SSM support")
    print("="*60)

    loader = create_efficient_loader()()

    # Hidden states example
    hs = loader.load_state('B', 'beta', 161, 6, 'TRI', layers=[0, 32, 63], source="hidden")
    if hs is not None:
        print(f"[hidden] shape: {hs.shape}  first-layer L2: {float(np.linalg.norm(hs[0])):.6f}")
    else:
        print("[hidden] not found")

    # SSM example: layer 0 only, expects keys 'ssm_state_layer_0' etc. in the NPZ
    ssm = loader.load_state('A', 'beth', 99, 6, 'INF1', layers=[0], source="ssm")
    if ssm is not None:
        print(f"[ssm] shape: {ssm.shape}  layer0 L2: {float(np.linalg.norm(ssm[0])):.6f}")
    else:
        print("[ssm] not found or SSM absent")