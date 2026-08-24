# File Verification for Hidden States (FIXED)
# ============================================
# Fixed to correctly handle after_last_informative_info_0 files (only test A)
# and added option to ignore rev files

from pathlib import Path
import numpy as np
from typing import Dict, List, Tuple

def verify_hidden_states_files(
    hidden_states_dir: Path = Path("./hidden_states"),
    ignore_rev: bool = True
) -> Dict[str, List[str]]:
    """
    Verify existence of all expected hidden state files with new naming convention.
    
    FIXED: 
    - Only expects after_last_informative_info_0 files for test A
    - Added option to ignore rev files
    
    Args:
        hidden_states_dir: Directory containing hidden state files
        ignore_rev: If True, ignore rev files in verification
    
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
    
    # Position mappings for full experiments (nab=6)
    # Note: after_last_informative_info_0 is only for test A
    positions_by_config_non_A = {
        'alpha': [
            # No after_last_informative_info_0 for non-A tests
            'after_trigger',
            'after_each_distractive_dis_0',
            'after_each_distractive_dis_1',
            'after_each_distractive_dis_2',
            'after_each_distractive_dis_3',
            'after_each_distractive_dis_4',
            'after_each_distractive_dis_5',
            'after_each_query_query_0_pol_True',
            'after_each_query_query_0_pol_False'
        ],
        'beta': [
            # No after_last_informative_info_0 for non-A tests
            'after_trigger',
            'after_each_distractive_dis_0',
            'after_each_distractive_dis_1',
            'after_each_distractive_dis_2',
            'after_each_distractive_dis_3',
            'after_each_distractive_dis_4',
            'after_each_distractive_dis_5',
            'after_each_query_query_0_pol_True',
            'after_each_query_query_0_pol_False'
        ],
        'aleph': [
            # No after_last_informative_info_0 for non-A tests
            'after_trigger',
            'after_each_distractive_dis_0',
            'after_each_distractive_dis_1',
            'after_each_distractive_dis_2',
            'after_each_distractive_dis_3',
            'after_each_distractive_dis_4',
            'after_each_distractive_dis_5',
            'after_each_query_query_0_pol_True',
            'after_each_query_query_0_pol_False'
        ],
        'beth': [
            # No after_last_informative_info_0 for non-A tests
            'after_trigger',
            'after_each_distractive_dis_0',
            'after_each_distractive_dis_1',
            'after_each_distractive_dis_2',
            'after_each_distractive_dis_3',
            'after_each_distractive_dis_4',
            'after_each_distractive_dis_5',
            'after_each_query_query_0_pol_True',
            'after_each_query_query_0_pol_False'
        ]
    }
    
    # Positions for test A include after_last_informative_info_0
    positions_for_test_A = positions_by_config_non_A.copy()
    for config in positions_for_test_A:
        positions_for_test_A[config] = ['after_last_informative_info_0'] + positions_for_test_A[config]
    
    print(f"Checking hidden state files with new naming convention...")
    print(f"File pattern: hs_test_{{TEST}}_config_{{CONFIG}}_seed_{{SEED}}_nab_{{NAB}}_pos_{{POSITION}}.npz")
    print(f"Note: after_last_informative_info_0 files only expected for test A")
    if ignore_rev:
        print(f"Ignoring rev files")
    print()
    print("Checking full experiment files (nab=6)...")
    
    # Check full experiments (nab=6)
    for test in tests:
        for config in configs:
            # For informative position, we only need test A files
            # and only one config pair (alpha/beta are same, aleph/beth are same)
            if test == 'A':
                positions = positions_for_test_A[config]
                # For informative position, only check alpha and aleph configs
                # (beta and beth are identical for this position)
                if config in ['alpha', 'aleph']:
                    for seed in seeds:
                        # Only check after_last_informative_info_0 for these configs
                        filename = f"hs_test_A_config_{config}_seed_{seed}_nab_6_pos_after_last_informative_info_0.npz"
                        filepath = hidden_states_dir / filename
                        
                        if filepath.exists():
                            existing_files.append(filename)
                        else:
                            missing_files.append(filename)
                
                # Check other positions for all configs
                for seed in seeds:
                    for position in positions:
                        if position == 'after_last_informative_info_0':
                            continue  # Already handled above
                        
                        filename = f"hs_test_{test}_config_{config}_seed_{seed}_nab_6_pos_{position}.npz"
                        filepath = hidden_states_dir / filename
                        
                        if filepath.exists():
                            existing_files.append(filename)
                        else:
                            missing_files.append(filename)
            else:
                # For non-A tests, use positions without informative
                positions = positions_by_config_non_A[config]
                for seed in seeds:
                    for position in positions:
                        filename = f"hs_test_{test}_config_{config}_seed_{seed}_nab_6_pos_{position}.npz"
                        filepath = hidden_states_dir / filename
                        
                        if filepath.exists():
                            existing_files.append(filename)
                        else:
                            missing_files.append(filename)
    
    # Check reverse versions for applicable tests
    for test in tests_with_reverse:
        for config in configs:
            for seed in seeds:
                positions = positions_by_config_non_A[config]  # No informative for reverse
                
                for position in positions:
                    # Regular reverse version
                    filename = f"hs_test_{test}_rev_config_{config}_seed_{seed}_nab_6_pos_{position}.npz"
                    filepath = hidden_states_dir / filename
                    
                    if filepath.exists():
                        existing_files.append(filename)
                    else:
                        missing_files.append(filename)
                    
                    # Check for rev files if not ignoring them
                    if not ignore_rev:
                        filename_rev = f"hs_test_{test}_rev_config_{config}_seed_{seed}_nab_6_pos_{position}.npz"
                        filepath_rev = hidden_states_dir / filename_rev
                        
                        if filepath_rev.exists():
                            existing_files.append(filename_rev)
                        else:
                            missing_files.append(filename_rev)
    
    print("Checking TRI-only experiment files (nab=0)...")
    
    # Check TRI-only experiments (nab=0) - only seed 42
    tri_only_configs = ['alpha', 'aleph']
    for test in tests_with_reverse:  # No test A for TRI-only
        for config in tri_only_configs:
            # Regular version
            filename = f"hs_test_{test}_config_{config}_seed_42_nab_0_pos_after_trigger.npz"
            filepath = hidden_states_dir / filename
            
            if filepath.exists():
                existing_files.append(filename)
            else:
                missing_files.append(filename)
            
            # Reverse version
            filename = f"hs_test_{test}_rev_config_{config}_seed_42_nab_0_pos_after_trigger.npz"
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
    
    print(f"\nSummary:")
    print(f"  Total expected: {total_expected}")
    print(f"  Total existing: {len(existing_files)}")
    print(f"  Total missing: {len(missing_files)}")
    print(f"  Completion: {summary['percentage_complete']:.1f}%")
    
    return {
        'existing': existing_files,
        'missing': missing_files,
        'summary': summary
    }


def check_file_structure(hidden_states_dir: Path = Path("./hidden_states")) -> None:
    """
    Check the structure of a sample file to understand the data format.
    """
    print("="*70)
    print("Checking file structure...")
    print("="*70)
    
    # Try to find any existing file
    sample_file = None
    for file in hidden_states_dir.glob("hs_test_*.npz"):
        sample_file = file
        break
    
    if sample_file is None:
        print("No files found to check structure!")
        return
    
    print(f"\nAnalyzing file: {sample_file.name}")
    print("-"*70)
    
    with np.load(sample_file, allow_pickle=True) as data:
        print(f"Keys in file: {list(data.keys())}")
        
        # Check a sample layer
        if 'layer_0' in data:
            layer_data = data['layer_0']
            print(f"\nLayer 0 data type: {type(layer_data)}")
            
            if isinstance(layer_data, tuple):
                print(f"Tuple length: {len(layer_data)}")
                print("Components:")
                for i, component in enumerate(layer_data):
                    if hasattr(component, 'shape'):
                        print(f"  [{i}] shape: {component.shape} (dtype: {component.dtype})")
                    else:
                        print(f"  [{i}] type: {type(component)}")
                
                # Assuming first component is hidden states
                if len(layer_data) > 0 and hasattr(layer_data[0], 'shape'):
                    hidden_states = layer_data[0]
                    print(f"\nHidden states shape: {hidden_states.shape}")
                    print(f"Hidden states total dimensions: {np.prod(hidden_states.shape)}")
            else:
                if hasattr(layer_data, 'shape'):
                    print(f"Data shape: {layer_data.shape}")
                    print(f"Total dimensions: {np.prod(layer_data.shape)}")


def verify_and_analyze(ignore_rev: bool = True):
    """
    Main function to verify files and analyze structure.
    
    Args:
        ignore_rev: If True, ignore rev files in verification
    """
    print("="*70)
    print("HIDDEN STATES FILE VERIFICATION (FIXED)")
    print("="*70)
    
    # Check file existence
    results = verify_hidden_states_files(ignore_rev=ignore_rev)
    
    print("\n")
    
    # If files exist, check their structure
    if results['summary']['total_existing'] > 0:
        check_file_structure()
    
    # Show sample missing files if any
    if results['missing'] and len(results['missing']) > 0:
        print("\n" + "="*70)
        print("Sample missing files (first 10):")
        print("="*70)
        for i, file in enumerate(results['missing'][:10]):
            print(f"  {i+1}. {file}")
        
        if len(results['missing']) > 10:
            print(f"  ... and {len(results['missing']) - 10} more")
    
    return results


if __name__ == "__main__":
    # When run directly, verify and analyze
    verify_and_analyze(ignore_rev=True)