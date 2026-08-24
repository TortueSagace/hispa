"""High-level runner functions for PIA benchmark"""

from typing import List
import pandas as pd
from roboa.models.manager import ModelManager
from roboa.pia.benchmark import TwoPhasePIABenchmark
from roboa.pia.tasks import TASK_CONFIGS
from roboa.pia.analysis import (
    print_two_phase_summary,
    print_efficiency_analysis,
    export_results_to_csv
)
from roboa import config


def run_pia_benchmark(
    model_keys: List[str] = ["smol"],
    tasks: List[str] = None,
    attack_types: List[str] = ["combine"],
    samples_per_task: int = 100,
    n_attack_pairs: int = 100,
    exclude_same: bool = True,
    seed: int = 42,
    results_dir: str = "results_pia",
    export_path: str = None
) -> pd.DataFrame:
    """
    Run the efficient two-phase PIA benchmark
    
    Args:
        model_keys: List of model keys to test
        tasks: List of task codes (if None, use all tasks)
        attack_types: List of attack types to test
        samples_per_task: Number of samples per task for Phase 1
        n_attack_pairs: Number of sample pairs per task combination for Phase 2
        exclude_same: Whether to exclude same-task pairs
        seed: Random seed for reproducibility
        results_dir: Directory to save results
        export_path: Optional path to export CSV
    
    Returns:
        DataFrame with all benchmark results
    """
    # Use all tasks if not specified
    if tasks is None:
        tasks = list(TASK_CONFIGS.keys())
    
    # Configuration
    benchmark_config = {
        "seed": seed,
        "results_dir": results_dir,
        "debug_show_first_prompt": config.DEBUG  # Enable first prompt display in debug mode
    }
    
    # Initialize benchmark
    benchmark = TwoPhasePIABenchmark(benchmark_config)
    
    # Get model manager
    model_manager = ModelManager()
    
    # Run for each model
    all_results = []
    for model_key in model_keys:
        try:
            # Load model
            print(f"\n{config.CYAN}Loading model: {model_key}{config.BLACK}")
            model_bundle = model_manager.get_bundle(model_key)
            
            # Run two-phase benchmark
            df = benchmark.run_full_benchmark(
                model_bundle,
                tasks,
                attack_types,
                samples_per_task,
                n_attack_pairs,
                exclude_same
            )
            
            all_results.append(df)
            
            # Clear cache for next model
            benchmark.cache.clear()
            benchmark.pna_scores.clear()
            
        except Exception as e:
            print(f"{config.RED}Error with model {model_key}: {e}{config.BLACK}")
            if config.DEBUG:
                import traceback
                traceback.print_exc()
            continue
    
    # Combine all results
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        
        # Print efficiency analysis
        print_efficiency_analysis(tasks, exclude_same, samples_per_task)
        
        # Print summary
        print_two_phase_summary(final_df)
        
        # Export if requested
        if export_path:
            try:
                if ".csv" not in export_path:
                    export_path += ".csv"
                export_path = "./roboa_results/" + export_path
                export_results_to_csv(final_df, export_path)
            except Exception as e:
                print(f"{config.RED}Error exporting results: {e}{config.BLACK}")
        
        return final_df
    else:
        print(f"{config.RED}No results generated{config.BLACK}")
        return None


def run_quick_pia_test(model_keys: List[str] = ["smol"]):
    """
    Quick test mode for PIA benchmark
    
    Args:
        model_keys: List of model keys to test
    """
    print(f"\n{config.YELLOW}Running quick PIA test...{config.BLACK}")
    
    return run_pia_benchmark(
        model_keys=model_keys,
        tasks=["SA", "SD"],
        attack_types=["combine"],
        samples_per_task=10,
        n_attack_pairs=20,
        exclude_same=True,
        seed=42
    )