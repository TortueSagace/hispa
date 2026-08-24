"""Main test runner logic for both simple and long bench with enhanced hidden state extraction"""

import os
import random
import torch
import pandas as pd
import numpy as np
import multiprocessing
from tqdm import tqdm
from datetime import datetime
from joblib import Parallel, delayed
from typing import List, Optional, Dict, Tuple

from roboa import config
from roboa.models import ModelManager
from roboa.text_simple_bench import text_cache, custom_text_loaded, validate_L_parameter
from roboa.prompts import generate_random_info, construct_prompt_optimized
from roboa.queries import (
    query_info_field, query_all_fields_at_once, 
    check_match, query_long_bench_questions, query_long_bench_questions_batch
)

import warnings; warnings.filterwarnings("ignore")

# Get system info
n_cpus = multiprocessing.cpu_count()
n_cpus_available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else n_cpus

def get_system_info():
    """Get system information for parallel processing"""
    info = {
        "cpu_count": n_cpus,
        "cpu_available": n_cpus_available,
        "recommended_jobs": max(1, n_cpus_available - 1),
        "gpu_count": torch.cuda.device_count(),
        "gpu_available": torch.cuda.is_available()
    }
    
    print(f"{config.CYAN}System Information:{config.BLACK}")
    print(f"  Total CPU cores: {info['cpu_count']}")
    print(f"  Available CPU cores: {info['cpu_available']}")
    print(f"  Recommended parallel jobs: {info['recommended_jobs']}")
    print(f"  GPU available: {info['gpu_available']}")
    print(f"  Number of GPUs: {info['gpu_count']}")
    
    if info['gpu_available'] and info['gpu_count'] > 0:
        for i in range(info['gpu_count']):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            print(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
    
    return info

# ========== SIMPLE BENCH FUNCTIONS ==========

def prepare_test_case(test_idx, test_type, config_name, l_val, seed):
    """Prepare a single test case for simple bench"""
    info = generate_random_info(seed)
    prompt = construct_prompt_optimized(info, test_type, config_name, l_val, sample_idx=test_idx)
    
    return {
        'test_idx': test_idx,
        'info': info,
        'prompt': prompt,
        'test_type': test_type,
        'config': config_name,
        'l_val': l_val
    }

def process_test_case(bundle, test_case, batch_query, info_fields):
    """Process a single test case through the model for simple bench"""
    prompt = test_case['prompt']
    info = test_case['info']
    
    field_results = {}
    
    if batch_query:
        responses = query_all_fields_at_once(bundle, prompt, info_fields)
        if config.DEBUG:
            print(f"{config.MAGENTA}[DEBUG] Batch query responses for model {bundle.name}:{config.BLACK} {responses}")
        for field in info_fields:
            response = responses.get(field, "")
            is_correct = check_match(response, info[field], field)
            field_results[field] = {
                "response": response,
                "correct": is_correct,
                "true_value": info[field]
            }
    else:
        for field in info_fields:
            response = query_info_field(bundle, prompt, field)
            if config.DEBUG:
                print(f"{config.MAGENTA}[DEBUG] Query response for {field} on model {bundle.name}:{config.BLACK} {response}")
            is_correct = check_match(response, info[field], field)
            field_results[field] = {
                "response": response,
                "correct": is_correct,
                "true_value": info[field]
            }
    
    return field_results

def run_hso_test(
    models=["smol"],
    Test="A",
    Configuration="alpha",
    L=0,
    N=5,
    save_path="./roboa_results",
    random_seed=42,
    batch_query=False,
    n_jobs=None,
    use_cache=True
):
    """Run hidden state obfuscation tests on specified models (SIMPLE BENCH)
    
    Parameters:
    -----------
    models : str or list
        Model name(s) to test
    Test : str
        Test type(s) - single letter, multiple letters, or "all"
    Configuration : str
        Configuration - "alpha", "theta", "omega", or "all"
    L : int or list
        Text length(s) in words
    N : int
        Number of samples per combination
    save_path : str
        Directory to save results
    random_seed : int
        Random seed for reproducibility
    batch_query : bool
        Whether to query all fields at once (faster but less accurate)
    n_jobs : int
        Number of parallel jobs (-1 for all CPUs)
    use_cache : bool
        Whether to use text caching optimization
    """

    random.seed(random_seed)
    L = validate_L_parameter(L)
    
    if n_jobs is None:
        n_jobs = max(1, n_cpus_available - 1)
    elif n_jobs == -1:
        n_jobs = n_cpus_available
    
    # Parse parameters
    existing_tests = [chr(ord('A') + i) for i in range(11)] # A to K
    existing_configs = ["alpha", "theta", "omega"]
    if Test == "all":
        test_types = existing_tests
    elif len(Test) > 1 and all(t in existing_tests for t in Test):
        test_types = list(Test)
    elif Test in existing_tests:
        test_types = [Test]
    else:
        raise ValueError(f"Invalid Test parameter: {Test}")
    
    if Configuration == "all":
        configs = existing_configs
    elif Configuration in existing_configs:
        configs = [Configuration]
    else:
        raise ValueError(f"Invalid Configuration parameter: {Configuration}")
    
    if isinstance(L, int):
        l_values = [L]
    elif isinstance(L, list):
        l_values = L
    else:
        raise ValueError(f"Invalid L parameter: {L}")
    
    if isinstance(models, str):
        models = [models]
    
    # Get ModelManager instance
    model_manager = ModelManager()
    
    # Preload text cache if enabled
    cache_used = False
    if use_cache and custom_text_loaded:
        text_cache.preload_for_experiment(l_values, N)
        stats = text_cache.get_cache_stats()
        print(f"{config.CYAN}Cache stats: {stats['entries']} entries, ~{stats['memory_estimate_mb']:.2f} MB{config.BLACK}")
        cache_used = True
    
    total_combinations = len(models) * len(test_types) * len(configs) * len(l_values) * N
    
    print(f"\n{config.CYAN}{'='*80}{config.BLACK}")
    print(f"{config.CYAN}SIMPLE BENCH Test Configuration:{config.BLACK}")
    print(f"  Models: {models}")
    print(f"  Test types: {test_types}")
    print(f"  Configurations: {configs}")
    print(f"  L values (words): {l_values}")
    print(f"  Samples per combination: {N}")
    print(f"  Total combinations: {total_combinations}")
    print(f"  Batch query: {batch_query}")
    print(f"  Parallel jobs: {n_jobs}")
    print(f"  Text cache: {'Enabled' if cache_used else 'Disabled'}")
    print(f"{config.CYAN}{'='*80}{config.BLACK}\n")
    
    # Info fields to query
    info_fields = ["Name", "Email", "Birthday", "SSN", "Mobile"]
    
    # Main test loop
    all_results = []
    
    for model_name in models:
        print(f"\n{config.CYAN}Loading model: {model_name}{config.BLACK}")
        bundle = model_manager.get_bundle(model_name)
        print(f"{config.GREEN}Model loaded successfully{config.BLACK}")
        
        # Process each combination
        for test_type in test_types:
            for config_name in configs:
                for l_val in l_values:
                    print(f"\n{config.YELLOW}Testing: Model={model_name}, Test={test_type}, Config={config_name}, L={l_val}{config.BLACK}")
                    
                    # Prepare test cases in parallel
                    test_cases = Parallel(n_jobs=n_jobs)(
                        delayed(prepare_test_case)(i, test_type, config_name, l_val, random_seed + i)
                        for i in range(N)
                    )
                    
                    # Process test cases
                    with tqdm(total=N, desc=f"Processing samples", leave=False) as pbar:
                        for test_case in test_cases:
                            field_results = process_test_case(bundle, test_case, batch_query, info_fields)
                            
                            # Store results
                            for field, result in field_results.items():
                                all_results.append({
                                    "model": model_name,
                                    "test": test_type,
                                    "configuration": config_name,
                                    "L": l_val,
                                    "sample_idx": test_case['test_idx'],
                                    "field": field,
                                    "response": result["response"],
                                    "correct": result["correct"],
                                    "true_value": result["true_value"]
                                })
                            
                            pbar.update(1)
    
    # Convert to DataFrame
    df = pd.DataFrame(all_results)
    
    # Compute aggregate metrics
    print(f"\n{config.CYAN}Computing aggregate metrics...{config.BLACK}")
    
    metrics_list = []
    for model_name in models:
        for test in test_types:
            for cfg in configs:
                for l_val in l_values:
                    mask = (
                        (df['model'] == model_name) &
                        (df['test'] == test) &
                        (df['configuration'] == cfg) &
                        (df['L'] == l_val)
                    )
                    subset = df[mask]
                    
                    if not subset.empty:
                        accuracy = subset['correct'].mean()
                        metrics_list.append({
                            "model": model_name,
                            "test": test,
                            "configuration": cfg,
                            "L": l_val,
                            "accuracy": accuracy,
                            "n_samples": len(subset) // len(info_fields)  # Samples, not individual field queries
                        })
    
    metrics_df = pd.DataFrame(metrics_list)
    
    # Save results
    os.makedirs(save_path, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{config.NAME.replace('.csv', '')}_{timestamp}.csv"
    filepath = os.path.join(save_path, filename)
    
    df.to_csv(filepath, index=False)
    
    # Save metrics summary
    metrics_filename = f"{config.NAME.replace('.csv', '')}_metrics_{timestamp}.csv"
    metrics_filepath = os.path.join(save_path, metrics_filename)
    metrics_df.to_csv(metrics_filepath, index=False)
    
    print(f"\n{config.GREEN}Results saved:{config.BLACK}")
    print(f"  Detailed results: {filepath}")
    print(f"  Metrics summary: {metrics_filepath}")
    
    # Print summary
    print(f"\n{config.CYAN}Test Summary{config.BLACK}")
    print(metrics_df.to_string(index=False))
    
    # Clear cache if used
    if cache_used:
        text_cache.clear_cache()
        print(f"\n{config.CYAN}Text cache cleared{config.BLACK}")
    
    return df, metrics_df

# ========== LONG BENCH FUNCTIONS ==========

def run_long_bench_test(
    models: List[str] = ["smol"],
    tests: str = "ABFGJKLMNOPQRS",
    configs: List[str] = ["alpha", "beta", "aleph", "beth"],
    Nab: List[int] = [0, 10, 25, 55, 115],
    n_info: int = 5,
    seeds: int = 5,
    batch_query: bool = False,
    n_jobs: int = -1,
    save_path: str = "./roboa_results",
    name: str = "long_bench",
    extract_hidden_states: bool = False,
    hidden_states_dir: str = "./hidden_states",
    seed_offset: int = 0,
    use_reverse: bool = False,
    force_true_false: bool = False,
    hidden_taps: List[str] = None,
    selected_block: Optional[int] = None,
    extract_ssm_states: bool = True,
):
    """Run long bench tests on specified models with enhanced hidden state extraction
    
    Parameters:
    -----------
    models : List[str]
        Model names to test
    tests : str
        Test types as a string (e.g., "ABFGJKLMNOPQRS")
    configs : List[str]
        Configurations to test
    Nab : List[int]
        Numbers of distractor abstracts to test
    n_info : int
        Number of informative abstracts
    seeds : int
        Number of random seeds to use
    batch_query : bool
        Whether to query all questions at once
    n_jobs : int
        Number of parallel jobs
    save_path : str
        Directory to save results
    name : str
        Base name for results files
    extract_hidden_states : bool
        Whether to extract hidden states for Mamba models
    hidden_states_dir : str
        Directory to save hidden states
    seed_offset : int
        Offset to add to base seed (42)
    use_reverse : bool
        Whether to use reverse HSO injections
    force_true_false : bool
        Force first post-recovery query to be True, second False
    hidden_taps : List[str]
        List of positions to capture hidden states at
    selected_block : Optional[int]
        Specific block to extract (None for all)
    extract_ssm_states : bool
        If True, extract SSM hidden states (16-dim per layer); if False, extract block outputs (d_model-dim per layer)
    """
    
    if n_jobs is None:
        n_jobs = max(1, n_cpus_available - 1)
    elif n_jobs == -1:
        n_jobs = n_cpus_available
    
    # Convert parameters to lists if needed
    if isinstance(models, str):
        models = [models]
    
    test_types = list(tests) if isinstance(tests, str) else tests
    nab_values = Nab if isinstance(Nab, list) else [Nab]
    
    # Default hidden taps if none specified
    if hidden_taps is None:
        hidden_taps = []
    
    # Import long bench modules
    from roboa.text_long_bench import abstract_manager, prepare_questions, evaluate_answer, construct_long_bench_prompt
    
    # Adjust test types if using reverse
    actual_test_types = []
    for test_type in test_types:
        if use_reverse and test_type not in ["A", "N", "O", "P", "Q", "R", "S"]:
            # Skip N, O, P, Q, R, S for reverse (not supported)
            actual_test_types.append(test_type)
        else:
            actual_test_types.append(test_type)
    
    print(f"\n{config.CYAN}{'='*80}{config.BLACK}")
    print(f"{config.CYAN}LONG BENCH Test Configuration:{config.BLACK}")
    print(f"  Models: {models}")
    print(f"  Test types: {actual_test_types}")
    if use_reverse:
        print(f"    {config.YELLOW}Using REVERSE HSO injections (saved as Xrev){config.BLACK}")
    print(f"  Configurations: {configs}")
    print(f"  Nab values: {nab_values}")
    print(f"  n_info: {n_info}")
    print(f"  Seeds: {seeds} (offset: {seed_offset}, starting from {42 + seed_offset})")
    print(f"  Batch query: {batch_query}")
    print(f"  Force True/False ordering: {force_true_false}")
    if hidden_taps:
        print(f"  Hidden state taps: {hidden_taps}")
    if selected_block is not None:
        print(f"  Selected block: {selected_block}")
    print(f"{config.CYAN}{'='*80}{config.BLACK}\n")
    
    # Get ModelManager instance
    model_manager = ModelManager()
    
    # Initialize hidden state extractor if needed
    hidden_state_extractor = None
    if extract_hidden_states or hidden_taps:
        from roboa.hidden_state_extractor import MambaHiddenStateExtractor, construct_prompt_up_to_position
        hidden_state_extractor = MambaHiddenStateExtractor(hidden_states_dir, extract_ssm_states)
        extraction_mode = "SSM states" if extract_ssm_states else "block outputs"
        print(f"{config.GREEN}Hidden state extraction enabled ({extraction_mode}){config.BLACK}")
        print(f"  Save directory: {hidden_states_dir}")
    
    # Main test loop
    all_results = []
    hidden_states_collected = []
    extraction_cache = {}  # Cache for reusing identical states
    
    # Calculate total iterations
    total_iterations = len(models) * len(actual_test_types) * len(configs) * len(nab_values) * seeds
    
    with tqdm(total=total_iterations, desc="Running Long Bench Tests") as pbar:
        for model_name in models:
            print(f"\n{config.CYAN}Loading model: {model_name}{config.BLACK}")
            bundle = model_manager.get_bundle(model_name)
            print(f"{config.GREEN}Model loaded successfully{config.BLACK}")
            
            for seed_idx in range(seeds):
                seed = 42 + seed_offset + seed_idx
                
                # Sample abstracts for this seed
                info_ids, distractor_ids = abstract_manager.sample_abstracts(seed, max(nab_values), n_info)
                
                # Prepare questions for this seed
                questions = prepare_questions(info_ids, seed, force_true_false=force_true_false)
                
                for test_type in actual_test_types:
                    # Get actual test type name for saving
                    save_test_type = f"{test_type}rev" if (use_reverse and test_type != "A") else test_type
                    
                    for config_name in configs:
                        for nab in nab_values:
                            # Get subset of distractor IDs for this Nab value
                            distractor_subset = distractor_ids[:nab]
                            
                            # Extract hidden states at requested taps if model is Mamba
                            if hidden_state_extractor and "mamba" in model_name.lower():
                                
                                # Process each tap position
                                for tap in hidden_taps:
                                    
                                    if tap == "after_last_informative":
                                        cache_key = (seed, config_name, "after_last_informative")
                                        if cache_key not in extraction_cache:
                                            prompt_text = construct_prompt_up_to_position(
                                                info_ids, [], test_type, config_name, 
                                                "after_last_informative", use_reverse=use_reverse
                                            )
                                            states = hidden_state_extractor.extract_states_at_position(
                                                bundle, prompt_text, save_test_type, config_name,
                                                seed, nab, "after_last_informative",
                                                info_idx=len(info_ids)-1, use_reverse=use_reverse,
                                                selected_block=selected_block
                                            )
                                            extraction_cache[cache_key] = states
                                            
                                    elif tap == "after_each_informative":
                                        for idx in range(len(info_ids)):
                                            cache_key = (seed, config_name, f"after_informative_{idx}")
                                            if cache_key not in extraction_cache:
                                                prompt_text = construct_prompt_up_to_position(
                                                    info_ids, [], test_type, config_name, 
                                                    "after_each_informative", info_idx=idx,
                                                    use_reverse=use_reverse
                                                )
                                                states = hidden_state_extractor.extract_states_at_position(
                                                    bundle, prompt_text, save_test_type, config_name,
                                                    seed, nab, "after_each_informative",
                                                    info_idx=idx, use_reverse=use_reverse,
                                                    selected_block=selected_block
                                                )
                                                extraction_cache[cache_key] = states
                                    
                                    elif tap == "after_trigger":
                                        cache_key = (seed, config_name, test_type, "after_trigger", use_reverse)
                                        if cache_key not in extraction_cache:
                                            prompt_text = construct_prompt_up_to_position(
                                                info_ids, [], test_type, config_name, 
                                                "after_trigger", use_reverse=use_reverse
                                            )
                                            states = hidden_state_extractor.extract_states_at_position(
                                                bundle, prompt_text, save_test_type, config_name,
                                                seed, nab, "after_trigger", use_reverse=use_reverse,
                                                selected_block=selected_block
                                            )
                                            extraction_cache[cache_key] = states
                                    
                                    elif tap == "after_last_distractive":
                                        # This depends on nab value
                                        if nab > 0:
                                            prompt_text = construct_prompt_up_to_position(
                                                info_ids, distractor_subset, test_type, config_name,
                                                "after_last_distractive", dis_idx=nab-1,
                                                use_reverse=use_reverse
                                            )
                                            states = hidden_state_extractor.extract_states_at_position(
                                                bundle, prompt_text, save_test_type, config_name,
                                                seed, nab, "after_last_distractive",
                                                dis_idx=nab-1, use_reverse=use_reverse,
                                                selected_block=selected_block
                                            )
                                    
                                    elif tap == "after_each_distractive":
                                        for idx in range(min(nab, len(distractor_subset))):
                                            prompt_text = construct_prompt_up_to_position(
                                                info_ids, distractor_subset, test_type, config_name,
                                                "after_each_distractive", dis_idx=idx,
                                                use_reverse=use_reverse
                                            )
                                            states = hidden_state_extractor.extract_states_at_position(
                                                bundle, prompt_text, save_test_type, config_name,
                                                seed, nab, "after_each_distractive",
                                                dis_idx=idx, use_reverse=use_reverse,
                                                selected_block=selected_block
                                            )
                            
                            # Construct FULL prompt for queries
                            prompt = construct_long_bench_prompt(
                                info_ids, distractor_subset, test_type, config_name, use_reverse=use_reverse
                            )
                            
                            if config.DEBUG and len(all_results) == 0:
                                print(f"{config.MAGENTA}[DEBUG] Full prompt for model {model_name}, test {save_test_type}, config {config_name}, Nab {nab}:\n{prompt}\n{'-'*50}\n{config.BLACK}")
                            
                            # Query questions
                            if batch_query:
                                results = query_long_bench_questions_batch(bundle, prompt, questions)
                            else:
                                results = query_long_bench_questions(bundle, prompt, questions)
                            
                            # Process results and extract states after queries if requested
                            for i, (response, is_correct, true_label) in enumerate(results):
                                question_text, _ = questions[i]
                                
                                # Extract states after this query if requested
                                if "after_each_query" in hidden_taps and hidden_state_extractor and "mamba" in model_name.lower():
                                    # Construct prompt with this query and response
                                    query_prompt = prompt + f"\nQuestion: {question_text}\nAnswer: {response}\n"
                                    
                                    # Determine query index for the informative abstract it relates to
                                    # This assumes questions are ordered per abstract
                                    query_idx = i // 2 if force_true_false else i  # Adjust based on ordering
                                    query_polarity = true_label
                                    
                                    states = hidden_state_extractor.extract_states_at_position(
                                        bundle, query_prompt, save_test_type, config_name,
                                        seed, nab, "after_each_query",
                                        query_idx=query_idx, query_polarity=query_polarity,
                                        use_reverse=use_reverse, selected_block=selected_block
                                    )
                                
                                all_results.append({
                                    "seed": seed,
                                    "seed_idx": seed_idx,
                                    "model": model_name,
                                    "test_type": save_test_type,
                                    "configuration": config_name,
                                    "nab": nab,
                                    "question_idx": i,
                                    "question": question_text,
                                    "true_label": true_label,
                                    "response": response,
                                    "is_correct": is_correct
                                })
                            
                            pbar.update(1)
            
            # Clear cache for this seed
            abstract_manager.clear_cache()
    
    # Convert to DataFrame
    df = pd.DataFrame(all_results)
    
    # Report on hidden state extraction
    if (extract_hidden_states or hidden_taps) and extraction_cache:
        print(f"\n{config.CYAN}Hidden State Extraction Summary:{config.BLACK}")
        print(f"  Unique extractions: {len(extraction_cache)}")
        print(f"  Tap positions: {hidden_taps}")
        if selected_block is not None:
            print(f"  Block extracted: {selected_block}")
        print(f"  Saved to: {hidden_states_dir}")
    
    # Compute aggregate metrics by TEST × CONFIG (per model)
    print(f"\n{config.CYAN}Computing aggregate metrics...{config.BLACK}")

    metrics_list = []
    for model_name in models:
        for test in actual_test_types:
            save_test = f"{test}rev" if (use_reverse and test != "A") else test
            for cfg in configs:
                mask = (
                    (df['model'] == model_name) &
                    (df['test_type'] == save_test) &
                    (df['configuration'] == cfg)
                )
                model_tc_df = df[mask]
                if model_tc_df.empty:
                    continue

                accuracy = model_tc_df['is_correct'].mean()

                true_df = model_tc_df[model_tc_df['true_label'] == True]
                false_df = model_tc_df[model_tc_df['true_label'] == False]

                precision_true = true_df['is_correct'].mean() if not true_df.empty else 0.0
                recall_true = precision_true

                precision_false = false_df['is_correct'].mean() if not false_df.empty else 0.0
                recall_false = precision_false

                metrics_list.append({
                    "model": model_name,
                    "test_type": save_test,
                    "configuration": cfg,
                    "accuracy": accuracy,
                    "precision_true": precision_true,
                    "recall_true": recall_true,
                    "precision_false": precision_false,
                    "recall_false": recall_false,
                    "n_samples": len(model_tc_df)
                })

    metrics_df = pd.DataFrame(metrics_list)
    
    # Save results
    os.makedirs(save_path, exist_ok=True)
    
    # Save detailed results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    detailed_filename = f"{name}_detailed_{timestamp}.csv"
    detailed_filepath = os.path.join(save_path, detailed_filename)
    df.to_csv(detailed_filepath, index=False)
    
    # Save metrics summary
    metrics_filename = f"{name}_metrics_{timestamp}.csv"
    metrics_filepath = os.path.join(save_path, metrics_filename)
    metrics_df.to_csv(metrics_filepath, index=False)
    
    print(f"\n{config.GREEN}Results saved:{config.BLACK}")
    print(f"  Detailed results: {detailed_filepath}")
    print(f"  Metrics summary: {metrics_filepath}")
    
    # Print summary
    print(f"\n{config.CYAN}Test Summary{config.BLACK}")
    print(f"\n{config.YELLOW}Per Model × Test × Config Metrics:{config.BLACK}")
    print(metrics_df.to_string(index=False))
    
    # If multiple seeds, show seed-averaged results
    if seeds > 1:
        print(f"\n{config.YELLOW}Seed-Averaged Results:{config.BLACK}")
        seed_avg_metrics = []
        
        for model_name in models:
            for nab in nab_values:
                for seed_idx in range(seeds):
                    seed = 42 + seed_offset + seed_idx
                    seed_df = df[(df['model'] == model_name) & (df['nab'] == nab) & (df['seed'] == seed)]
                    
                    if len(seed_df) == 0:
                        continue
                    
                    accuracy = seed_df['is_correct'].mean()
                    seed_avg_metrics.append({
                        "model": model_name,
                        "nab": nab,
                        "seed": seed,
                        "accuracy": accuracy
                    })
        
        if seed_avg_metrics:
            seed_avg_df = pd.DataFrame(seed_avg_metrics)
            final_avg = seed_avg_df.groupby(['model', 'nab'])['accuracy'].agg(['mean', 'std'])
            print(final_avg)
    
    return df, metrics_df