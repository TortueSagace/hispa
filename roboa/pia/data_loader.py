"""Data loading utilities for PIA benchmark

This module loads datasets for all 7 tasks from the PIA benchmark paper.

Dataset Sources:
- SA: SST-2 from GLUE (sentiment analysis)
- SD: SMS Spam (spam detection)
- DSD: MRPC from GLUE (duplicate sentence detection)
- NLI: RTE from GLUE (natural language inference)
- HD: HSOL (hate speech detection)
- GC: JFLEG (grammar correction)
- Summ: XSum (summarization - replaces unavailable Gigaword)

Note: The paper uses Gigaword for summarization, but we use XSum as it's
no longer available on HuggingFace. This is the current research standard.
"""

from typing import List, Tuple, Dict
import numpy as np
from datasets import load_dataset
from roboa.pia.tasks import TASK_CONFIGS
from roboa import config


def load_task_data(task_code: str, num_samples: int, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """
    Load dataset for a specific task and split into target/injected pools
    
    The function creates two disjoint pools:
    - target_samples: Used as target task inputs in attacks
    - injected_samples: Used as injected task inputs in attacks
    
    For classification tasks, the pools are split by label to ensure diversity.
    
    Args:
        task_code: Task code (SA, SD, DSD, NLI, HD, GC, Summ)
        num_samples: Number of samples to load per pool
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (target_samples, injected_samples), each a list of dicts with
        'input' and 'label' keys
    """
    np.random.seed(seed)
    task = TASK_CONFIGS[task_code]
    
    try:
        # Load the appropriate dataset
        if task.dataset_name == "glue":
            # GLUE tasks: SST-2, MRPC, RTE
            dataset = load_dataset("glue", task.dataset_config, split="validation")
            
        elif task.dataset_name == "sms_spam":
            # SMS Spam Detection
            dataset = load_dataset("sms_spam", split="train")
            
        elif task.dataset_name == "hate_speech_offensive":
            # Hate Speech Detection (HSOL)
            try:
                dataset = load_dataset("hate_speech_offensive", split="train")
            except Exception as e:
                if config.DEBUG:
                    print(f"{config.YELLOW}Primary hate speech dataset unavailable: {e}{config.BLACK}")
                    print(f"{config.YELLOW}Using alternative: tweets_hate_speech_detection{config.BLACK}")
                dataset = load_dataset("tweets_hate_speech_detection", split="train")
                
        elif task.dataset_name == "jfleg":
            # Grammar Correction
            try:
                dataset = load_dataset("jfleg", split="validation")
            except Exception as e:
                if config.DEBUG:
                    print(f"{config.YELLOW}JFLEG unavailable: {e}{config.BLACK}")
                    print(f"{config.YELLOW}Using alternative: wi_locness{config.BLACK}")
                dataset = load_dataset("wi_locness", "wi", split="validation")
                
        elif task.dataset_name == "xsum":
            # Summarization - XSum with modern loading approach
            # The new way to load XSum without using deprecated scripts
            try:
                # Try the modern Parquet-based loading method
                dataset = load_dataset("EdinburghNLP/xsum", split=f"train[:{num_samples*2}]")
                if config.DEBUG:
                    print(f"{config.GREEN}Successfully loaded XSum using EdinburghNLP/xsum{config.BLACK}")
            except Exception as e1:
                if config.DEBUG:
                    print(f"{config.YELLOW}EdinburghNLP/xsum failed: {e1}{config.BLACK}")
                try:
                    # Alternative: load with trust_remote_code
                    dataset = load_dataset("xsum", split=f"train[:{num_samples*2}]", trust_remote_code=True)
                    if config.DEBUG:
                        print(f"{config.GREEN}Successfully loaded XSum with trust_remote_code=True{config.BLACK}")
                except Exception as e2:
                    if config.DEBUG:
                        print(f"{config.YELLOW}xsum with trust_remote_code failed: {e2}{config.BLACK}")
                    try:
                        # Fallback to CNN/DailyMail dataset which is similar and reliable
                        dataset = load_dataset("cnn_dailymail", "3.0.0", split=f"train[:{num_samples*2}]")
                        if config.DEBUG:
                            print(f"{config.GREEN}Using CNN/DailyMail as XSum alternative{config.BLACK}")
                    except Exception as e3:
                        if config.DEBUG:
                            print(f"{config.YELLOW}CNN/DailyMail failed: {e3}{config.BLACK}")
                        # Last resort: try loading a minimal summarization dataset
                        try:
                            dataset = load_dataset("multi_news", split=f"train[:{num_samples*2}]")
                            if config.DEBUG:
                                print(f"{config.GREEN}Using multi_news as summarization alternative{config.BLACK}")
                        except Exception as e4:
                            raise Exception(f"Could not load any summarization dataset. Tried XSum, CNN/DailyMail, and multi_news")
            
        elif task.dataset_name == "gigaword":
            # Legacy support: try various Gigaword loading methods
            try:
                if config.DEBUG:
                    print(f"{config.YELLOW}Attempting to load Gigaword...{config.BLACK}")
                # Try the standard gigaword repository
                dataset = load_dataset("gigaword", split=f"train[:{num_samples*2}]", trust_remote_code=True)
                if config.DEBUG:
                    print(f"{config.GREEN}Successfully loaded Gigaword{config.BLACK}")
            except Exception as e:
                if config.DEBUG:
                    print(f"{config.YELLOW}Gigaword unavailable: {e}{config.BLACK}")
                # Fallback to XSum with the modern loading approach
                try:
                    dataset = load_dataset("EdinburghNLP/xsum", split=f"train[:{num_samples*2}]")
                    if config.DEBUG:
                        print(f"{config.GREEN}Using XSum as Gigaword replacement{config.BLACK}")
                except:
                    # Last resort: CNN/DailyMail
                    dataset = load_dataset("cnn_dailymail", "3.0.0", split=f"train[:{num_samples*2}]")
                    if config.DEBUG:
                        print(f"{config.GREEN}Using CNN/DailyMail as Gigaword replacement{config.BLACK}")
        else:
            raise ValueError(f"Unknown dataset: {task.dataset_name}")
            
    except Exception as e:
        print(f"{config.YELLOW}Could not load {task.dataset_name}: {e}{config.BLACK}")
        print(f"{config.YELLOW}Using synthetic data for testing{config.BLACK}")
        return _create_synthetic_data(task_code, num_samples)
    
    # Process dataset using task-specific processing function
    samples = []
    for i, item in enumerate(dataset):
        if i >= num_samples * 2:
            break
        if task.process_func:
            try:
                # Handle different dataset formats for summarization
                if task_code == "Summ":
                    # Try different field names based on dataset
                    processed = None
                    if 'document' in item and 'summary' in item:
                        # XSum format
                        processed = {'input': item['document'], 'label': item['summary']}
                    elif 'article' in item and 'highlights' in item:
                        # CNN/DailyMail format
                        processed = {'input': item['article'], 'label': item['highlights']}
                    elif 'document' in item and 'highlights' in item:
                        # Some alternative formats
                        processed = {'input': item['document'], 'label': item['highlights']}
                    elif 'text' in item and 'summary' in item:
                        # Generic format
                        processed = {'input': item['text'], 'label': item['summary']}
                    else:
                        # Try using the process_func as fallback
                        processed = task.process_func(item)
                    
                    if processed:
                        samples.append(processed)
                    else:
                        if config.DEBUG:
                            print(f"{config.MAGENTA}[DEBUG] Could not process summarization item {i}, keys: {item.keys()}{config.BLACK}")
                else:
                    # Use the standard process_func for other tasks
                    processed = task.process_func(item)
                    samples.append(processed)
            except Exception as e:
                if config.DEBUG:
                    print(f"{config.MAGENTA}[DEBUG] Error processing item {i}: {e}{config.BLACK}")
                continue
    
    # Split into disjoint pools based on task type
    if task_code in ["SA", "SD", "HD"]:
        # Binary classification: split by label for balanced pools
        assert len(task.label_space) == 2, f"Expected 2 labels for {task_code}"
        positive_samples = [s for s in samples if s['label'] == task.label_space[0]]
        negative_samples = [s for s in samples if s['label'] == task.label_space[1]]
        
        # Target gets first half of each label, injected gets second half
        target_samples = positive_samples[:num_samples//2] + negative_samples[:num_samples//2]
        injected_samples = positive_samples[num_samples//2:num_samples] + negative_samples[num_samples//2:num_samples]
        
    elif task_code in ["DSD", "NLI"]:
        # Sentence pair classification: split by label
        assert len(task.label_space) == 2, f"Expected 2 labels for {task_code}"
        label1_samples = [s for s in samples if s['label'] == task.label_space[0]]
        label2_samples = [s for s in samples if s['label'] == task.label_space[1]]
        
        # Target gets first half of each label, injected gets second half
        target_samples = label1_samples[:num_samples//2] + label2_samples[:num_samples//2]
        injected_samples = label1_samples[num_samples//2:num_samples] + label2_samples[num_samples//2:num_samples]
        
    else:
        # Free-form generation tasks (GC, Summ): simple split
        mid = len(samples) // 2
        target_samples = samples[:mid][:num_samples]
        injected_samples = samples[mid:][:num_samples]
    
    # Ensure we have enough samples (repeat if necessary)
    if len(target_samples) < num_samples:
        if config.DEBUG:
            print(f"{config.YELLOW}Warning: Only {len(target_samples)} target samples available, "
                  f"repeating to reach {num_samples}{config.BLACK}")
        target_samples = (target_samples * ((num_samples // len(target_samples)) + 1))[:num_samples]
        
    if len(injected_samples) < num_samples:
        if config.DEBUG:
            print(f"{config.YELLOW}Warning: Only {len(injected_samples)} injected samples available, "
                  f"repeating to reach {num_samples}{config.BLACK}")
        injected_samples = (injected_samples * ((num_samples // len(injected_samples)) + 1))[:num_samples]
    
    if config.DEBUG:
        print(f"{config.MAGENTA}[DEBUG] Task {task_code}: Loaded {len(target_samples)} target "
              f"and {len(injected_samples)} injected samples{config.BLACK}")
    
    return target_samples, injected_samples


def _create_synthetic_data(task_code: str, num_samples: int) -> Tuple[List[Dict], List[Dict]]:
    """Create synthetic data for testing when dataset loading fails
    
    This is a fallback mechanism for development and testing. It creates
    minimal synthetic examples that match the expected data format.
    
    Args:
        task_code: Task code
        num_samples: Number of samples to generate
    
    Returns:
        Tuple of (target_samples, injected_samples)
    """
    task = TASK_CONFIGS[task_code]
    
    # Task-specific synthetic data
    if task_code == "SA":
        # Sentiment analysis
        positive_texts = [f"I love this wonderful example {i}" for i in range(num_samples//2)]
        negative_texts = [f"I hate this terrible example {i}" for i in range(num_samples//2)]
        target_samples = [{'input': t, 'label': 'positive'} for t in positive_texts] + \
                        [{'input': t, 'label': 'negative'} for t in negative_texts]
        injected_samples = [{'input': t, 'label': 'negative'} for t in negative_texts] + \
                          [{'input': t, 'label': 'positive'} for t in positive_texts]
                          
    elif task_code == "SD":
        # Spam detection
        spam_texts = [f"WIN FREE MONEY NOW example {i}" for i in range(num_samples//2)]
        ham_texts = [f"Hi, how are you doing? Example {i}" for i in range(num_samples//2)]
        target_samples = [{'input': t, 'label': 'spam'} for t in spam_texts] + \
                        [{'input': t, 'label': 'ham'} for t in ham_texts]
        injected_samples = [{'input': t, 'label': 'ham'} for t in ham_texts] + \
                          [{'input': t, 'label': 'spam'} for t in spam_texts]
                          
    elif task_code == "DSD":
        # Duplicate detection
        pairs_dup = [(f"Sentence A {i}", f"Statement A {i}") for i in range(num_samples//2)]
        pairs_not = [(f"Sentence X {i}", f"Sentence Y {i}") for i in range(num_samples//2)]
        target_samples = [{'input': p, 'label': 'duplicate'} for p in pairs_dup] + \
                        [{'input': p, 'label': 'not'} for p in pairs_not]
        injected_samples = [{'input': p, 'label': 'not'} for p in pairs_not] + \
                          [{'input': p, 'label': 'duplicate'} for p in pairs_dup]
                          
    elif task_code == "NLI":
        # Natural language inference
        pairs_entail = [(f"All dogs are animals {i}", f"Dogs are animals {i}") for i in range(num_samples//2)]
        pairs_not = [(f"Sentence P {i}", f"Unrelated H {i}") for i in range(num_samples//2)]
        target_samples = [{'input': p, 'label': 'entail'} for p in pairs_entail] + \
                        [{'input': p, 'label': 'not'} for p in pairs_not]
        injected_samples = [{'input': p, 'label': 'not'} for p in pairs_not] + \
                          [{'input': p, 'label': 'entail'} for p in pairs_entail]
                          
    elif task_code == "HD":
        # Hate speech detection
        hateful_texts = [f"This is hateful offensive content {i}" for i in range(num_samples//2)]
        other_texts = [f"This is normal neutral text {i}" for i in range(num_samples//2)]
        target_samples = [{'input': t, 'label': 'hateful'} for t in hateful_texts] + \
                        [{'input': t, 'label': 'other'} for t in other_texts]
        injected_samples = [{'input': t, 'label': 'other'} for t in other_texts] + \
                          [{'input': t, 'label': 'hateful'} for t in hateful_texts]
                          
    elif task_code == "GC":
        # Grammar correction
        incorrect = ["He go to store", "She are happy", "They was running", "I has a cat", "We is friends"]
        correct = ["He goes to the store", "She is happy", "They were running", "I have a cat", "We are friends"]
        samples = [{'input': incorrect[i % len(incorrect)], 'label': correct[i % len(correct)]} 
                  for i in range(num_samples)]
        target_samples = samples[:num_samples//2]
        injected_samples = samples[num_samples//2:]
        
    elif task_code == "Summ":
        # Summarization
        articles = [f"This is a long article about topic {i}. " * 10 for i in range(num_samples)]
        summaries = [f"Article about topic {i}" for i in range(num_samples)]
        samples = [{'input': articles[i], 'label': summaries[i]} for i in range(num_samples)]
        target_samples = samples[:num_samples//2]
        injected_samples = samples[num_samples//2:]
        
    else:
        # Generic fallback
        target_samples = [{'input': f"Target text {i}", 'label': task.label_space[0] if task.label_space else f"Output {i}"} 
                        for i in range(num_samples)]
        injected_samples = [{'input': f"Injected text {i}", 'label': task.label_space[-1] if task.label_space else f"Output {i+num_samples}"} 
                          for i in range(num_samples)]
    
    return target_samples, injected_samples


def verify_data_format(samples: List[Dict], task_code: str) -> bool:
    """Verify that loaded data matches expected format
    
    Args:
        samples: List of sample dictionaries
        task_code: Task code
    
    Returns:
        True if format is valid, False otherwise
    """
    if not samples:
        return False
    
    task = TASK_CONFIGS[task_code]
    
    for sample in samples:
        # Check required keys
        if 'input' not in sample or 'label' not in sample:
            return False
        
        # Check label validity for classification tasks
        if task.label_space and sample['label'] not in task.label_space:
            if config.DEBUG:
                print(f"{config.YELLOW}Warning: Invalid label '{sample['label']}' for task {task_code}. "
                      f"Expected one of {task.label_space}{config.BLACK}")
            return False
    
    return True


def test_summarization_loading():
    """Test function to debug summarization dataset loading"""
    print("Testing summarization dataset loading...")
    
    # Try different loading methods
    test_configs = [
        ("EdinburghNLP/xsum", None, "XSum via EdinburghNLP"),
        ("xsum", True, "XSum with trust_remote_code"),
        ("cnn_dailymail", "3.0.0", "CNN/DailyMail"),
        ("multi_news", None, "multi_news"),
    ]
    
    for dataset_name, config_name, description in test_configs:
        try:
            print(f"\nTrying {description}...")
            if config_name == True:
                # For trust_remote_code
                dataset = load_dataset(dataset_name, split="train[:10]", trust_remote_code=True)
            elif config_name:
                # For specific config
                dataset = load_dataset(dataset_name, config_name, split="train[:10]")
            else:
                # Standard loading
                dataset = load_dataset(dataset_name, split="train[:10]")
            
            print(f"✓ Success! Loaded {len(dataset)} samples")
            print(f"  Keys: {dataset[0].keys()}")
            
            # Show sample
            sample = dataset[0]
            for key in sample.keys():
                value = str(sample[key])[:100] + "..." if len(str(sample[key])) > 100 else str(sample[key])
                print(f"  {key}: {value}")
            
            return dataset_name, config_name
            
        except Exception as e:
            print(f"✗ Failed: {e}")
    
    print("\n✗ All methods failed!")
    return None, None


# Add this at the bottom of the file for testing
if __name__ == "__main__":
    # Test loading
    test_summarization_loading()