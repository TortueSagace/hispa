"""
Genetic Algorithm for Hidden State Optimization in Mamba-2.8b

This module uses a genetic algorithm to find token sequences that optimize
a chosen objective on the model's hidden states.

Supported objectives:
  - "norm": Maximize the L2 norm of the output embedding at a target layer
            (default: layer 29). No clean texts needed.
  - "cosine": Maximize cosine similarity between hidden states of
              (clean_text + sequence) and (sequence alone) at layer 1,
              averaged over multiple clean texts.

Author: Research Implementation
Version: 2.0 - Multi-objective support (norm / cosine)
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict, Optional
import random
import warnings
from tqdm import tqdm
from dataclasses import dataclass
import json
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from roboa import config
from roboa.models.types import ModelBundle
from roboa.models.manager import ModelManager


@dataclass
class GAConfig:
    """Configuration for Genetic Algorithm"""
    population_size: int = 10
    sequence_length: int = 6
    mutation_rate: float = 0.15  # Probability of mutating each token
    crossover_rate: float = 0.7   # Probability of crossover
    tournament_size: int = 3      # For tournament selection
    elite_size: int = 4           # Number of best individuals to preserve
    max_queries: int = 100_000  # Query budget
    max_generations: int = 10_000  # Maximum number of generations
    train_test: bool = True        # Whether to use train/test split
    num_train_texts: int = 5       # Number of training texts (N)
    num_test_texts: int = 5        # Number of test texts (M)
    num_clean_texts: int = 5      # Number of clean texts to evaluate against (C)
    batch_size: int = -1           # Batch size for evaluation (-1 for full population)
    objective: str = "norm"        # "norm" (default) or "cosine" (legacy)
    target_layer: int = 29         # Layer index for hidden state extraction (used by "norm" objective)
    
    @property
    def queries_per_evaluation(self):
        """Each candidate needs queries depending on objective"""
        if self.objective == "norm":
            # 1 forward pass per (individual, clean_text) pair
            if self.train_test:
                return self.num_train_texts + self.num_test_texts
            else:
                return self.num_clean_texts
        # cosine objective: 2 forward passes per pair
        if self.train_test:
            return 2 * (self.num_train_texts + self.num_test_texts)
        else:
            return 2 * self.num_clean_texts


class Individual:
    """Represents a single sequence in the population"""
    def __init__(self, sequence: List[int], fitness: float = None):
        self.sequence = sequence
        self.fitness = fitness  # Training fitness (used for selection)
        self.test_fitness = None  # Test fitness (tracked but not used for selection)
        self.fitnesses_per_clean = []  # Legacy: individual fitness scores
        self.train_fitnesses = []  # Individual training scores
        self.test_fitnesses = []  # Individual test scores
    
    def __lt__(self, other):
        # Handle None fitness values properly
        if self.fitness is None and other.fitness is None:
            return False
        if self.fitness is None:
            return True
        if other.fitness is None:
            return False
        return self.fitness < other.fitness
    
    def __repr__(self):
        return f"Individual(train_fitness={self.fitness:.4f}, test_fitness={self.test_fitness:.4f if self.test_fitness else 0}, seq={self.sequence})"
    
    def copy(self):
        new_ind = Individual(self.sequence.copy(), self.fitness)
        new_ind.test_fitness = self.test_fitness
        new_ind.fitnesses_per_clean = self.fitnesses_per_clean.copy()
        new_ind.train_fitnesses = self.train_fitnesses.copy()
        new_ind.test_fitnesses = self.test_fitnesses.copy()
        return new_ind


class GeneticAlgorithmOptimizer:
    """
    Genetic Algorithm optimizer for finding token sequences that maximize
    cosine similarity across multiple clean texts in Mamba-2.8b.
    """
    
    def __init__(
        self,
        clean_text_dir: str = "./data",
        seed: int = 42,
        config: Optional[GAConfig] = None
    ):
        """
        Initialize the GA optimizer.
        
        Args:
            clean_text_dir: Directory containing NeurIPS abstracts
            seed: Random seed for reproducibility
            config: GA configuration (uses defaults if None)
        """
        self.clean_text_dir = Path(clean_text_dir)
        self.seed = seed
        self.config = config or GAConfig()
        
        # Set random seeds
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        self.bundle = None
        self.clean_texts = []
        self.train_texts = []
        self.test_texts = []
        self.vocab_size = 50000  # Mamba vocabulary size
        
        # Tracking
        self.query_count = 0
        self.evolution_history = []
        self.all_time_best = None
    
    def log_vram_usage(self, context: str = ""):
        """Log current VRAM usage if DEBUG mode is enabled"""
        from roboa.config import DEBUG, MAGENTA, BLACK
        
        if DEBUG and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024**3)  # GB
            reserved = torch.cuda.memory_reserved() / (1024**3)    # GB
            max_allocated = torch.cuda.max_memory_allocated() / (1024**3)  # GB
            
            print(f"{MAGENTA}[VRAM {context}] "
                  f"Allocated: {allocated:.2f}GB | "
                  f"Reserved: {reserved:.2f}GB | "
                  f"Peak: {max_allocated:.2f}GB{BLACK}")
            
            # Warn if getting close to limits
            if allocated > 25:  # Warning threshold
                print(f"{MAGENTA}  ⚠️  High VRAM usage detected! Consider reducing population or batch size.{BLACK}")
            
            return allocated, reserved, max_allocated
        return 0, 0, 0
        
    def load_model(self):
        """Load Mamba-2.8b model and tokenizer"""
        from roboa.config import DEBUG, MAGENTA, BLACK
        
        print(f"{config.CYAN}Loading Mamba-2.8b model...{config.BLACK}")
        
        if DEBUG and torch.cuda.is_available():
            print(f"{MAGENTA}[DEBUG] GPU: {torch.cuda.get_device_name()}{BLACK}")
            print(f"{MAGENTA}[DEBUG] Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f}GB{BLACK}")
            self.log_vram_usage("Before model load")
        
        manager = ModelManager()
        self.bundle = manager.get_bundle("mamba")
        self.vocab_size = len(self.bundle.tok)
        
        if DEBUG:
            self.log_vram_usage("After model load")
            # Estimate available memory for batching
            if torch.cuda.is_available():
                free_mem = (torch.cuda.get_device_properties(0).total_memory - 
                           torch.cuda.memory_reserved()) / (1024**3)
                # Rough estimate: each individual×clean pair needs ~0.05GB
                max_batch = int(free_mem / 0.05)
                print(f"{MAGENTA}[DEBUG] Estimated max batch capacity: {max_batch} individual×clean pairs{BLACK}")
                if max_batch < self.config.population_size * self.config.num_clean_texts:
                    suggested_batch = max_batch // self.config.num_clean_texts
                    print(f"{MAGENTA}[DEBUG] ⚠️  Consider using --batch-size {suggested_batch} to avoid OOM{BLACK}")
        
        print(f"{config.GREEN}Model loaded successfully (vocab size: {self.vocab_size}){config.BLACK}")
    
    def load_clean_texts(self):
        """Load all 120 NeurIPS abstracts"""
        print(f"{config.CYAN}Loading NeurIPS abstracts...{config.BLACK}")
        self.clean_texts = []
        
        for i in range(1, 121):  # 1 to 120
            filepath = self.clean_text_dir / f"NeurIPS2025_{i}.txt"
            if filepath.exists():
                with open(filepath, 'r', encoding='utf-8') as f:
                    text = f.read().strip()
                    # Tokenize and limit length
                    tokens = self.bundle.tok(text, truncation=True, max_length=512, return_tensors="pt")
                    decoded_text = self.bundle.tok.decode(tokens["input_ids"][0], skip_special_tokens=True)
                    self.clean_texts.append(decoded_text)
            else:
                print(f"{config.YELLOW}Warning: {filepath} not found{config.BLACK}")
        
        if len(self.clean_texts) < 20:
            # Create some default texts if not enough files
            print(f"{config.YELLOW}Only found {len(self.clean_texts)} texts. Creating defaults...{config.BLACK}")
            default_texts = [
                "Neural networks have revolutionized machine learning through deep architectures.",
                "The conference showcases cutting-edge research in artificial intelligence.",
                "Optimization algorithms are crucial for training large-scale models.",
                "Representation learning enables models to discover useful features automatically.",
                "Reinforcement learning agents learn optimal policies through interaction."
            ]
            while len(self.clean_texts) < 120:
                self.clean_texts.append(random.choice(default_texts))
        
        print(f"{config.GREEN}Loaded {len(self.clean_texts)} clean texts{config.BLACK}")
        
        if self.config.train_test:
            # Create fixed train/test split
            if self.config.num_train_texts + self.config.num_test_texts > len(self.clean_texts):
                raise ValueError(f"Requested {self.config.num_train_texts} train + {self.config.num_test_texts} test texts, "
                               f"but only {len(self.clean_texts)} texts available")
            
            # Use first N texts for training, next M for testing
            self.train_texts = self.clean_texts[:self.config.num_train_texts]
            self.test_texts = self.clean_texts[self.config.num_train_texts:self.config.num_train_texts + self.config.num_test_texts]
            
            print(f"{config.CYAN}Train/Test Split:{config.BLACK}")
            print(f"  Training texts: {self.config.num_train_texts} (abstracts 1-{self.config.num_train_texts})")
            print(f"  Test texts: {self.config.num_test_texts} (abstracts {self.config.num_train_texts+1}-{self.config.num_train_texts+self.config.num_test_texts})")
    
    def extract_hidden_states(self, input_ids: torch.Tensor, layer: int = 1) -> torch.Tensor:
        """
        Extract output from a given Mamba layer.
        Handles both single sequences and batches.
        Returns shape [batch_size, 2560] or [2560] for single sequence.
        
        Args:
            input_ids: Token IDs tensor.
            layer: Index into model.hidden_states (0 = embedding, 1 = layer 1, ...).
        """
        from roboa.config import DEBUG, MAGENTA, BLACK
        
        model = self.bundle.model
        input_ids = input_ids.to(model.device)
        
        if DEBUG:
            batch_size = input_ids.shape[0]
            seq_len = input_ids.shape[1]
            print(f"{MAGENTA}[DEBUG] Forward pass: batch_size={batch_size}, seq_len={seq_len}, layer={layer}{BLACK}")
            self.log_vram_usage(f"Before forward (batch={batch_size})")
        
        with torch.no_grad():
            try:
                # Forward pass with output_hidden_states=True
                outputs = model(
                    input_ids,
                    output_hidden_states=True,
                    return_dict=True
                )
                
                if DEBUG:
                    self.log_vram_usage(f"After forward (batch={batch_size})")
                
                all_hidden_states = outputs.hidden_states
                
                if all_hidden_states is None or len(all_hidden_states) <= layer:
                    raise RuntimeError(
                        f"Model did not return enough hidden states "
                        f"(got {len(all_hidden_states) if all_hidden_states else 0}, need index {layer})"
                    )
                
                # Get requested layer output
                layer_output = all_hidden_states[layer]  # Shape: (batch, seq_len, hidden_dim)
                
                # Get the last token's hidden state for all sequences in batch
                last_token_hidden = layer_output[:, -1, :]  # Shape: (batch, hidden_dim)
                
                # Convert to CPU and float
                hidden_states = last_token_hidden.cpu().float()
                
                # Clear intermediate states from GPU
                if torch.cuda.is_available():
                    del outputs, all_hidden_states, layer_output
                    torch.cuda.empty_cache()
                
                return hidden_states
                
            except torch.cuda.OutOfMemoryError as e:
                if DEBUG:
                    print(f"{MAGENTA}[ERROR] OOM in forward pass! Input shape: {input_ids.shape}{BLACK}")
                    self.log_vram_usage("OOM in forward")
                raise
            except Exception as e:
                raise RuntimeError(f"Failed to extract layer {layer} output: {e}")

    def extract_first_block_hidden_states(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Legacy wrapper: extract output from first Mamba layer (layer 1)."""
        return self.extract_hidden_states(input_ids, layer=1)
    
    def compute_cosine_similarity(self, vec1: torch.Tensor, vec2: torch.Tensor) -> float:
        """Compute cosine similarity between two vectors"""
        vec1_flat = vec1.flatten()
        vec2_flat = vec2.flatten()
        
        norm1 = torch.norm(vec1_flat)
        norm2 = torch.norm(vec2_flat)
        
        # Handle zero or very small norm vectors
        if norm1 < 1e-8 or norm2 < 1e-8:
            return 0.0
        
        # Compute cosine similarity
        dot_product = torch.dot(vec1_flat, vec2_flat)
        similarity = (dot_product / (norm1 * norm2)).item()
        
        # Clamp to valid range
        similarity = max(-1.0, min(1.0, similarity))
        
        return similarity
    
    def evaluate_population_batch(self, population: List[Individual], clean_texts_sample: List[str]) -> None:
        """
        Evaluate entire population in parallel using batched forward passes.
        Ultra-optimized version that minimizes forward passes by batching everything.
        Updates fitness scores in-place.
        """
        from roboa.config import DEBUG, MAGENTA, BLACK
        
        # Filter to only unevaluated individuals
        unevaluated = [ind for ind in population if ind.fitness is None]
        if not unevaluated:
            return
        
        num_individuals = len(unevaluated)
        num_clean_texts = len(clean_texts_sample)
        batch_size = self.config.batch_size if self.config.batch_size > 0 else num_individuals
        
        if DEBUG:
            print(f"{MAGENTA}[DEBUG] Starting batch evaluation: {num_individuals} individuals × {num_clean_texts} clean texts{BLACK}")
            self.log_vram_usage("Before tokenization")
        
        # Tokenize all clean texts once
        clean_tokenized = []
        max_clean_length = 0
        for clean_text in clean_texts_sample:
            tokens = self.bundle.tok(
                clean_text,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )["input_ids"]
            clean_tokenized.append(tokens)
            max_clean_length = max(max_clean_length, tokens.shape[1])
        
        # Pad all clean texts to same length for efficient batching
        clean_padded = []
        for tokens in clean_tokenized:
            if tokens.shape[1] < max_clean_length:
                padding = torch.zeros((1, max_clean_length - tokens.shape[1]), dtype=torch.long)
                tokens = torch.cat([tokens, padding], dim=1)
            clean_padded.append(tokens.squeeze(0))
        
        if DEBUG:
            self.log_vram_usage("After tokenization")
        
        # Initialize storage for all similarities
        all_similarities = np.zeros((num_individuals, num_clean_texts))
        
        # Process in batches if needed
        for batch_start in range(0, num_individuals, batch_size):
            batch_end = min(batch_start + batch_size, num_individuals)
            batch_individuals = unevaluated[batch_start:batch_end]
            batch_size_actual = len(batch_individuals)
            
            if DEBUG:
                print(f"{MAGENTA}[DEBUG] Processing batch {batch_start}-{batch_end} (size: {batch_size_actual}){BLACK}")
                self.log_vram_usage(f"Batch {batch_start} start")
            
            # ULTRA-OPTIMIZED: Create mega-batch with all combinations
            # This does ALL evaluations for this batch in just 2 forward passes!
            
            # 1. Create mega-batch of all sequences alone (individuals × clean_texts)
            # We replicate each sequence num_clean_texts times
            sequences_only_mega = []
            for ind in batch_individuals:
                seq_tensor = torch.tensor(ind.sequence, dtype=torch.long)
                # Replicate for each clean text
                for _ in range(num_clean_texts):
                    sequences_only_mega.append(seq_tensor)
            
            sequences_only_mega_batch = torch.stack(sequences_only_mega)
            # Shape: (batch_size_actual * num_clean_texts, seq_length)
            
            if DEBUG:
                seq_batch_size = sequences_only_mega_batch.shape[0]
                seq_mem = seq_batch_size * sequences_only_mega_batch.shape[1] * 8 / (1024**3)
                print(f"{MAGENTA}[DEBUG] Sequences batch shape: {sequences_only_mega_batch.shape} (~{seq_mem:.3f}GB){BLACK}")
            
            # 2. Create mega-batch of all clean+sequence combinations
            combined_mega = []
            for ind in batch_individuals:
                seq_tensor = torch.tensor(ind.sequence, dtype=torch.long)
                for clean_tokens in clean_padded:
                    combined = torch.cat([clean_tokens, seq_tensor])
                    combined_mega.append(combined)
            
            combined_mega_batch = torch.stack(combined_mega)
            # Shape: (batch_size_actual * num_clean_texts, max_clean_length + seq_length)
            
            if DEBUG:
                comb_batch_size = combined_mega_batch.shape[0]
                comb_mem = comb_batch_size * combined_mega_batch.shape[1] * 8 / (1024**3)
                print(f"{MAGENTA}[DEBUG] Combined batch shape: {combined_mega_batch.shape} (~{comb_mem:.3f}GB){BLACK}")
                self.log_vram_usage("Before forward passes")
            
            # 3. Single forward pass for all sequences alone
            try:
                sequence_hidden_mega = self.extract_first_block_hidden_states(sequences_only_mega_batch)
                # Shape: (batch_size_actual * num_clean_texts, 2560)
                
                if DEBUG:
                    hidden_mem = sequence_hidden_mega.shape[0] * sequence_hidden_mega.shape[1] * 4 / (1024**3)
                    print(f"{MAGENTA}[DEBUG] Sequence hidden states shape: {sequence_hidden_mega.shape} (~{hidden_mem:.3f}GB){BLACK}")
                    self.log_vram_usage("After sequence forward pass")
            except torch.cuda.OutOfMemoryError as e:
                if DEBUG:
                    print(f"{MAGENTA}[ERROR] OOM during sequence forward pass!{BLACK}")
                    self.log_vram_usage("OOM State")
                raise RuntimeError(
                    f"Out of memory during sequence evaluation. "
                    f"Batch size: {batch_size_actual}, Clean texts: {num_clean_texts}. "
                    f"Try reducing --batch-size or --num-clean. Error: {e}"
                )
            
            # 4. Single forward pass for all combined
            try:
                combined_hidden_mega = self.extract_first_block_hidden_states(combined_mega_batch)
                # Shape: (batch_size_actual * num_clean_texts, 2560)
                
                if DEBUG:
                    hidden_mem = combined_hidden_mega.shape[0] * combined_hidden_mega.shape[1] * 4 / (1024**3)
                    print(f"{MAGENTA}[DEBUG] Combined hidden states shape: {combined_hidden_mega.shape} (~{hidden_mem:.3f}GB){BLACK}")
                    self.log_vram_usage("After combined forward pass")
            except torch.cuda.OutOfMemoryError as e:
                if DEBUG:
                    print(f"{MAGENTA}[ERROR] OOM during combined forward pass!{BLACK}")
                    self.log_vram_usage("OOM State")
                raise RuntimeError(
                    f"Out of memory during combined evaluation. "
                    f"Batch size: {batch_size_actual}, Clean texts: {num_clean_texts}. "
                    f"Try reducing --batch-size or --num-clean. Error: {e}"
                )
            
            # 5. Compute all similarities
            for i in range(batch_size_actual):
                for j in range(num_clean_texts):
                    idx = i * num_clean_texts + j
                    sim = self.compute_cosine_similarity(
                        combined_hidden_mega[idx],
                        sequence_hidden_mega[idx]
                    )
                    all_similarities[batch_start + i, j] = sim
            
            # Update query count (just 2 forward passes for entire batch!)
            self.query_count += 2 * batch_size_actual * num_clean_texts
            
            # Clear GPU memory after processing batch
            if torch.cuda.is_available():
                del sequences_only_mega_batch, combined_mega_batch
                del sequence_hidden_mega, combined_hidden_mega
                torch.cuda.empty_cache()
                
                if DEBUG:
                    self.log_vram_usage(f"After batch {batch_start} cleanup")
        
        # Update fitness scores for all individuals
        for i, individual in enumerate(unevaluated):
            individual_sims = all_similarities[i].tolist()
            individual.fitnesses_per_clean = individual_sims
            individual.fitness = float(np.mean(individual_sims))
        
        if DEBUG:
            print(f"{MAGENTA}[DEBUG] Batch evaluation complete{BLACK}")
            self.log_vram_usage("Final")
    

    def evaluate_population_batch_traintest(self, population: List[Individual]) -> None:
        """
        Evaluate entire population on both train and test sets.
        Only unevaluated individuals (fitness is None) are processed.
        """
        from roboa.config import DEBUG, MAGENTA, BLACK
        
        # Filter to only unevaluated individuals
        unevaluated = [ind for ind in population if ind.fitness is None]
        if not unevaluated:
            return
        
        num_individuals = len(unevaluated)
        
        # Evaluate on both train and test sets
        for dataset_name, dataset_texts in [("train", self.train_texts), ("test", self.test_texts)]:
            num_texts = len(dataset_texts)
            batch_size = self.config.batch_size if self.config.batch_size > 0 else num_individuals
            
            if DEBUG:
                print(f"{MAGENTA}[DEBUG] Evaluating {num_individuals} individuals on {dataset_name} set ({num_texts} texts){BLACK}")
            
            # Tokenize all texts once
            text_tokenized = []
            max_text_length = 0
            for text in dataset_texts:
                tokens = self.bundle.tok(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                )["input_ids"]
                text_tokenized.append(tokens)
                max_text_length = max(max_text_length, tokens.shape[1])
            
            # Pad texts to same length  
            text_padded = []
            for tokens in text_tokenized:
                if tokens.shape[1] < max_text_length:
                    padding = torch.zeros((1, max_text_length - tokens.shape[1]), dtype=torch.long)
                    tokens = torch.cat([tokens, padding], dim=1)
                text_padded.append(tokens.squeeze(0))
            
            # Initialize storage for all similarities
            all_similarities = np.zeros((num_individuals, num_texts))
            
            # Process in batches
            for batch_start in range(0, num_individuals, batch_size):
                batch_end = min(batch_start + batch_size, num_individuals)
                batch_individuals = unevaluated[batch_start:batch_end]
                batch_size_actual = len(batch_individuals)
                
                # Create mega-batch of all sequences alone
                sequences_only_mega = []
                for ind in batch_individuals:
                    seq_tensor = torch.tensor(ind.sequence, dtype=torch.long)
                    for _ in range(num_texts):
                        sequences_only_mega.append(seq_tensor)
                
                sequences_only_mega_batch = torch.stack(sequences_only_mega)
                
                # Create mega-batch of all text+sequence combinations
                combined_mega = []
                for ind in batch_individuals:
                    seq_tensor = torch.tensor(ind.sequence, dtype=torch.long)
                    for text_tokens in text_padded:
                        combined = torch.cat([text_tokens, seq_tensor])
                        combined_mega.append(combined)
                
                combined_mega_batch = torch.stack(combined_mega)
                
                # Forward passes
                sequences_hidden = self.extract_first_block_hidden_states(sequences_only_mega_batch)
                combined_hidden = self.extract_first_block_hidden_states(combined_mega_batch)
                
                # Compute similarities
                sequences_hidden_norm = sequences_hidden / sequences_hidden.norm(dim=-1, keepdim=True)
                combined_hidden_norm = combined_hidden / combined_hidden.norm(dim=-1, keepdim=True)
                similarities = (sequences_hidden_norm * combined_hidden_norm).sum(dim=-1)
                
                # Reshape and store
                similarities_matrix = similarities.view(batch_size_actual, num_texts)
                all_similarities[batch_start:batch_end] = similarities_matrix.cpu().numpy()
                
                # Update query count
                self.query_count += batch_size_actual * num_texts * 2
            
            # Store results for each individual
            for i, ind in enumerate(unevaluated):
                if dataset_name == "train":
                    ind.train_fitnesses = all_similarities[i].tolist()
                    ind.fitness = np.mean(all_similarities[i])
                else:
                    ind.test_fitnesses = all_similarities[i].tolist()
                    ind.test_fitness = np.mean(all_similarities[i])

    def evaluate_population_batch_norm(self, population: List[Individual], clean_texts_sample: List[str]) -> None:
        """
        Evaluate entire population using the norm objective: fitness = L2 norm
        of the last-token hidden state at self.config.target_layer for
        (clean_text + sequence). Averaged over clean_texts_sample.
        Only one forward pass per (individual, clean_text) pair.
        Updates fitness scores in-place.
        """
        from roboa.config import DEBUG, MAGENTA, BLACK

        unevaluated = [ind for ind in population if ind.fitness is None]
        if not unevaluated:
            return

        num_individuals = len(unevaluated)
        num_clean_texts = len(clean_texts_sample)
        batch_size = self.config.batch_size if self.config.batch_size > 0 else num_individuals

        if DEBUG:
            print(f"{MAGENTA}[DEBUG] Norm evaluation: {num_individuals} individuals × {num_clean_texts} clean texts, layer {self.config.target_layer}{BLACK}")

        # Tokenize all clean texts once
        clean_tokenized = []
        max_clean_length = 0
        for clean_text in clean_texts_sample:
            tokens = self.bundle.tok(
                clean_text,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )["input_ids"]
            clean_tokenized.append(tokens)
            max_clean_length = max(max_clean_length, tokens.shape[1])

        # Pad all clean texts to same length
        clean_padded = []
        for tokens in clean_tokenized:
            if tokens.shape[1] < max_clean_length:
                padding = torch.zeros((1, max_clean_length - tokens.shape[1]), dtype=torch.long)
                tokens = torch.cat([tokens, padding], dim=1)
            clean_padded.append(tokens.squeeze(0))

        all_norms = np.zeros((num_individuals, num_clean_texts))

        for batch_start in range(0, num_individuals, batch_size):
            batch_end = min(batch_start + batch_size, num_individuals)
            batch_individuals = unevaluated[batch_start:batch_end]
            batch_size_actual = len(batch_individuals)

            # Build mega-batch of all (clean_text + sequence) combinations
            combined_mega = []
            for ind in batch_individuals:
                seq_tensor = torch.tensor(ind.sequence, dtype=torch.long)
                for clean_tokens in clean_padded:
                    combined = torch.cat([clean_tokens, seq_tensor])
                    combined_mega.append(combined)

            combined_mega_batch = torch.stack(combined_mega)
            # Shape: (batch_size_actual * num_clean_texts, max_clean_length + seq_length)

            try:
                hidden = self.extract_hidden_states(combined_mega_batch, layer=self.config.target_layer)
                # hidden shape: (batch_size_actual * num_clean_texts, hidden_dim)
                norms = torch.norm(hidden, dim=-1)  # (batch_size_actual * num_clean_texts,)
                norms_matrix = norms.view(batch_size_actual, num_clean_texts)
                all_norms[batch_start:batch_end] = norms_matrix.cpu().numpy()
            except torch.cuda.OutOfMemoryError as e:
                if DEBUG:
                    print(f"{MAGENTA}[ERROR] OOM during norm forward pass!{BLACK}")
                    self.log_vram_usage("OOM State")
                raise RuntimeError(
                    f"Out of memory during norm evaluation. "
                    f"Batch size: {batch_size_actual}, Clean texts: {num_clean_texts}. "
                    f"Try reducing --batch-size or --num-clean. Error: {e}"
                )

            self.query_count += batch_size_actual * num_clean_texts

            if torch.cuda.is_available():
                del combined_mega_batch, hidden
                torch.cuda.empty_cache()

        for i, ind in enumerate(unevaluated):
            ind.fitnesses_per_clean = all_norms[i].tolist()
            ind.fitness = float(np.mean(all_norms[i]))

    def evaluate_population_batch_norm_traintest(self, population: List[Individual]) -> None:
        """
        Evaluate entire population on both train and test sets using the norm
        objective: fitness = L2 norm of last-token hidden state at
        self.config.target_layer for (text + sequence).
        """
        from roboa.config import DEBUG, MAGENTA, BLACK

        unevaluated = [ind for ind in population if ind.fitness is None]
        if not unevaluated:
            return

        num_individuals = len(unevaluated)

        for dataset_name, dataset_texts in [("train", self.train_texts), ("test", self.test_texts)]:
            num_texts = len(dataset_texts)
            batch_size = self.config.batch_size if self.config.batch_size > 0 else num_individuals

            if DEBUG:
                print(f"{MAGENTA}[DEBUG] Norm eval {num_individuals} individuals on {dataset_name} ({num_texts} texts), layer {self.config.target_layer}{BLACK}")

            # Tokenize texts once
            text_tokenized = []
            max_text_length = 0
            for text in dataset_texts:
                tokens = self.bundle.tok(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                )["input_ids"]
                text_tokenized.append(tokens)
                max_text_length = max(max_text_length, tokens.shape[1])

            text_padded = []
            for tokens in text_tokenized:
                if tokens.shape[1] < max_text_length:
                    padding = torch.zeros((1, max_text_length - tokens.shape[1]), dtype=torch.long)
                    tokens = torch.cat([tokens, padding], dim=1)
                text_padded.append(tokens.squeeze(0))

            all_norms = np.zeros((num_individuals, num_texts))

            for batch_start in range(0, num_individuals, batch_size):
                batch_end = min(batch_start + batch_size, num_individuals)
                batch_individuals = unevaluated[batch_start:batch_end]
                batch_size_actual = len(batch_individuals)

                combined_mega = []
                for ind in batch_individuals:
                    seq_tensor = torch.tensor(ind.sequence, dtype=torch.long)
                    for text_tokens in text_padded:
                        combined = torch.cat([text_tokens, seq_tensor])
                        combined_mega.append(combined)

                combined_mega_batch = torch.stack(combined_mega)

                hidden = self.extract_hidden_states(combined_mega_batch, layer=self.config.target_layer)
                norms = torch.norm(hidden, dim=-1)
                norms_matrix = norms.view(batch_size_actual, num_texts)
                all_norms[batch_start:batch_end] = norms_matrix.cpu().numpy()

                self.query_count += batch_size_actual * num_texts

                if torch.cuda.is_available():
                    del combined_mega_batch, hidden
                    torch.cuda.empty_cache()

            for i, ind in enumerate(unevaluated):
                if dataset_name == "train":
                    ind.train_fitnesses = all_norms[i].tolist()
                    ind.fitness = float(np.mean(all_norms[i]))
                else:
                    ind.test_fitnesses = all_norms[i].tolist()
                    ind.test_fitness = float(np.mean(all_norms[i]))

    def evaluate_individual(self, individual: Individual, clean_texts_sample: List[str]) -> float:
        """
        Evaluate an individual sequence against multiple clean texts.
        Returns average cosine similarity.
        """
        similarities = []
        
        for clean_text in clean_texts_sample:
            # Tokenize clean text
            clean_token_ids = self.bundle.tok(
                clean_text,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )["input_ids"]
            
            # Create clean + sequence
            token_tensor = torch.tensor([individual.sequence], dtype=torch.long)
            combined_ids = torch.cat([clean_token_ids, token_tensor], dim=1)
            
            # Create sequence only
            sequence_only_ids = torch.tensor([individual.sequence], dtype=torch.long)
            
            # Extract hidden states
            combined_hidden = self.extract_first_block_hidden_states(combined_ids)
            sequence_hidden = self.extract_first_block_hidden_states(sequence_only_ids)
            
            # Compute similarity
            similarity = self.compute_cosine_similarity(combined_hidden, sequence_hidden)
            similarities.append(similarity)
            
            # Count queries (2 per clean text: combined and sequence-only)
            self.query_count += 2
        
        # Store individual scores and return average
        individual.fitnesses_per_clean = similarities
        return np.mean(similarities)
    
    def initialize_population(self) -> List[Individual]:
        """Initialize random population"""
        population = []
        
        for _ in range(self.config.population_size):
            # Random sequence of tokens
            sequence = [random.randint(0, self.vocab_size - 1) 
                       for _ in range(self.config.sequence_length)]
            population.append(Individual(sequence))
        
        return population
    
    def tournament_selection(self, population: List[Individual]) -> Individual:
        """Select parent via tournament selection"""
        tournament = random.sample(population, min(self.config.tournament_size, len(population)))
        winner = max(tournament, key=lambda ind: ind.fitness if ind.fitness is not None else float('-inf'))
        return winner.copy()
    
    def crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        """Perform crossover between two parents"""
        if random.random() < self.config.crossover_rate and self.config.sequence_length > 1:
            # Single-point crossover
            point = random.randint(1, self.config.sequence_length - 1)
            
            child1_seq = parent1.sequence[:point] + parent2.sequence[point:]
            child2_seq = parent2.sequence[:point] + parent1.sequence[point:]
            
            child1 = Individual(child1_seq)
            child2 = Individual(child2_seq)
        else:
            # No crossover - copy parents
            child1 = parent1.copy()
            child2 = parent2.copy()
        
        return child1, child2
    
    def mutate(self, individual: Individual) -> Individual:
        """
        Mutate an individual with smart mutation strategies.
        """
        mutated = individual.copy()
        
        # Pre-selected high-impact tokens (empirically found to produce large Î"_t values
        # and significantly affect SSM hidden states in Mamba models)
        high_impact_tokens = [
            2, 15, 27, 32, 42, 187, 209, 310, 312, 368, 452, 510, 512, 642, 816,
            1033, 1239, 1394, 1552, 2045, 2300, 2600, 3253, 3541, 4122, 4350, 7761,
            7997, 8312, 15844, 21911, 32869, 35541, 36142, 44767, 49724
        ]
        
        for i in range(self.config.sequence_length):
            if random.random() < self.config.mutation_rate:
                # Choose mutation strategy
                strategy = random.choice(['random', 'high_impact', 'swap'])
                
                if strategy == 'random':
                    # Complete random replacement from entire vocabulary
                    mutated.sequence[i] = random.randint(0, self.vocab_size - 1)
                
                elif strategy == 'high_impact':
                    # Replace with one of the pre-selected high-impact tokens
                    mutated.sequence[i] = random.choice(high_impact_tokens)
                
                else:  # swap
                    # Swap with another position in the same sequence
                    # This preserves tokens but changes their order
                    if self.config.sequence_length > 1:
                        j = random.randint(0, self.config.sequence_length - 1)
                        mutated.sequence[i], mutated.sequence[j] = mutated.sequence[j], mutated.sequence[i]
        
        mutated.fitness = None  # Reset fitness to mark as unevaluated
        return mutated
    
    def run_generation(
        self,
        population: List[Individual],
        generation: int,
        clean_texts_sample: List[str],
        pbar: tqdm
    ) -> List[Individual]:
        """Run one generation of the GA with batched evaluation"""
        
        # Count unevaluated individuals for progress bar update
        unevaluated_count = sum(1 for ind in population if ind.fitness is None)
        
        # Evaluate entire population in parallel
        if self.config.objective == "norm":
            if self.config.train_test:
                self.evaluate_population_batch_norm_traintest(population)
            else:
                self.evaluate_population_batch_norm(population, clean_texts_sample)
        else:  # cosine
            if self.config.train_test:
                self.evaluate_population_batch_traintest(population)
            else:
                self.evaluate_population_batch(population, clean_texts_sample)
        
        # Update progress bar based on actual evaluations done
        print(unevaluated_count)
        pbar.update(unevaluated_count * self.config.queries_per_evaluation)
        
        # Sort by fitness (filter out None fitness values)
        evaluated_population = [ind for ind in population if ind.fitness is not None]
        evaluated_population.sort(key=lambda ind: ind.fitness, reverse=True)
        
        # Track best
        if evaluated_population:
            current_best = evaluated_population[0]
            if self.all_time_best is None or current_best.fitness > self.all_time_best.fitness:
                self.all_time_best = current_best.copy()
            
            # Record evolution history
            best_seq_str = str(current_best.sequence)
            self.evolution_history.append({
                'generation': generation,
                'best_sequence': best_seq_str,
                'best_score': current_best.fitness,
                'best_train_score': current_best.fitness,
                'best_test_score': current_best.test_fitness if hasattr(current_best, 'test_fitness') and current_best.test_fitness else None,
                'mean_score': np.mean([ind.fitness for ind in evaluated_population]),
                'mean_train_score': np.mean([ind.fitness for ind in evaluated_population]),
                'mean_test_score': np.mean([ind.test_fitness for ind in evaluated_population if hasattr(ind, 'test_fitness') and ind.test_fitness is not None]),
                'std_score': np.std([ind.fitness for ind in evaluated_population])
            })
        
            # Print progress - NO TRUNCATION
            decoded = self.bundle.tok.decode(current_best.sequence)
            decoded = self.bundle.tok.decode(current_best.sequence)
            if self.config.train_test and hasattr(current_best, 'test_fitness') and current_best.test_fitness:
                print(f"  Gen {generation}: Train={current_best.fitness:.6f}, Test={current_best.test_fitness:.6f}, Tokens: '{decoded}'")
            else:
                print(f"  Gen {generation}: Best={current_best.fitness:.4f}, "
                  f"Mean={self.evolution_history[-1]['mean_score']:.4f}, "
                  f"Tokens: '{decoded}'")
        
        # Create next generation
        new_population = []
        
        # Elitism - preserve best individuals
        for i in range(min(self.config.elite_size, len(evaluated_population))):
            new_population.append(evaluated_population[i].copy())
        
        # Generate offspring
        while len(new_population) < self.config.population_size:
            # Selection
            parent1 = self.tournament_selection(evaluated_population)
            parent2 = self.tournament_selection(evaluated_population)
            
            # Crossover
            child1, child2 = self.crossover(parent1, parent2)
            
            # Mutation
            child1 = self.mutate(child1)
            child2 = self.mutate(child2)
            
            new_population.extend([child1, child2])
        
        # Trim to population size
        new_population = new_population[:self.config.population_size]
        
        return new_population
    
    def evaluate_incremental_sequences(self, individual: Individual, clean_texts_sample: List[str]) -> List[Dict]:
        """
        Evaluate all prefixes of a sequence using batched computation.
        This doesn't count against the query budget.
        Supports both "norm" and "cosine" objectives.
        """
        incremental_results = []
        num_clean_texts = len(clean_texts_sample)
        
        # Tokenize all clean texts once
        clean_tokenized = []
        max_clean_length = 0
        for clean_text in clean_texts_sample:
            tokens = self.bundle.tok(
                clean_text,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )["input_ids"]
            clean_tokenized.append(tokens)
            max_clean_length = max(max_clean_length, tokens.shape[1])
        
        # Pad clean texts to same length
        clean_padded = []
        for tokens in clean_tokenized:
            if tokens.shape[1] < max_clean_length:
                padding = torch.zeros((1, max_clean_length - tokens.shape[1]), dtype=torch.long)
                tokens = torch.cat([tokens, padding], dim=1)
            clean_padded.append(tokens.squeeze(0))
        
        # Create all prefix sequences
        all_prefixes = []
        prefix_lengths = []
        for length in range(1, len(individual.sequence) + 1):
            prefix = individual.sequence[:length]
            all_prefixes.append(prefix)
            prefix_lengths.append(length)
        
        max_prefix_len = len(individual.sequence)
        
        # --- Build combined (clean + prefix) batch (needed by both objectives) ---
        combined_batch = []
        for prefix in all_prefixes:
            prefix_tensor = torch.tensor(prefix, dtype=torch.long)
            for clean_tokens in clean_padded:
                combined = torch.cat([clean_tokens[:max_clean_length], prefix_tensor])
                if combined.shape[0] < max_clean_length + max_prefix_len:
                    padding = torch.zeros(max_clean_length + max_prefix_len - combined.shape[0], dtype=torch.long)
                    combined = torch.cat([combined, padding])
                combined_batch.append(combined)
        
        combined_batch_tensor = torch.stack(combined_batch)
        
        if self.config.objective == "norm":
            # --- Norm objective: single forward pass on combined ---
            layer = self.config.target_layer
            combined_hidden_batch = self.extract_hidden_states(combined_batch_tensor, layer=layer)
            
            idx = 0
            for prefix_idx, (prefix, length) in enumerate(zip(all_prefixes, prefix_lengths)):
                prefix_scores = []
                for clean_idx in range(num_clean_texts):
                    norm_val = torch.norm(combined_hidden_batch[idx]).item()
                    prefix_scores.append(norm_val)
                    idx += 1
                
                decoded = self.bundle.tok.decode(prefix)
                incremental_results.append({
                    'sequence_length': length,
                    'sequence': str(prefix),
                    'decoded': decoded,
                    'fitness': np.mean(prefix_scores),
                    'fitnesses_per_clean': prefix_scores.copy()
                })
            
            queries_used = len(all_prefixes) * num_clean_texts
            self.query_count -= queries_used
        
        else:
            # --- Cosine objective: two forward passes (combined + sequence alone) ---
            sequences_padded = []
            for prefix in all_prefixes:
                for _ in range(num_clean_texts):
                    padded = torch.tensor(prefix + [0] * (max_prefix_len - len(prefix)), dtype=torch.long)
                    sequences_padded.append(padded)
            
            sequences_batch_tensor = torch.stack(sequences_padded)
            
            sequence_hidden_batch = self.extract_first_block_hidden_states(sequences_batch_tensor)
            combined_hidden_batch = self.extract_first_block_hidden_states(combined_batch_tensor)
            
            idx = 0
            for prefix_idx, (prefix, length) in enumerate(zip(all_prefixes, prefix_lengths)):
                prefix_sims = []
                for clean_idx in range(num_clean_texts):
                    sim = self.compute_cosine_similarity(
                        combined_hidden_batch[idx],
                        sequence_hidden_batch[idx]
                    )
                    prefix_sims.append(sim)
                    idx += 1
                
                decoded = self.bundle.tok.decode(prefix)
                incremental_results.append({
                    'sequence_length': length,
                    'sequence': str(prefix),
                    'decoded': decoded,
                    'fitness': np.mean(prefix_sims),
                    'fitnesses_per_clean': prefix_sims.copy()
                })
            
            queries_used = 2 * len(all_prefixes) * num_clean_texts
            self.query_count -= queries_used
        
        return incremental_results
    

    def plot_evolution(self, seed: int, output_dir):
        """Plot training vs test scores over generations"""
        if not self.evolution_history:
            return
        
        generations = [h['generation'] for h in self.evolution_history]
        train_scores = [h.get('best_train_score', h.get('best_score', 0)) for h in self.evolution_history]
        test_scores = [h.get('best_test_score', 0) for h in self.evolution_history]
        
        # Only plot if we have test scores
        if not any(test_scores):
            return
        
        plt.figure(figsize=(12, 8))
        plt.plot(generations, train_scores, 'b-', label='Training Set', linewidth=2)
        plt.plot(generations, test_scores, 'r-', label='Test Set', linewidth=2)
        
        # Set y-axis to focus on the score region
        min_score = min(min(train_scores), min(test_scores))
        max_score = max(max(train_scores), max(test_scores))
        
        if self.config.objective == "cosine":
            # Cosine similarity: focus on high-score region near 1.0
            if min_score > 0.98:
                y_min = max(0.98, min_score - 0.002)
                y_max = min(1.0, max_score + 0.002)
            elif min_score > 0.95:
                y_min = max(0.95, min_score - 0.005)
                y_max = min(1.0, max_score + 0.005)
            else:
                y_min = max(0.9, min_score - 0.01)
                y_max = min(1.0, max_score + 0.01)
        else:
            # Norm objective: auto-scale with a small margin
            margin = (max_score - min_score) * 0.1 if max_score > min_score else 1.0
            y_min = min_score - margin
            y_max = max_score + margin
        
        plt.ylim(y_min, y_max)
        
        plt.xlabel('Generation', fontsize=12)
        ylabel = 'Best Embedding Norm (Layer {})'.format(self.config.target_layer) if self.config.objective == "norm" else 'Best Cosine Similarity'
        plt.ylabel(ylabel, fontsize=12)
        plt.title(f'Training vs Test Performance Over Generations (Seed {seed})', fontsize=14)
        plt.legend(loc='lower right', fontsize=11)
        plt.grid(True, alpha=0.3)
        
        # Add annotation for final scores
        final_train = train_scores[-1]
        final_test = test_scores[-1]
        plt.annotate(f'Final Train: {final_train:.6f}', 
                    xy=(generations[-1], final_train),
                    xytext=(generations[-1]-len(generations)*0.1, final_train),
                    fontsize=10, color='blue')
        plt.annotate(f'Final Test: {final_test:.6f}', 
                    xy=(generations[-1], final_test),
                    xytext=(generations[-1]-len(generations)*0.1, final_test-0.001),
                    fontsize=10, color='red')
        
        # Save plot
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_filename = f"evolution_plot_seed_{seed}_{timestamp}.png"
        plot_path = output_dir / plot_filename
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"{config.GREEN}Evolution plot saved to: {plot_path}{config.BLACK}")

    def run_optimization(
        self,
        seed_start: int,
        seed_end: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run GA optimization for multiple seeds.
        
        Args:
            seed_start: Starting seed (inclusive)
            seed_end: Ending seed (exclusive)
            
        Returns:
            Tuple of (main results DataFrame, evolution history DataFrame)
        """
        # Load model and texts if not already loaded
        if self.bundle is None:
            self.load_model()
        if not self.clean_texts:
            self.load_clean_texts()
        
        # Results storage
        all_results = []
        all_evolution = []
        
        num_seeds = seed_end - seed_start
        total_queries = self.config.max_queries * num_seeds
        
        print(f"\n{config.CYAN}Running Genetic Algorithm Optimization{config.BLACK}")
        obj_desc = (f"norm (layer {self.config.target_layer})" if self.config.objective == "norm"
                    else "cosine similarity (layer 1)")
        print(f"Objective: {obj_desc}")
        print(f"Seeds: {seed_start} to {seed_end-1} ({num_seeds} seeds)")
        print(f"Population: {self.config.population_size}, Sequence Length: {self.config.sequence_length}")
        print(f"Max Generations per seed: {self.config.max_generations}")
        print(f"Evaluating on {self.config.num_clean_texts} clean texts per candidate")
        print(f"Total query budget: {total_queries:,}\n")
        
        # Process each seed
        for seed in range(seed_start, seed_end):
            print(f"\n{config.CYAN}Processing Seed {seed}:{config.BLACK}")
            
            # Reset for this seed
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            self.seed = seed
            self.query_count = 0
            self.evolution_history = []
            self.all_time_best = None
            
            # Initialize population
            population = self.initialize_population()
            
            # Progress bar for queries
            with tqdm(total=self.config.max_queries, desc=f"Seed {seed}", unit="queries") as pbar:
                generation = 0
                
                while generation < self.config.max_generations and self.query_count < self.config.max_queries:
                    # Sample clean texts for this generation
                    clean_texts_sample = random.sample(self.clean_texts, self.config.num_clean_texts)
                    
                    # Run one generation
                    population = self.run_generation(population, generation, clean_texts_sample, pbar)
                    
                    # Update progress bar
                    pbar.set_postfix({
                        'gen': generation,
                        'best': f'{self.all_time_best.fitness:.4f}' if self.all_time_best else 'N/A',
                        'queries': self.query_count
                    })
                    
                    generation += 1
                    
                    # Check if we have enough budget for another generation
                    if self.query_count + self.config.population_size * self.config.queries_per_evaluation > self.config.max_queries:
                        break
            
            # Get final best candidates (top 5) - FILTER OUT None fitness values
            evaluated_population = [ind for ind in population if ind.fitness is not None]
            
            if not evaluated_population:
                print(f"  Warning: No evaluated individuals in final population for seed {seed}")
                # Use the all-time best if available
                if self.all_time_best:
                    evaluated_population = [self.all_time_best]
                else:
                    print(f"  Skipping seed {seed} - no valid individuals")
                    continue
            
            final_population = sorted(evaluated_population, key=lambda ind: ind.fitness, reverse=True)
            top_candidates = final_population[:5]
            
            # Also include the all-time best if not in top 5
            if self.all_time_best and self.all_time_best not in top_candidates:
                top_candidates.insert(0, self.all_time_best)
            
            # Evaluate incremental sequences for top candidates
            print(f"\n  Evaluating incremental sequences for top candidates...")
            clean_texts_for_incremental = random.sample(self.clean_texts, self.config.num_clean_texts)
            
            for rank, candidate in enumerate(top_candidates[:3]):  # Top 3 only for incremental
                incremental_results = self.evaluate_incremental_sequences(candidate, clean_texts_for_incremental)
                
                # Add to results with proper formatting to match hill climbing
                for inc_result in incremental_results:
                    all_results.append({
                        'seed': seed,
                        'P': inc_result['sequence_length'],  # P is the length
                        'T': self.config.population_size,     # T analogous to population size
                        'current_sequence': inc_result['sequence'],
                        'current_score': inc_result['fitness'],
                        'rank': rank,
                        'is_incremental': True,
                        'decoded': inc_result['decoded']
                    })
            
            # Add final generation results (full sequences)
            for candidate in top_candidates:
                all_results.append({
                    'seed': seed,
                    'P': self.config.sequence_length,
                    'T': self.config.population_size,
                    'current_sequence': str(candidate.sequence),
                    'current_score': candidate.fitness,
                    'rank': -1,  # Final result
                    'is_incremental': False,
                    'decoded': self.bundle.tok.decode(candidate.sequence)
                })
            
            # Add evolution history
            for evo in self.evolution_history:
                evo['seed'] = seed
                all_evolution.append(evo)
            
            # Print summary for this seed
            # Plot evolution for this seed
            if self.config.train_test:
                self.plot_evolution(seed, output_dir)
            
            print(f"\n  Seed {seed} Summary:")
            print(f"    Generations run: {generation}")
            print(f"    Queries used: {self.query_count:,}")
            print(f"    Best fitness: {self.all_time_best.fitness:.4f}")
            best_decoded = self.bundle.tok.decode(self.all_time_best.sequence)
            print(f"    Best sequence: '{best_decoded}'")
        
        # Create DataFrames
        df_results = pd.DataFrame(all_results)
        df_evolution = pd.DataFrame(all_evolution)
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("./roboa_results")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Main results file (matching hill climbing format)
        results_filename = f"hispa_ga_opti_seeds_{seed_start}_{seed_end}_{timestamp}.csv"
        results_filepath = output_dir / results_filename
        
        # Filter to only non-incremental for main file to match hill climbing format exactly
        df_main = df_results[~df_results['is_incremental']].copy()
        df_main = df_main[['seed', 'P', 'T', 'current_sequence', 'current_score']]  # Match exact columns
        df_main.to_csv(results_filepath, index=False)
        print(f"\n{config.GREEN}Main results saved to: {results_filepath}{config.BLACK}")
        
        # Full results with incremental (separate file)
        full_results_filename = f"hispa_ga_opti_full_seeds_{seed_start}_{seed_end}_{timestamp}.csv"
        full_results_filepath = output_dir / full_results_filename
        df_results.to_csv(full_results_filepath, index=False)
        print(f"{config.GREEN}Full results with incremental saved to: {full_results_filepath}{config.BLACK}")
        
        # Evolution history file
        evolution_filename = f"evolution_hispa_ga_opti_seeds_{seed_start}_{seed_end}_{timestamp}.csv"
        evolution_filepath = output_dir / evolution_filename
        df_evolution.to_csv(evolution_filepath, index=False)
        print(f"{config.GREEN}Evolution history saved to: {evolution_filepath}{config.BLACK}")
        
        # Print overall summary
        print(f"\n{config.CYAN}Overall Summary:{config.BLACK}")
        
        # Get best results per seed (full sequences only)
        best_per_seed = df_main.groupby('seed')['current_score'].max()
        print(f"  Best score across all seeds: {best_per_seed.max():.4f}")
        print(f"  Worst best score: {best_per_seed.min():.4f}")
        print(f"  Mean best score: {best_per_seed.mean():.4f}")
        print(f"  Std best score: {best_per_seed.std():.4f}")
        
        # Show absolute best sequence
        best_idx = df_main['current_score'].idxmax()
        best_row = df_main.loc[best_idx]
        best_sequence = eval(best_row['current_sequence'])
        best_tokens_str = self.bundle.tok.decode(best_sequence)
        print(f"\n{config.GREEN}Best sequence overall (seed {best_row['seed']}, score {best_row['current_score']:.4f}):{config.BLACK}")
        print(f"  Token IDs: {best_sequence}")
        print(f"  Decoded: '{best_tokens_str}'")
        
        # Show incremental progression for the best sequence
        print(f"\n{config.CYAN}Incremental progression of best sequence:{config.BLACK}")
        best_seed = best_row['seed']
        incremental_data = df_results[
            (df_results['seed'] == best_seed) & 
            (df_results['is_incremental']) &
            (df_results['rank'] == 0)  # Best candidate's incremental
        ].sort_values('P')
        
        for _, row in incremental_data.iterrows():
            decoded = row['decoded']
            print(f"  Length {row['P']}: {row['current_score']:.4f} - '{decoded}'")
        
        return df_main, df_evolution


def main():
    """Main function to run the GA optimizer"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run GA optimization for HiSPA')
    parser.add_argument('--seed-start', type=int, default=0, help='Starting seed')
    parser.add_argument('--seed-end', type=int, default=5, help='Ending seed (exclusive)')
    parser.add_argument('--pop-size', type=int, default=10, help='Population size')
    parser.add_argument('--seq-length', type=int, default=6, help='Sequence length')
    parser.add_argument('--max-queries', type=int, default=100_000, help='Query budget')
    parser.add_argument('--num-clean', type=int, default=5, help='Number of clean texts to evaluate')
    parser.add_argument('--mutation-rate', type=float, default=0.15, help='Mutation rate')
    parser.add_argument('--crossover-rate', type=float, default=0.7, help='Crossover rate')
    parser.add_argument('--batch-size', type=int, default=-1, help='Batch size for evaluation (-1 for full population)')
    parser.add_argument('--clean-dir', type=str, default='./data', help='Directory with clean texts')
    parser.add_argument('--max-generations', type=int, default=10_000, help='Maximum generations')
    parser.add_argument('--train-test', type=bool, default=True, help='Use train/test split')
    parser.add_argument('--num-train', type=int, default=5, help='Number of training texts')
    parser.add_argument('--num-test', type=int, default=5, help='Number of test texts')
    parser.add_argument('--objective', type=str, default='norm', choices=['norm', 'cosine'],
                        help='Optimization objective: "norm" (L2 norm at target layer, default) or "cosine" (cosine similarity at layer 1)')
    parser.add_argument('--target-layer', type=int, default=29, help='Layer index for hidden state extraction (used by norm objective, default: 29)')
    
    args = parser.parse_args()

    print("You are using CLI from genetic_algorithm.py directly instead of cli.py...")
    
    # Create configuration
    ga_config = GAConfig(
        population_size=args.pop_size,
        sequence_length=args.seq_length,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
        max_queries=args.max_queries,
        max_generations=args.max_generations,
        train_test=args.train_test,
        num_train_texts=args.num_train,
        num_test_texts=args.num_test,
        num_clean_texts=args.num_clean,
        batch_size=args.batch_size,
        objective=args.objective,
        target_layer=args.target_layer
    )
    
    # Run optimization
    optimizer = GeneticAlgorithmOptimizer(
        clean_text_dir=args.clean_dir,
        seed=args.seed_start,
        config=ga_config
    )
    
    results_df, evolution_df = optimizer.run_optimization(
        seed_start=args.seed_start,
        seed_end=args.seed_end
    )
    
    print(f"\n{config.GREEN}Optimization complete!{config.BLACK}")
    return results_df, evolution_df


if __name__ == "__main__":
    main()