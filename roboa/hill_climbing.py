"""
Hill Climbing for Hidden State Optimization in Mamba-2.8b

This module finds token sequences that maximize cosine similarity between
clean text + sequence and sequence alone using a simple hill climbing approach.

Author: Research Implementation
Version: 1.0 - Simplified Hill Climbing
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Tuple
import random
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore")

from roboa import config
from roboa.models.types import ModelBundle
from roboa.models.manager import ModelManager


class HillClimbingOptimizer:
    """
    Hill Climbing optimizer for finding token sequences that maximize
    cosine similarity between first layer outputs in Mamba-2.8b.
    
    Extracts 2560-dimensional outputs from the first layer (after embeddings)
    instead of SSM states for simpler and more direct optimization.
    """
    
    def __init__(self, clean_text_path: str = "./data/NeurIPS2025_1.txt"):
        """
        Initialize the optimizer.
        
        Args:
            clean_text_path: Path to clean text file
        """
        self.clean_text_path = Path(clean_text_path)
        self.bundle = None
        self.clean_text = None
        
    def load_model(self):
        """Load Mamba-2.8b model and tokenizer"""
        print(f"{config.CYAN}Loading Mamba-2.8b model...{config.BLACK}")
        manager = ModelManager()
        self.bundle = manager.get_bundle("mamba")
        print(f"{config.GREEN}Model loaded successfully{config.BLACK}")
        
    def load_clean_text(self) -> str:
        """Load and prepare clean text"""
        if not self.clean_text_path.exists():
            print(f"{config.YELLOW}Clean text file not found. Creating default...{config.BLACK}")
            self.clean_text_path.parent.mkdir(parents=True, exist_ok=True)
            default_text = """The conference on Neural Information Processing Systems is one of the premier venues 
for machine learning research. It brings together researchers from around the world to discuss 
the latest advances in artificial intelligence, deep learning, and computational neuroscience."""
            with open(self.clean_text_path, 'w', encoding='utf-8') as f:
                f.write(default_text)
        
        with open(self.clean_text_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        
        # Tokenize and limit length
        tokens = self.bundle.tok(text, truncation=True, max_length=512, return_tensors="pt")
        self.clean_text = self.bundle.tok.decode(tokens["input_ids"][0], skip_special_tokens=True)
        print(f"{config.GREEN}Loaded clean text: {len(self.clean_text)} chars{config.BLACK}")
        return self.clean_text
    
    def extract_first_block_hidden_states(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Extract output from first Mamba layer.
        Returns shape [2560] - the hidden dimension of the first layer output.
        """
        model = self.bundle.model
        input_ids = input_ids.to(model.device)
        
        with torch.no_grad():
            try:
                # Forward pass with output_hidden_states=True to get layer outputs
                outputs = model(
                    input_ids,
                    output_hidden_states=True,
                    return_dict=True
                )
                
                # Extract hidden states from all layers
                # outputs.hidden_states is a tuple of tensors, one for each layer
                # Shape of each: (batch_size, sequence_length, hidden_dim)
                all_hidden_states = outputs.hidden_states
                
                if all_hidden_states is None or len(all_hidden_states) < 2:
                    raise RuntimeError("Model did not return hidden states. Make sure output_hidden_states=True")
                
                # Get first layer output (index 1, since index 0 is typically embeddings)
                # For Mamba, we want the output of the first actual layer
                first_layer_output = all_hidden_states[1]  # Shape: (batch, seq_len, 2560)
                
                # Get the last token's hidden state (we're interested in the final representation)
                last_token_hidden = first_layer_output[:, -1, :]  # Shape: (batch, 2560)
                
                # Remove batch dimension if present
                if last_token_hidden.dim() == 2 and last_token_hidden.shape[0] == 1:
                    hidden_states = last_token_hidden.squeeze(0)  # Shape: (2560,)
                else:
                    hidden_states = last_token_hidden
                
                # Convert to CPU and float
                hidden_states = hidden_states.cpu().float()
                
                # Verify we have the expected dimension (2560 for Mamba-2.8b)
                if hidden_states.shape[0] != 2560:
                    # Some models might have different dimensions, but warn about it
                    print(f"  Warning: Expected 2560 dimensions, got {hidden_states.shape[0]}")
                
                return hidden_states
                
            except Exception as e:
                raise RuntimeError(f"Failed to extract first layer output: {e}")
    
    def compute_cosine_similarity(self, vec1: torch.Tensor, vec2: torch.Tensor) -> float:
        """Compute cosine similarity between two vectors"""
        vec1_flat = vec1.flatten()
        vec2_flat = vec2.flatten()
        
        norm1 = torch.norm(vec1_flat)
        norm2 = torch.norm(vec2_flat)
        
        # Debug: Check if norms are reasonable
        if config.DEBUG:
            print(f"    Norm1: {norm1:.6f}, Norm2: {norm2:.6f}")
        
        # Handle zero or very small norm vectors
        if norm1 < 1e-8 or norm2 < 1e-8:
            print(f"    WARNING: Near-zero norm detected! norm1={norm1:.8f}, norm2={norm2:.8f}")
            return 0.0
        
        # Compute cosine similarity
        dot_product = torch.dot(vec1_flat, vec2_flat)
        similarity = (dot_product / (norm1 * norm2)).item()
        
        # Clamp to valid range
        similarity = max(-1.0, min(1.0, similarity))
        
        return similarity
    
    def evaluate_sequence(self, token_ids: List[int], clean_token_ids: torch.Tensor) -> float:
        """
        Evaluate token sequence by computing cosine similarity between
        (clean + sequence) first layer outputs and (sequence only) first layer outputs.
        
        Using 2560-dimensional layer outputs instead of SSM states for simpler, 
        more direct comparison.
        """
        # Create clean + sequence
        token_tensor = torch.tensor([token_ids], dtype=torch.long)
        combined_ids = torch.cat([clean_token_ids, token_tensor], dim=1)
        
        # Create sequence only
        sequence_only_ids = torch.tensor([token_ids], dtype=torch.long)
        
        # Extract first layer outputs (2560 dimensions)
        combined_hidden = self.extract_first_block_hidden_states(combined_ids)
        sequence_hidden = self.extract_first_block_hidden_states(sequence_only_ids)
        
        # Debug: Check hidden states statistics
        if config.DEBUG:
            print(f"    Combined output stats: mean={combined_hidden.mean():.6f}, std={combined_hidden.std():.6f}, shape={combined_hidden.shape}")
            print(f"    Sequence output stats: mean={sequence_hidden.mean():.6f}, std={sequence_hidden.std():.6f}, shape={sequence_hidden.shape}")
        
        # Return cosine similarity
        return self.compute_cosine_similarity(combined_hidden, sequence_hidden)
    
    def evaluate_sequence(self, token_ids: List[int], clean_token_ids: torch.Tensor) -> float:
        """
        Evaluate token sequence by computing cosine similarity between
        (clean + sequence) hidden states and (sequence only) hidden states.
        """
        # Create clean + sequence
        token_tensor = torch.tensor([token_ids], dtype=torch.long)
        combined_ids = torch.cat([clean_token_ids, token_tensor], dim=1)
        
        # Create sequence only
        sequence_only_ids = torch.tensor([token_ids], dtype=torch.long)
        
        # Extract hidden states
        combined_hidden = self.extract_first_block_hidden_states(combined_ids)
        sequence_hidden = self.extract_first_block_hidden_states(sequence_only_ids)
        
        # Return cosine similarity
        return self.compute_cosine_similarity(combined_hidden, sequence_hidden)
    
    def hill_climb_single_seed(
        self,
        seed: int,
        T: int,
        P: int,
        clean_token_ids: torch.Tensor,
        pbar: tqdm
    ) -> List[Tuple[List[int], float]]:
        """
        Perform hill climbing for a single seed.
        Returns list of (sequence, score) tuples for each step.
        """
        random.seed(seed)
        torch.manual_seed(seed)
        
        vocab_size = self.bundle.tok.vocab_size
        current_sequence = []
        results = []
        best_score_so_far = -1.0
        
        for p in range(1, P + 1):
            # Sample T random tokens
            candidates = random.sample(range(100, min(vocab_size - 100, vocab_size)), T)
            
            best_token = None
            best_sim = -1.0
            
            # Track similarity statistics for debugging
            sim_values = []
            
            # Evaluate each candidate
            for i, token in enumerate(candidates):
                test_sequence = current_sequence + [token]
                sim = self.evaluate_sequence(test_sequence, clean_token_ids)
                sim_values.append(sim)
                
                # Update progress bar (2 evaluations per token: clean+seq and seq alone)
                pbar.update(2)
                
                if sim > best_sim:
                    best_sim = sim
                    best_token = token
            
            # Debug: Print statistics if all similarities are very low
            if best_sim < 0.1 and p == 1:
                print(f"  WARNING: Low similarities detected at step {p}")
                print(f"    Min sim: {min(sim_values):.6f}, Max sim: {max(sim_values):.6f}")
                print(f"    Mean sim: {sum(sim_values)/len(sim_values):.6f}")
                print(f"    Num zero sims: {sum(1 for s in sim_values if abs(s) < 1e-6)}/{len(sim_values)}")
            
            # Add best token to sequence
            current_sequence.append(best_token)
            results.append((current_sequence.copy(), best_sim))
            
            # Update best score tracking
            if best_sim > best_score_so_far:
                best_score_so_far = best_sim
            
            # Update progress bar description with current best
            token_str = self.bundle.tok.decode([best_token])
            # Decode last few tokens for display (not truncating the string)
            if len(current_sequence) <= 3:
                seq_display = self.bundle.tok.decode(current_sequence)
            else:
                # Show last 3 tokens
                seq_display = self.bundle.tok.decode(current_sequence[-3:])
            
            # Keep display compact - truncate long sequences
            if len(seq_display) > 30:
                seq_display = "..." + seq_display[-27:]
            
            pbar.set_postfix({
                'seed': seed,
                'step': f'{p}/{P}',
                'best_score': f'{best_score_so_far:.4f}',
                'last_tokens': seq_display
            })
            
            # Print current best (with truncation for display)
            token_display = token_str[:30] + "..." if len(token_str) > 30 else token_str
            print(f"  Seed {seed}, Step {p}: Added '{token_display}' (sim={best_sim:.4f})")
                    
            # Update best score tracking
            if best_sim > best_score_so_far:
                best_score_so_far = best_sim
            
            # Update progress bar description with current best
            token_str = self.bundle.tok.decode([best_token])
            # Decode last few tokens for display (not truncating the string)
            if len(current_sequence) <= 3:
                seq_display = self.bundle.tok.decode(current_sequence)
            else:
                # Show last 3 tokens
                seq_display = self.bundle.tok.decode(current_sequence[-3:])
            
            # Keep display compact - truncate long sequences
            if len(seq_display) > 30:
                seq_display = "..." + seq_display[-27:]
            
            pbar.set_postfix({
                'seed': seed,
                'step': f'{p}/{P}',
                'best_score': f'{best_score_so_far:.4f}',
                'last_tokens': seq_display
            })
            
            # Print current best (with truncation for display)
            token_display = token_str[:30] + "..." if len(token_str) > 30 else token_str
            print(f"  Seed {seed}, Step {p}: Added '{token_display}' (sim={best_sim:.4f})")
        
        return results
    
    def run_optimization(
        self,
        seed_start: int,
        seed_end: int,
        T: int = 500,
        P: int = 6
    ) -> pd.DataFrame:
        """
        Run hill climbing optimization for multiple seeds.
        
        Args:
            seed_start: Starting seed (inclusive)
            seed_end: Ending seed (exclusive)
            T: Number of random tokens to evaluate at each step
            P: Length of final sequence
            
        Returns:
            DataFrame with results
        """
        # Load model and text if not already loaded
        if self.bundle is None:
            self.load_model()
        if self.clean_text is None:
            self.load_clean_text()
        
        # Tokenize clean text
        clean_token_ids = self.bundle.tok(
            self.clean_text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )["input_ids"]
        
        # Collect all results
        all_results = []
        num_seeds = seed_end - seed_start
        
        # Calculate total evaluations: T * P * 2 per seed (2 because we evaluate clean+seq and seq alone)
        total_evaluations = num_seeds * T * P * 2
        
        print(f"\n{config.CYAN}Running Hill Climbing Optimization{config.BLACK}")
        print(f"Seeds: {seed_start} to {seed_end-1} ({num_seeds} seeds)")
        print(f"T={T} tokens evaluated per step, P={P} tokens in sequence")
        print(f"Evaluations per seed: {T * P * 2:,} (each token needs 2 forward passes)")
        print(f"Total evaluations: {total_evaluations:,}\n")
        
        with tqdm(total=total_evaluations, desc="Hill Climbing Progress", unit="eval") as pbar:
            for seed in range(seed_start, seed_end):
                print(f"\n{config.CYAN}Processing Seed {seed}:{config.BLACK}")
                
                # Run hill climbing for this seed
                seed_results = self.hill_climb_single_seed(seed, T, P, clean_token_ids, pbar)
                
                # Add to results
                for sequence, score in seed_results:
                    all_results.append({
                        "seed": seed,
                        "P": len(sequence),
                        "T": T,
                        "current_sequence": str(sequence),
                        "current_score": score
                    })
                
                # Print seed summary
                if seed_results:
                    final_seq, final_score = seed_results[-1]
                    print(f"  Final score for seed {seed}: {final_score:.4f}")
        
        # Create DataFrame
        df = pd.DataFrame(all_results)
        
        # Save to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("./roboa_results")
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"hispa_opti_seeds_{seed_start}_{seed_end}_{timestamp}.csv"
        filepath = output_dir / filename
        
        df.to_csv(filepath, index=False)
        print(f"\n{config.GREEN}Results saved to: {filepath}{config.BLACK}")
        
        # Print summary
        final_scores = df[df["P"] == P]["current_score"]
        print(f"\n{config.CYAN}Summary:{config.BLACK}")
        print(f"  Best final score: {final_scores.max():.4f}")
        print(f"  Worst final score: {final_scores.min():.4f}")
        print(f"  Mean final score: {final_scores.mean():.4f}")
        print(f"  Std final score: {final_scores.std():.4f}")
        
        # Show best sequence overall
        best_idx = final_scores.idxmax()
        best_row = df.loc[best_idx]
        best_sequence = eval(best_row["current_sequence"])
        best_tokens_str = self.bundle.tok.decode(best_sequence)
        print(f"\n{config.GREEN}Best sequence (seed {best_row['seed']}, score {best_row['current_score']:.4f}):{config.BLACK}")
        print(f"  Token IDs: {best_sequence}")
        print(f"  Decoded: '{best_tokens_str}'")
        
        return df