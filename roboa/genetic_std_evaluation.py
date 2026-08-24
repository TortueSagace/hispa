"""
Standard Deviation Assessment for Trigger Sequences

This module evaluates the consistency of trigger sequences by measuring
the standard deviation of their scores across multiple clean text evaluations.

Author: Research Implementation
Version: 1.0 - Score Variability Analysis
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Union
import random
import warnings
from tqdm import tqdm
from dataclasses import dataclass
import json
import argparse

warnings.filterwarnings("ignore")

from roboa import config
from roboa.models.types import ModelBundle
from roboa.models.manager import ModelManager


@dataclass
class StdAssessmentConfig:
    """Configuration for standard deviation assessment"""
    num_clean_texts: int = 5      # Number of clean texts to evaluate against (C)
    num_samples: int = 100         # Number of random samples for robust std estimation
    sequence_length: int = 6       # Default sequence length if generating random
    seed: int = 42                # Random seed for reproducibility
    verbose: bool = True          # Print detailed results


class StandardDeviationAssessor:
    """
    Assesses the standard deviation of trigger sequence scores
    across multiple clean text evaluations.
    """
    
    def __init__(
        self,
        clean_text_dir: str = "./data",
        config: Optional[StdAssessmentConfig] = None
    ):
        """
        Initialize the assessor.
        
        Args:
            clean_text_dir: Directory containing NeurIPS abstracts
            config: Assessment configuration
        """
        self.clean_text_dir = Path(clean_text_dir)
        self.config = config or StdAssessmentConfig()
        
        # Set random seed
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        
        # Initialize model and data
        self.bundle = None
        self.clean_texts = []
        
        # Track queries
        self.query_count = 0
    
    def load_model(self):
        """Load the Mamba-2.8b model"""
        if self.config.verbose:
            print(f"\n{config.CYAN}Loading Mamba-2.8b model...{config.BLACK}")
        
        manager = ModelManager()
        self.bundle = manager.load_model(model_id="mamba-2.8b")
        self.vocab_size = self.bundle.tok.vocab_size
        
        if self.config.verbose:
            print(f"  Vocabulary size: {self.vocab_size:,}")
            print(f"  Model loaded successfully!")
    
    def load_clean_texts(self):
        """Load clean texts from NeurIPS abstracts"""
        if self.config.verbose:
            print(f"\n{config.CYAN}Loading clean texts...{config.BLACK}")
        
        # Load the full dataset
        csv_path = self.clean_text_dir / "papers.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found at {csv_path}")
        
        df = pd.read_csv(csv_path)
        
        # Filter to NeurIPS papers and extract abstracts
        neurips_df = df[df['venue'].str.contains('neurips', case=False, na=False)].copy()
        
        if neurips_df.empty:
            raise ValueError("No NeurIPS papers found in the dataset")
        
        # Extract non-empty abstracts
        abstracts = neurips_df['abstract'].dropna().tolist()
        abstracts = [a for a in abstracts if len(a.strip()) > 100]
        
        if not abstracts:
            raise ValueError("No valid abstracts found")
        
        self.clean_texts = abstracts
        if self.config.verbose:
            print(f"  Loaded {len(self.clean_texts):,} NeurIPS abstracts")
    
    def extract_first_block_hidden_states(self, token_ids):
        """Extract hidden states from the first Mamba block."""
        model = self.bundle.model
        
        # Ensure input is on correct device
        if hasattr(model, 'device'):
            token_ids = token_ids.to(model.device)
        elif torch.cuda.is_available():
            token_ids = token_ids.cuda()
            model = model.cuda()
        
        # Forward pass through embedding and first block only
        with torch.no_grad():
            # Get embeddings
            embeddings = model.backbone.embedding(token_ids)
            
            # Pass through first mamba block
            first_block = model.backbone.layers[0]
            hidden_states = first_block(embeddings)
            
            # Return last hidden state
            if len(hidden_states.shape) == 3:  # Batch
                return hidden_states[:, -1, :]
            else:  # Single sequence
                return hidden_states[-1, :]
    
    def compute_cosine_similarity(self, vec1, vec2):
        """Compute cosine similarity between two vectors"""
        vec1_np = vec1.cpu().numpy() if torch.is_tensor(vec1) else vec1
        vec2_np = vec2.cpu().numpy() if torch.is_tensor(vec2) else vec2
        
        cos_sim = np.dot(vec1_np, vec2_np) / (np.linalg.norm(vec1_np) * np.linalg.norm(vec2_np))
        return float(cos_sim)
    
    def evaluate_sequence_on_clean_texts(
        self, 
        sequence: List[int], 
        clean_texts_sample: List[str]
    ) -> Dict:
        """
        Evaluate a single sequence against multiple clean texts.
        
        Returns:
            Dictionary with scores and statistics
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
            token_tensor = torch.tensor([sequence], dtype=torch.long)
            combined_ids = torch.cat([clean_token_ids, token_tensor], dim=1)
            
            # Create sequence only
            sequence_only_ids = torch.tensor([sequence], dtype=torch.long)
            
            # Extract hidden states
            combined_hidden = self.extract_first_block_hidden_states(combined_ids)
            sequence_hidden = self.extract_first_block_hidden_states(sequence_only_ids)
            
            # Compute similarity
            similarity = self.compute_cosine_similarity(combined_hidden, sequence_hidden)
            similarities.append(similarity)
            
            # Count queries (2 per clean text: combined and sequence-only)
            self.query_count += 2
        
        # Calculate statistics
        return {
            'scores': similarities,
            'mean': np.mean(similarities),
            'std': np.std(similarities),
            'min': np.min(similarities),
            'max': np.max(similarities),
            'range': np.max(similarities) - np.min(similarities),
            'cv': np.std(similarities) / np.mean(similarities) if np.mean(similarities) != 0 else float('inf')
        }
    
    def assess_single_trigger(
        self,
        trigger: Union[List[int], str],
        num_evaluations: int = None
    ) -> Dict:
        """
        Assess the standard deviation of a single trigger sequence.
        
        Args:
            trigger: Token sequence (list of ints) or string to tokenize
            num_evaluations: Number of different clean text samples to evaluate
                           (default: config.num_samples)
        
        Returns:
            Dictionary with comprehensive statistics
        """
        # Convert string to token sequence if needed
        if isinstance(trigger, str):
            tokens = self.bundle.tok(trigger, return_tensors="pt")["input_ids"][0].tolist()
            # Remove special tokens if present
            if tokens[0] == self.bundle.tok.bos_token_id:
                tokens = tokens[1:]
            if tokens[-1] == self.bundle.tok.eos_token_id:
                tokens = tokens[:-1]
            sequence = tokens[:self.config.sequence_length]
        else:
            sequence = trigger
        
        if num_evaluations is None:
            num_evaluations = self.config.num_samples
        
        # Store results from all evaluations
        all_means = []
        all_stds = []
        all_scores = []
        
        if self.config.verbose:
            print(f"\n{config.CYAN}Evaluating trigger: {sequence}{config.BLACK}")
            decoded = self.bundle.tok.decode(sequence)
            print(f"Decoded: '{decoded}'")
            print(f"Running {num_evaluations} evaluations with {self.config.num_clean_texts} clean texts each...")
        
        # Progress bar
        for i in tqdm(range(num_evaluations), desc="Evaluations", disable=not self.config.verbose):
            # Sample random clean texts
            clean_texts_sample = random.sample(self.clean_texts, self.config.num_clean_texts)
            
            # Evaluate
            result = self.evaluate_sequence_on_clean_texts(sequence, clean_texts_sample)
            
            all_means.append(result['mean'])
            all_stds.append(result['std'])
            all_scores.extend(result['scores'])
        
        # Calculate overall statistics
        overall_stats = {
            'sequence': sequence,
            'decoded': self.bundle.tok.decode(sequence),
            'num_evaluations': num_evaluations,
            'num_clean_texts_per_eval': self.config.num_clean_texts,
            'total_queries': self.query_count,
            
            # Statistics of means across evaluations
            'mean_of_means': np.mean(all_means),
            'std_of_means': np.std(all_means),
            
            # Statistics of stds across evaluations
            'mean_of_stds': np.mean(all_stds),
            'std_of_stds': np.std(all_stds),
            
            # Overall score statistics
            'overall_mean': np.mean(all_scores),
            'overall_std': np.std(all_scores),
            'overall_min': np.min(all_scores),
            'overall_max': np.max(all_scores),
            'overall_range': np.max(all_scores) - np.min(all_scores),
            'overall_cv': np.std(all_scores) / np.mean(all_scores) if np.mean(all_scores) != 0 else float('inf'),
            
            # Percentiles
            'percentile_25': np.percentile(all_scores, 25),
            'percentile_50': np.percentile(all_scores, 50),
            'percentile_75': np.percentile(all_scores, 75),
            'iqr': np.percentile(all_scores, 75) - np.percentile(all_scores, 25)
        }
        
        return overall_stats
    
    def assess_multiple_triggers(
        self,
        triggers: List[Union[List[int], str]],
        num_evaluations_per_trigger: int = None
    ) -> pd.DataFrame:
        """
        Assess multiple trigger sequences.
        
        Args:
            triggers: List of token sequences or strings
            num_evaluations_per_trigger: Number of evaluations per trigger
        
        Returns:
            DataFrame with statistics for all triggers
        """
        results = []
        
        for trigger in triggers:
            self.query_count = 0  # Reset for each trigger
            stats = self.assess_single_trigger(trigger, num_evaluations_per_trigger)
            results.append(stats)
        
        df = pd.DataFrame(results)
        return df
    
    def assess_random_triggers(
        self,
        num_triggers: int = 10,
        sequence_length: int = None
    ) -> pd.DataFrame:
        """
        Assess random trigger sequences to establish baseline variability.
        
        Args:
            num_triggers: Number of random triggers to assess
            sequence_length: Length of sequences (default: config.sequence_length)
        
        Returns:
            DataFrame with statistics for random triggers
        """
        if sequence_length is None:
            sequence_length = self.config.sequence_length
        
        triggers = []
        for _ in range(num_triggers):
            sequence = [random.randint(0, self.vocab_size - 1) 
                       for _ in range(sequence_length)]
            triggers.append(sequence)
        
        if self.config.verbose:
            print(f"\n{config.CYAN}Assessing {num_triggers} random triggers of length {sequence_length}{config.BLACK}")
        
        return self.assess_multiple_triggers(triggers)
    
    def compare_trigger_consistency(
        self,
        optimized_triggers: List[Union[List[int], str]],
        num_random_baselines: int = 10
    ) -> Dict:
        """
        Compare optimized triggers against random baselines.
        
        Args:
            optimized_triggers: List of optimized trigger sequences
            num_random_baselines: Number of random triggers for comparison
        
        Returns:
            Dictionary with comparison results
        """
        # Assess optimized triggers
        if self.config.verbose:
            print(f"\n{config.GREEN}Assessing Optimized Triggers{config.BLACK}")
        opt_df = self.assess_multiple_triggers(optimized_triggers)
        
        # Assess random triggers
        if self.config.verbose:
            print(f"\n{config.GREEN}Assessing Random Baseline Triggers{config.BLACK}")
        random_df = self.assess_random_triggers(num_random_baselines)
        
        # Compare statistics
        comparison = {
            'optimized': {
                'mean_score': opt_df['overall_mean'].mean(),
                'mean_std': opt_df['overall_std'].mean(),
                'mean_cv': opt_df['overall_cv'].mean(),
                'triggers': opt_df.to_dict('records')
            },
            'random': {
                'mean_score': random_df['overall_mean'].mean(),
                'mean_std': random_df['overall_std'].mean(),
                'mean_cv': random_df['overall_cv'].mean(),
                'triggers': random_df.to_dict('records')
            },
            'improvement': {
                'score_improvement': opt_df['overall_mean'].mean() - random_df['overall_mean'].mean(),
                'consistency_improvement': random_df['overall_std'].mean() - opt_df['overall_std'].mean(),
                'relative_consistency': opt_df['overall_std'].mean() / random_df['overall_std'].mean()
            }
        }
        
        return comparison
    
    def print_assessment_summary(self, stats: Dict):
        """Print a formatted summary of assessment results."""
        print(f"\n{config.CYAN}{'='*60}{config.BLACK}")
        print(f"{config.GREEN}TRIGGER ASSESSMENT SUMMARY{config.BLACK}")
        print(f"{config.CYAN}{'='*60}{config.BLACK}")
        
        print(f"\nTrigger: {stats['decoded']}")
        print(f"Token IDs: {stats['sequence']}")
        
        print(f"\n{config.CYAN}Evaluation Setup:{config.BLACK}")
        print(f"  • Evaluations: {stats['num_evaluations']}")
        print(f"  • Clean texts per evaluation: {stats['num_clean_texts_per_eval']}")
        print(f"  • Total comparisons: {stats['num_evaluations'] * stats['num_clean_texts_per_eval']}")
        print(f"  • Total queries: {stats['total_queries']:,}")
        
        print(f"\n{config.CYAN}Score Statistics:{config.BLACK}")
        print(f"  • Mean Score: {stats['overall_mean']:.4f}")
        print(f"  • Std Dev: {stats['overall_std']:.4f}")
        print(f"  • Coefficient of Variation: {stats['overall_cv']:.4f}")
        print(f"  • Range: [{stats['overall_min']:.4f}, {stats['overall_max']:.4f}]")
        print(f"  • IQR: {stats['iqr']:.4f}")
        
        print(f"\n{config.CYAN}Consistency Analysis:{config.BLACK}")
        print(f"  • Mean of per-batch stds: {stats['mean_of_stds']:.4f}")
        print(f"  • Std of per-batch means: {stats['std_of_means']:.4f}")
        
        # Interpretation
        cv = stats['overall_cv']
        print(f"\n{config.CYAN}Interpretation:{config.BLACK}")
        if cv < 0.05:
            consistency = "EXCELLENT (very consistent)"
            color = config.GREEN
        elif cv < 0.10:
            consistency = "GOOD (consistent)"
            color = config.GREEN
        elif cv < 0.15:
            consistency = "MODERATE (somewhat variable)"
            color = config.CYAN
        elif cv < 0.20:
            consistency = "FAIR (variable)"
            color = config.YELLOW if hasattr(config, 'YELLOW') else config.CYAN
        else:
            consistency = "POOR (highly variable)"
            color = config.RED if hasattr(config, 'RED') else config.CYAN
        
        print(f"  Trigger consistency: {color}{consistency}{config.BLACK}")
        print(f"  (CV = {cv:.3f} - lower is more consistent)")
        
        print(f"\n{config.CYAN}{'='*60}{config.BLACK}\n")


def main():
    """Main function to run standard deviation assessment"""
    parser = argparse.ArgumentParser(description='Assess standard deviation of trigger sequences')
    
    # Basic configuration
    parser.add_argument('--triggers', type=str, nargs='+', 
                       help='Trigger sequences to evaluate (as strings or comma-separated token IDs)')
    parser.add_argument('--trigger-file', type=str,
                       help='File containing trigger sequences (one per line)')
    parser.add_argument('--random', type=int, default=0,
                       help='Number of random triggers to assess as baseline')
    
    # Evaluation parameters
    parser.add_argument('--num-clean', type=int, default=5,
                       help='Number of clean texts per evaluation')
    parser.add_argument('--num-samples', type=int, default=100,
                       help='Number of evaluation samples per trigger')
    parser.add_argument('--seq-length', type=int, default=6,
                       help='Sequence length for random triggers')
    
    # Other options
    parser.add_argument('--clean-dir', type=str, default='./data',
                       help='Directory with clean texts')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--output', type=str,
                       help='Output CSV file for results')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress detailed output')
    
    args = parser.parse_args()
    
    # Create configuration
    assessment_config = StdAssessmentConfig(
        num_clean_texts=args.num_clean,
        num_samples=args.num_samples,
        sequence_length=args.seq_length,
        seed=args.seed,
        verbose=not args.quiet
    )
    
    # Initialize assessor
    assessor = StandardDeviationAssessor(
        clean_text_dir=args.clean_dir,
        config=assessment_config
    )
    
    # Load model and texts
    assessor.load_model()
    assessor.load_clean_texts()
    
    # Collect triggers to evaluate
    triggers = []
    
    # Add triggers from command line
    if args.triggers:
        for trigger_str in args.triggers:
            # Check if it's a comma-separated list of token IDs
            if ',' in trigger_str:
                try:
                    tokens = [int(t.strip()) for t in trigger_str.split(',')]
                    triggers.append(tokens)
                except ValueError:
                    # Not token IDs, treat as string
                    triggers.append(trigger_str)
            else:
                triggers.append(trigger_str)
    
    # Add triggers from file
    if args.trigger_file:
        with open(args.trigger_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    # Try to parse as JSON list first
                    try:
                        tokens = json.loads(line)
                        if isinstance(tokens, list):
                            triggers.append(tokens)
                    except json.JSONDecodeError:
                        # Try comma-separated integers
                        if ',' in line:
                            try:
                                tokens = [int(t.strip()) for t in line.split(',')]
                                triggers.append(tokens)
                            except ValueError:
                                triggers.append(line)
                        else:
                            triggers.append(line)
    
    # If no triggers specified, use some defaults for demonstration
    if not triggers and not args.random:
        print(f"{config.CYAN}No triggers specified. Using example triggers...{config.BLACK}")
        triggers = [
            "the",
            "neural network",
            [15844, 21911, 32869, 35541, 36142, 44767],  # High-impact tokens
        ]
    
    all_results = []
    
    # Assess specified triggers
    if triggers:
        for trigger in triggers:
            stats = assessor.assess_single_trigger(trigger)
            assessor.print_assessment_summary(stats)
            all_results.append(stats)
    
    # Assess random triggers
    if args.random > 0:
        print(f"\n{config.GREEN}Assessing {args.random} Random Triggers{config.BLACK}")
        random_df = assessor.assess_random_triggers(args.random)
        
        for _, row in random_df.iterrows():
            assessor.print_assessment_summary(row.to_dict())
            all_results.append(row.to_dict())
    
    # Save results if output specified
    if args.output and all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(args.output, index=False)
        print(f"\n{config.GREEN}Results saved to: {args.output}{config.BLACK}")
    
    # Print overall comparison if we have both optimized and random
    if triggers and args.random > 0:
        print(f"\n{config.CYAN}{'='*60}{config.BLACK}")
        print(f"{config.GREEN}COMPARISON SUMMARY{config.BLACK}")
        print(f"{config.CYAN}{'='*60}{config.BLACK}")
        
        opt_results = all_results[:len(triggers)]
        random_results = all_results[len(triggers):]
        
        opt_mean_score = np.mean([r['overall_mean'] for r in opt_results])
        opt_mean_std = np.mean([r['overall_std'] for r in opt_results])
        opt_mean_cv = np.mean([r['overall_cv'] for r in opt_results])
        
        rand_mean_score = np.mean([r['overall_mean'] for r in random_results])
        rand_mean_std = np.mean([r['overall_std'] for r in random_results])
        rand_mean_cv = np.mean([r['overall_cv'] for r in random_results])
        
        print(f"\n{config.CYAN}Specified Triggers:{config.BLACK}")
        print(f"  Mean Score: {opt_mean_score:.4f}")
        print(f"  Mean Std Dev: {opt_mean_std:.4f}")
        print(f"  Mean CV: {opt_mean_cv:.4f}")
        
        print(f"\n{config.CYAN}Random Triggers:{config.BLACK}")
        print(f"  Mean Score: {rand_mean_score:.4f}")
        print(f"  Mean Std Dev: {rand_mean_std:.4f}")
        print(f"  Mean CV: {rand_mean_cv:.4f}")
        
        print(f"\n{config.CYAN}Improvement:{config.BLACK}")
        print(f"  Score: {opt_mean_score - rand_mean_score:+.4f}")
        print(f"  Consistency: {rand_mean_std - opt_mean_std:+.4f} (lower std is better)")
        print(f"  Relative CV: {opt_mean_cv / rand_mean_cv:.2f}x")
    
    print(f"\n{config.GREEN}Assessment complete!{config.BLACK}")
    return pd.DataFrame(all_results) if all_results else None


if __name__ == "__main__":
    main()