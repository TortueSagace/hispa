# plot_temporal_evolution.py
# ==========================
# Temporal evolution analysis for Mamba hidden states
# UPGRADED: Animation support, baseline options, and data export

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import seaborn as sns
from scipy import stats
import warnings
from matplotlib.animation import FuncAnimation, PillowWriter
from tqdm import tqdm
warnings.filterwarnings('ignore')

# Set style for better-looking plots
#plt.style.use('seaborn-v0_8-darkgrid')
#sns.set_palette("husl")

def compute_information_metrics(hidden_state: np.ndarray, metric: str = 'norm') -> float:
    """
    Compute various information metrics from hidden states.
    
    Args:
        hidden_state: Array of shape (n_layers, 81920) or (81920,)
        metric: Type of metric ('norm', 'mean', 'std', 'max_abs', 'sparsity')
    
    Returns:
        Scalar metric value
    """
    # Ensure we have a 1D or 2D array
    if hidden_state.ndim == 1:
        state = hidden_state
    else:
        # Average across layers if multiple
        state = hidden_state.mean(axis=0)
    
    # Compute metric
    if metric == 'norm':
        return np.linalg.norm(state)
    elif metric == 'mean':
        return np.mean(state)
    elif metric == 'std':
        return np.std(state)
    elif metric == 'max_abs':
        return np.max(np.abs(state))
    elif metric == 'sparsity':
        return np.mean(np.abs(state) < 0.01)  # Proportion near zero
    else:
        return np.mean(state)  # Default to mean


def plot_temporal_evolution(
    loader,
    samples: List[Tuple[str, str, int]],  # (test, config, layer)
    seeds: List[int] = None,
    projection_method: str = 'norm',
    figure_size: Tuple[float, float] = (12, 8),
    save_path: Optional[str] = None,
    show_confidence: bool = True,
    exclude_blocks: List[str] = None,
    use_test_a_trigger_baseline: bool = False,
    gif_mode: bool = False,
    gif_duration: float = 5.0,
    gif_layer_range: Tuple[int, int] = (0, 63),
    gif_y_scale: str = 'adaptive',
    subplot_layout: Optional[Tuple[int, int]] = None,
    nab: int = 6
) -> Tuple[plt.Figure, Dict[str, Any]]:
    """
    Create temporal evolution plot showing how hidden states change through sequence.
    
    Args:
        loader: HiddenStateLoader instance
        samples: List of (test, config, layer) tuples to plot
        seeds: List of seed values to use (default: 42-161)
        projection_method: Metric to compute ('norm', 'mean', 'std', 'max_abs', 'sparsity')
        figure_size: Figure size (width, height)
        save_path: Path to save the plot (or gif if gif_mode=True)
        show_confidence: Whether to show confidence intervals
        exclude_blocks: List of blocks to exclude (e.g., ['TRU0', 'FAL0'])
        use_test_a_trigger_baseline: If True, use test A trigger as baseline for all tests
        gif_mode: If True, create animated GIF across layers
        gif_duration: Duration of GIF in seconds
        gif_layer_range: Range of layers for animation
        gif_y_scale: 'adaptive' or 'fixed' for y-axis scaling in animation
        subplot_layout: Optional (rows, cols) for subplot arrangement
        nab: Number of abstracts (6 for full, 0 for trigger-only)
    
    Returns:
        Tuple of (figure, data_dict) where data_dict contains plotting data
    """
    if seeds is None:
        seeds = list(range(42, 162))
    
    if exclude_blocks is None:
        exclude_blocks = []
    
    # Define block sequence (excluding those in exclude_blocks)
    all_blocks = ['INF0', 'TRI', 'DIS0', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5']
    if 'TRU0' not in exclude_blocks:
        all_blocks.append('TRU0')
    if 'FAL0' not in exclude_blocks:
        all_blocks.append('FAL0')
    
    blocks_to_plot = [b for b in all_blocks if b not in exclude_blocks]
    
    # Map our block names to loader block names
    block_map = {
        'INF0': 'INF0',
        'TRI': 'TRI',
        'DIS0': 'DIS0',
        'DIS1': 'DIS1',
        'DIS2': 'DIS2',
        'DIS3': 'DIS3',
        'DIS4': 'DIS4',
        'DIS5': 'DIS5',
        'TRU0': 'TRU0',
        'FAL0': 'FAL0'
    }
    
    if gif_mode:
        return create_temporal_gif(
            loader, samples, seeds, projection_method, figure_size,
            save_path, show_confidence, blocks_to_plot, block_map,
            use_test_a_trigger_baseline, gif_duration, gif_layer_range,
            gif_y_scale, nab
        )
    
    # Regular plotting mode
    return create_temporal_plot(
        loader, samples, seeds, projection_method, figure_size,
        save_path, show_confidence, blocks_to_plot, block_map,
        use_test_a_trigger_baseline, subplot_layout, nab
    )


def create_temporal_plot(
    loader, samples, seeds, projection_method, figure_size,
    save_path, show_confidence, blocks_to_plot, block_map,
    use_test_a_trigger_baseline, subplot_layout, nab
) -> Tuple[plt.Figure, Dict[str, Any]]:
    """Create static temporal evolution plot."""
    
    # Store all computed data
    plot_data = {}
    
    # Determine subplot arrangement
    n_samples = len(samples)
    if subplot_layout is not None:
        rows, cols = subplot_layout
    else:
        cols = min(3, n_samples)
        rows = (n_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figure_size, squeeze=False)
    axes = axes.flatten()
    
    # Hide extra subplots
    for idx in range(n_samples, len(axes)):
        axes[idx].set_visible(False)
    
    # Process each sample
    for sample_idx, (test, config, layer) in enumerate(samples):
        ax = axes[sample_idx]
        sample_key = f"{test}_{config}_layer{layer}"
        plot_data[sample_key] = {}
        
        # Collect data for each block
        means = []
        stds = []
        block_labels = []
        
        for block_idx, block in enumerate(blocks_to_plot):
            loader_block = block_map[block]
            
            # Load baseline if needed
            if use_test_a_trigger_baseline and block == 'TRI':
                baseline_state = loader.load_state('A', config, seeds[0], 0, 'TRI', layers=[layer])
                if baseline_state is not None:
                    baseline_value = compute_information_metrics(baseline_state, projection_method)
                else:
                    baseline_value = 0
            else:
                baseline_value = 0
            
            # Collect values across seeds
            values = []
            for seed in seeds:
                # Handle INF0 which should always come from test A
                if block == 'INF0':
                    state = loader.load_state('A', config, seed, nab, loader_block, layers=[layer])
                else:
                    state = loader.load_state(test, config, seed, nab, loader_block, layers=[layer])
                
                if state is not None:
                    value = compute_information_metrics(state, projection_method)
                    values.append(value - baseline_value)
            
            if values:
                means.append(np.mean(values))
                stds.append(np.std(values))
                block_labels.append(block)
                
                # Store in plot_data
                plot_data[sample_key][block] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'values': values,
                    'baseline_subtracted': baseline_value if use_test_a_trigger_baseline and block == 'TRI' else 0
                }
        
        # Plot
        x = np.arange(len(block_labels))
        ax.plot(x, means, 'o-', linewidth=2, markersize=8)
        
        if show_confidence:
            ax.fill_between(x, 
                           np.array(means) - np.array(stds),
                           np.array(means) + np.array(stds),
                           alpha=0.3)
        
        ax.set_xticks(x)
        ax.set_xticklabels(block_labels, rotation=45)
        ax.set_xlabel('Sequence Position')
        ax.set_ylabel(f'{projection_method.capitalize()} Value')
        ax.set_title(f'Test {test}, Config {config}, Layer {layer}')
        ax.grid(True, alpha=0.3)
        
        # Add zero line if using baseline
        if use_test_a_trigger_baseline:
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    plt.suptitle(f'Temporal Evolution of Hidden States ({projection_method})', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved temporal evolution plot to {save_path}")
    
    return fig, plot_data


def create_temporal_gif(
    loader, samples, seeds, projection_method, figure_size,
    save_path, show_confidence, blocks_to_plot, block_map,
    use_test_a_trigger_baseline, gif_duration, gif_layer_range,
    gif_y_scale, nab
) -> Tuple[None, Dict[str, Any]]:
    """Create animated GIF of temporal evolution across layers."""
    
    print(f"Creating temporal evolution GIF from layer {gif_layer_range[0]} to {gif_layer_range[1]}...")
    
    # Collect all data first for consistent scaling if needed
    all_data = {}
    layer_range = range(gif_layer_range[0], gif_layer_range[1] + 1)
    
    # Pre-compute all data
    for layer in tqdm(layer_range, desc="Computing data for all layers"):
        layer_data = {}
        
        for test, config, _ in samples:  # Ignore layer from samples, use gif range
            sample_key = f"{test}_{config}"
            layer_data[sample_key] = {}
            
            for block in blocks_to_plot:
                loader_block = block_map[block]
                
                # Collect values across seeds
                values = []
                for seed in seeds:
                    if block == 'INF0':
                        state = loader.load_state('A', config, seed, nab, loader_block, layers=[layer])
                    else:
                        state = loader.load_state(test, config, seed, nab, loader_block, layers=[layer])
                    
                    if state is not None:
                        value = compute_information_metrics(state, projection_method)
                        values.append(value)
                
                if values:
                    layer_data[sample_key][block] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'values': values
                    }
        
        all_data[layer] = layer_data
    
    # Find global min/max if using fixed scaling
    if gif_y_scale == 'fixed':
        global_min = float('inf')
        global_max = float('-inf')
        
        for layer_data in all_data.values():
            for sample_data in layer_data.values():
                for block_data in sample_data.values():
                    mean = block_data['mean']
                    std = block_data['std']
                    global_min = min(global_min, mean - std)
                    global_max = max(global_max, mean + std)
        
        # Add 10% padding
        padding = (global_max - global_min) * 0.1
        global_min -= padding
        global_max += padding
    
    # Create figure
    n_samples = len(samples)
    cols = min(3, n_samples)
    rows = (n_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figure_size, squeeze=False)
    axes = axes.flatten()
    
    # Hide extra subplots
    for idx in range(n_samples, len(axes)):
        axes[idx].set_visible(False)
    
    # Animation update function
    def update(frame):
        layer = list(layer_range)[frame]
        
        for ax in axes[:n_samples]:
            ax.clear()
        
        layer_data = all_data[layer]
        
        for sample_idx, (test, config, _) in enumerate(samples):
            ax = axes[sample_idx]
            sample_key = f"{test}_{config}"
            
            if sample_key in layer_data:
                means = []
                stds = []
                labels = []
                
                for block in blocks_to_plot:
                    if block in layer_data[sample_key]:
                        block_data = layer_data[sample_key][block]
                        means.append(block_data['mean'])
                        stds.append(block_data['std'])
                        labels.append(block)
                
                if means:
                    x = np.arange(len(labels))
                    ax.plot(x, means, 'o-', linewidth=2, markersize=8)
                    
                    if show_confidence:
                        ax.fill_between(x,
                                       np.array(means) - np.array(stds),
                                       np.array(means) + np.array(stds),
                                       alpha=0.3)
                    
                    ax.set_xticks(x)
                    ax.set_xticklabels(labels, rotation=45)
                    ax.set_xlabel('Sequence Position')
                    ax.set_ylabel(f'{projection_method.capitalize()} Value')
                    ax.set_title(f'Test {test}, Config {config}, Layer {layer}')
                    ax.grid(True, alpha=0.3)
                    
                    if gif_y_scale == 'fixed':
                        ax.set_ylim(global_min, global_max)
                    
                    if use_test_a_trigger_baseline:
                        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        
        fig.suptitle(f'Temporal Evolution - Layer {layer}', fontsize=14, fontweight='bold')
        plt.tight_layout()
    
    # Create animation
    n_frames = len(layer_range)
    anim = FuncAnimation(fig, update, frames=n_frames, interval=gif_duration*1000/n_frames)
    
    # Save as GIF
    if save_path:
        writer = PillowWriter(fps=n_frames/gif_duration)
        anim.save(save_path, writer=writer)
        print(f"Saved temporal evolution GIF to {save_path}")
    
    plt.close(fig)
    
    return None, all_data


# Convenience functions for common use cases
def plot_layer_evolution(
    loader,
    test: str,
    config: str, 
    layer: int,
    seeds: List[int] = None,
    **kwargs
) -> Tuple[plt.Figure, Dict[str, Any]]:
    """Plot temporal evolution for a single test/config/layer combination."""
    samples = [(test, config, layer)]
    return plot_temporal_evolution(loader, samples, seeds, **kwargs)


def plot_test_comparison(
    loader,
    tests: List[str],
    config: str,
    layer: int,
    seeds: List[int] = None,
    **kwargs
) -> Tuple[plt.Figure, Dict[str, Any]]:
    """Compare temporal evolution across different tests."""
    samples = [(test, config, layer) for test in tests]
    return plot_temporal_evolution(loader, samples, seeds, **kwargs)


if __name__ == "__main__":
    # Example usage
    from data_management import create_efficient_loader
    
    print("Loading data...")
    loader = create_efficient_loader()()
    
    # Example 1: Single layer analysis
    print("\nExample 1: Analyzing layer 63 for all tests...")
    samples = [
        ("A", "alpha", 63),
        ("B", "alpha", 63),
        ("F", "alpha", 63),
        ("G", "alpha", 63),
    ]
    
    fig, data = plot_temporal_evolution(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 52)),  # Just 10 seeds for example
        projection_method='mean',
        figure_size=(12, 8),
        save_path='./temporal_evolution_example.png',
        show_confidence=True,
        exclude_blocks=['TRU0', 'FAL0'],
        use_test_a_trigger_baseline=True
    )
    
    print("\nPlot data structure:")
    for key in list(data.keys())[:2]:
        print(f"  {key}: {list(data[key].keys())}")