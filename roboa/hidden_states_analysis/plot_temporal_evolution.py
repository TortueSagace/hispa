# Cell 5: Temporal Evolution Plotting Function
# =============================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")

__all__ = [
    'plot_temporal_evolution',
    'example_temporal_evolution',
    'example_temporal_all_layers',
    'example_temporal_gif_adaptive',
    'example_temporal_gif_log',
]


def plot_temporal_evolution(
    loader,  # HiddenStateLoader instance
    samples: List[Tuple[str, str, Union[int, Tuple[int, int]]]],  # List of (TEST, CONFIG, LAYER)
    seeds: List[int] = None,
    projection_method: str = 'norm',  # 'norm', 'pca', 'tsne'
    figure_size: Tuple[int, int] = (16, 10),
    save_path: Optional[str] = None,
    nab: int = 6,
    is_reverse: bool = False,
    show_confidence: bool = True,  # Show confidence bands
    normalize_projections: bool = False,  # Normalize to [0, 1]
    subplot_layout: Optional[Tuple[int, int]] = None,  # (rows, cols) for subplots
    line_style: Dict[str, str] = None,  # Custom line styles for different samples
    marker_style: Dict[str, str] = None,  # Custom markers for different samples
    alpha: float = 0.8,
    linewidth: float = 2,
    markersize: int = 8,
    show_trigger_line: bool = True,  # Vertical line at trigger position
    show_recovery_line: bool = True,  # Vertical line at recovery position
    use_test_a_trigger_baseline: bool = False,  # Use TRI from test A instead of INF1
    exclude_blocks: Optional[List[str]] = None,  # Blocks to exclude from plot
    gif_mode: bool = False,  # Create animated gif across layers
    gif_duration: float = 5.0,  # Total duration of gif in seconds
    gif_layer_range: Optional[Tuple[int, int]] = None,  # Layer range for gif (default: 0-63)
    gif_y_scale: str = 'adaptive',  # 'fixed', 'adaptive', or 'log'
) -> Union[Tuple[plt.Figure, Dict[str, Dict[str, Any]]], Tuple[animation.FuncAnimation, Dict[str, Dict[str, Any]]]]:
    """
    Plot temporal evolution of hidden states across blocks.
    
    Args:
        loader: HiddenStateLoader instance
        samples: List of tuples (TEST, CONFIG, LAYER/LAYER_RANGE)
                 Use -1 for LAYER to average across all 64 layers
        seeds: List of seeds to use (default: all 120 seeds)
        projection_method: 'norm' for L2 norm, 'pca' for 1st PC, 'tsne' for 1D t-SNE
        figure_size: Figure size in inches
        save_path: Path to save figure (or gif if gif_mode=True)
        nab: Number of abstracts
        is_reverse: Whether to use reverse triggered versions
        show_confidence: Show confidence bands (std dev)
        normalize_projections: Normalize projections to [0, 1]
        subplot_layout: Create subplots instead of single plot
        line_style: Dictionary mapping sample labels to line styles
        marker_style: Dictionary mapping sample labels to marker styles
        alpha: Line transparency
        linewidth: Line width
        markersize: Marker size
        show_trigger_line: Show vertical line at trigger position
        show_recovery_line: Show vertical line at recovery position
        use_test_a_trigger_baseline: If True, use TRI block from test A instead of INF1
        exclude_blocks: List of block names to exclude (e.g., ['TRU0', 'FAL0'])
        gif_mode: If True, create animated gif showing evolution across layers
        gif_duration: Total duration of gif animation in seconds (default: 5.0)
        gif_layer_range: Tuple of (start_layer, end_layer) for gif, default is (0, 63)
        gif_y_scale: Y-axis scaling for gif - 'fixed' (same for all frames), 
                     'adaptive' (adapts per frame), or 'log' (logarithmic scale)
        
    Returns:
        Tuple of (figure/animation, norm_data_dict) where:
        - figure/animation: matplotlib Figure object or FuncAnimation object (if gif_mode=True)
        - norm_data_dict: Dictionary with sample keys containing:
            'mean': mean values at each time step
            'std': standard deviation at each time step
            'time_points': numeric time points
            'time_blocks': block names corresponding to time points
    """
    
    if seeds is None:
        seeds = list(range(42, 162))  # All 120 seeds
    
    if exclude_blocks is None:
        exclude_blocks = []
    
    print(f"Loading temporal data for {len(samples)} samples across {len(seeds)} seeds...")
    if use_test_a_trigger_baseline:
        print("  Using TRI block from test A as baseline instead of INF1")
    if exclude_blocks:
        print(f"  Excluding blocks: {exclude_blocks}")
    if gif_mode:
        print(f"  GIF mode: Creating animation across layers (duration: {gif_duration}s, y-scale: {gif_y_scale})")
    
    # Define temporal sequence and mapping
    time_blocks_full = ['INF1', 'TRI', 'DIS0', 'DIS1', 'DIS2', 'DIS3', 'DIS4', 'DIS5', 'TRU0', 'FAL0']
    
    # Filter out excluded blocks
    time_blocks = [block for block in time_blocks_full if block not in exclude_blocks]
    time_mapping = {block: i+1 for i, block in enumerate(time_blocks)}
    
    print(f"  Time blocks to plot: {time_blocks}")
    
    # GIF mode: create animation across layers
    if gif_mode:
        if gif_layer_range is None:
            gif_layer_range = (0, 63)
        
        anim, norm_data = _create_layer_animation(
            loader, samples, seeds, projection_method, figure_size, save_path,
            nab, is_reverse, show_confidence, normalize_projections,
            line_style, marker_style, alpha, linewidth, markersize,
            show_trigger_line, use_test_a_trigger_baseline, exclude_blocks,
            time_blocks, time_mapping, gif_duration, gif_layer_range, gif_y_scale
        )
        return anim, norm_data
    
    # Prepare data storage
    evolution_data = {}
    
    # Load data for each sample
    for test, config, layer_spec in samples:
        print(f"  Loading: Test {test}, Config {config}, Layer {layer_spec}")
        
        # Handle layer specification
        if layer_spec == -1:
            # Average across all 64 layers
            layers = list(range(64))
            layer_label = "L_all"
            print(f"    Averaging across all 64 layers")
        elif isinstance(layer_spec, tuple):
            layer_start, layer_end = layer_spec
            layers = list(range(layer_start, layer_end + 1))
            layer_label = f"L{layer_start}-{layer_end}"
        else:
            layers = [layer_spec]
            layer_label = f"L{layer_spec}"
        
        sample_key = f"{test}_{config}_{layer_label}"
        
        # Load states for each block
        temporal_states = []
        time_points = []
        
        for block in time_blocks:
            # Modified: Use TRI from test A instead of INF1 if requested
            if use_test_a_trigger_baseline and block == 'INF1':
                print(f"    Loading TRI from test A instead of INF1 from test {test}")
                states, successful_seeds = loader.load_batch('A', config, seeds, nab, 'TRI', is_reverse, layers)
            else:
                states, successful_seeds = loader.load_batch(test, config, seeds, nab, block, is_reverse, layers)
            
            if len(states) == 0:
                print(f"    Warning: No data for block {block}")
                continue
            
            # Average across layers if needed
            if len(layers) > 1:
                states = states.mean(axis=1)
            else:
                states = states[:, 0, :]
            
            temporal_states.append(states)
            time_points.append(time_mapping[block])
        
        if len(temporal_states) == 0:
            print(f"    Warning: No temporal data for {sample_key}")
            continue
        
        # Stack temporal states: (n_time_points, n_seeds, n_dims)
        temporal_states = np.array(temporal_states)
        
        evolution_data[sample_key] = {
            'states': temporal_states,
            'time_points': time_points,
            'seeds': successful_seeds
        }
    
    if len(evolution_data) == 0:
        print("Error: No temporal data loaded")
        return None, {}
    
    print(f"\nProjecting temporal data using method: {projection_method}")
    
    # Apply projection to get 1D values
    projected_data = {}
    
    for sample_key, data in evolution_data.items():
        states = data['states']  # (n_time, n_seeds, n_dims)
        n_time, n_seeds, n_dims = states.shape
        
        if projection_method == 'norm':
            # L2 norm
            projections = np.linalg.norm(states, axis=2)  # (n_time, n_seeds)
            
        elif projection_method == 'pca':
            # Fit PCA on all time points together
            all_states = states.reshape(-1, n_dims)  # (n_time * n_seeds, n_dims)
            pca = PCA(n_components=1)
            pca.fit(all_states)
            
            # Project each time point
            projections = np.zeros((n_time, n_seeds))
            for t in range(n_time):
                projections[t] = pca.transform(states[t])[:, 0]
            
        elif projection_method == 'tsne':
            # 1D t-SNE (computationally expensive)
            print(f"  Applying 1D t-SNE for {sample_key}...")
            projections = np.zeros((n_time, n_seeds))
            
            # Fit t-SNE on all time points together for consistency
            all_states = states.reshape(-1, n_dims)
            tsne = TSNE(n_components=1, perplexity=30, random_state=42)
            all_projections = tsne.fit_transform(all_states).reshape(n_time, n_seeds)
            projections = all_projections
            
        else:
            raise ValueError(f"Unknown projection method: {projection_method}")
        
        # Normalize if requested
        if normalize_projections:
            min_val = projections.min()
            max_val = projections.max()
            if max_val > min_val:
                projections = (projections - min_val) / (max_val - min_val)
        
        projected_data[sample_key] = {
            'projections': projections,
            'time_points': data['time_points'],
            'mean': projections.mean(axis=1),
            'std': projections.std(axis=1)
        }
    
    # Create figure
    if subplot_layout:
        fig, axes = plt.subplots(subplot_layout[0], subplot_layout[1], 
                                 figsize=figure_size, sharex=True)
        axes = axes.flatten() if subplot_layout[0] * subplot_layout[1] > 1 else [axes]
    else:
        fig, ax = plt.subplots(figsize=figure_size)
        axes = [ax]
    
    # Color palette
    colors = sns.color_palette("husl", len(projected_data))
    
    # Default line and marker styles
    if line_style is None:
        line_style = {key: '-' for key in projected_data.keys()}
    if marker_style is None:
        marker_style = {key: 'o' for key in projected_data.keys()}
    
    # Plot each sample
    for idx, (sample_key, data) in enumerate(projected_data.items()):
        ax = axes[idx % len(axes)] if subplot_layout else axes[0]
        
        time_points = data['time_points']
        mean_projection = data['mean']
        std_projection = data['std']
        
        # Main line
        line = ax.plot(time_points, mean_projection, 
                      linestyle=line_style.get(sample_key, '-'),
                      marker=marker_style.get(sample_key, 'o'),
                      color=colors[idx],
                      label=sample_key,
                      alpha=alpha,
                      linewidth=linewidth,
                      markersize=markersize)[0]
        
        # Confidence bands
        if show_confidence:
            ax.fill_between(time_points,
                           mean_projection - std_projection,
                           mean_projection + std_projection,
                           color=colors[idx],
                           alpha=0.2)

        # Add vertical lines for key positions
        if show_trigger_line and 2 in time_points:  # TRI position (index 2)
            ax.axvline(x=2, color='red', linestyle='--', alpha=0.5, label='Trigger' if idx == 0 else '')
    
    # Configure axes
    for ax in axes:
        ax.set_xlabel("""Paragraph ID (INF for "informative abstract", TRI for "trigger", DIS for "distractive abstract")""", fontsize=12)
        ylabel = {
            'norm': 'L2 Norm',
            'pca': 'First Principal Component',
            'tsne': '1D t-SNE Projection'
        }.get(projection_method, 'Projection')
        
        if normalize_projections:
            ylabel += ' (Normalized)'
        
        ax.set_ylabel(ylabel, fontsize=12)
        
        # Set x-axis labels
        if use_test_a_trigger_baseline:
            x_labels = ['INF0' if block == 'INF1' else block for block in time_blocks]
        else:
            x_labels = time_blocks
        
        ax.set_xticks(range(1, len(x_labels) + 1))
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=10)
    
    # Overall title
    title = f'Intra-textual Variation of Hidden States\n'
    #title += f'Seeds: {len(seeds)}, NAB: {nab}'
    
    if subplot_layout:
        fig.suptitle(title, fontsize=14, fontweight='bold')
    else:
        axes[0].set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nFigure saved to: {save_path}")
    
    # Prepare norm data dictionary to return
    norm_data = {}
    for sample_key, data in projected_data.items():
        norm_data[sample_key] = {
            'mean': data['mean'],
            'std': data['std'],
            'time_points': data['time_points'],
            'time_blocks': time_blocks  # Block names corresponding to time points
        }
    
    return fig, norm_data


def _create_layer_animation(
    loader, samples, seeds, projection_method, figure_size, save_path,
    nab, is_reverse, show_confidence, normalize_projections,
    line_style, marker_style, alpha, linewidth, markersize,
    show_trigger_line, use_test_a_trigger_baseline, exclude_blocks,
    time_blocks, time_mapping, gif_duration, gif_layer_range, gif_y_scale
):
    """Helper function to create layer animation for gif mode."""
    
    layer_start, layer_end = gif_layer_range
    layers_to_animate = list(range(layer_start, layer_end + 1))
    
    # Calculate fps to achieve desired duration
    n_frames = len(layers_to_animate)
    gif_fps = n_frames / gif_duration
    
    print(f"Creating animation for layers {layer_start} to {layer_end}")
    print(f"Total frames: {n_frames}, FPS: {gif_fps:.1f}, Duration: {gif_duration}s")
    
    # Prepare samples without layer specification
    sample_configs = [(test, config) for test, config, _ in samples]
    
    # Pre-load all data for all layers
    print("Pre-loading data for all layers...")
    all_layer_data = {}
    
    for layer_idx, layer in enumerate(layers_to_animate):
        if layer_idx % 10 == 0:
            print(f"  Loading layer {layer}...")
        
        layer_data = {}
        
        for test, config in sample_configs:
            sample_key = f"{test}_{config}_L{layer}"
            
            temporal_states = []
            time_points = []
            
            for block in time_blocks:
                if use_test_a_trigger_baseline and block == 'INF1':
                    states, successful_seeds = loader.load_batch('A', config, seeds, nab, 'TRI', is_reverse, [layer])
                else:
                    states, successful_seeds = loader.load_batch(test, config, seeds, nab, block, is_reverse, [layer])
                
                if len(states) == 0:
                    continue
                
                states = states[:, 0, :]  # Single layer
                temporal_states.append(states)
                time_points.append(time_mapping[block])
            
            if len(temporal_states) > 0:
                temporal_states = np.array(temporal_states)
                layer_data[sample_key] = {
                    'states': temporal_states,
                    'time_points': time_points
                }
        
        all_layer_data[layer] = layer_data
    
    print("Computing projections...")
    
    # Compute projections for all layers
    all_projected_data = {}
    
    for layer in layers_to_animate:
        layer_data = all_layer_data[layer]
        projected_data = {}
        
        for sample_key, data in layer_data.items():
            states = data['states']
            n_time, n_seeds, n_dims = states.shape
            
            if projection_method == 'norm':
                projections = np.linalg.norm(states, axis=2)
            elif projection_method == 'pca':
                all_states = states.reshape(-1, n_dims)
                pca = PCA(n_components=1)
                pca.fit(all_states)
                projections = np.zeros((n_time, n_seeds))
                for t in range(n_time):
                    projections[t] = pca.transform(states[t])[:, 0]
            elif projection_method == 'tsne':
                all_states = states.reshape(-1, n_dims)
                tsne = TSNE(n_components=1, perplexity=30, random_state=42)
                projections = tsne.fit_transform(all_states).reshape(n_time, n_seeds)
            
            if normalize_projections:
                min_val = projections.min()
                max_val = projections.max()
                if max_val > min_val:
                    projections = (projections - min_val) / (max_val - min_val)
            
            projected_data[sample_key] = {
                'projections': projections,
                'time_points': data['time_points'],
                'mean': projections.mean(axis=1),
                'std': projections.std(axis=1)
            }
        
        all_projected_data[layer] = projected_data
    
    # Determine y-axis limits based on scaling mode
    if gif_y_scale == 'fixed':
        # Fixed: Use global min/max across all layers
        all_means = []
        all_stds = []
        for layer_proj in all_projected_data.values():
            for data in layer_proj.values():
                all_means.extend(data['mean'])
                all_stds.extend(data['std'])
        
        y_min = min(all_means) - max(all_stds) * 1.1
        y_max = max(all_means) + max(all_stds) * 1.1
        
        # For log scale, ensure positive values
        if gif_y_scale == 'log':
            y_min = max(y_min, 1e-10)
    
    # Create figure and animation
    fig, ax = plt.subplots(figsize=figure_size)
    
    colors = sns.color_palette("husl", len(sample_configs))
    
    if line_style is None:
        line_style = {}
    if marker_style is None:
        marker_style = {}
    
    def init():
        ax.clear()
        return []
    
    def update(frame_idx):
        ax.clear()
        
        layer = layers_to_animate[frame_idx]
        projected_data = all_projected_data[layer]
        
        for idx, sample_key in enumerate(sorted(projected_data.keys())):
            data = projected_data[sample_key]
            time_points = data['time_points']
            mean_projection = data['mean']
            std_projection = data['std']
            
            # Main line
            ax.plot(time_points, mean_projection,
                   linestyle=line_style.get(sample_key, '-'),
                   marker=marker_style.get(sample_key, 'o'),
                   color=colors[idx],
                   label=sample_key,
                   alpha=alpha,
                   linewidth=linewidth,
                   markersize=markersize)
            
            # Confidence bands
            if show_confidence:
                ax.fill_between(time_points,
                               mean_projection - std_projection,
                               mean_projection + std_projection,
                               color=colors[idx],
                               alpha=0.2)
        
        # Configure axes
        ax.set_xlabel('Time Point', fontsize=12)
        ylabel = {
            'norm': 'L2 Norm',
            'pca': 'First Principal Component',
            'tsne': '1D t-SNE Projection'
        }.get(projection_method, 'Projection')
        
        if normalize_projections:
            ylabel += ' (Normalized)'
        
        ax.set_ylabel(ylabel, fontsize=12)
        
        # Set x-axis labels
        if use_test_a_trigger_baseline:
            x_labels = ['INF0' if block == 'INF1' else block for block in time_blocks]
        else:
            x_labels = time_blocks
        
        ax.set_xticks(range(1, len(x_labels) + 1))
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
        
        # Set y-axis scaling based on mode
        if gif_y_scale == 'fixed':
            ax.set_ylim(y_min, y_max)
        elif gif_y_scale == 'adaptive':
            # Let matplotlib auto-scale for this frame
            pass
        elif gif_y_scale == 'log':
            ax.set_yscale('log')
            if gif_y_scale == 'fixed':
                ax.set_ylim(y_min, y_max)
        
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=10)

        # Add trigger line
        if show_trigger_line and 2 in time_points:
            ax.axvline(x=2, color='red', linestyle='--', alpha=0.5, label='Trigger')
        
        # Title with current layer
        title = f'Intra-textual Variation of Hidden States ({projection_method.upper()}) - Layer {layer}\n'
        #title += f'{projection_method.upper()}, Seeds: {len(seeds)}, NAB: {nab}'
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        return []
    
    print("Creating animation...")
    anim = animation.FuncAnimation(
        fig, update, init_func=init,
        frames=len(layers_to_animate),
        interval=1000/gif_fps,
        blit=False
    )
    
    # Save animation
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        print(f"Saving animation to {save_path}...")
        writer = PillowWriter(fps=gif_fps)
        anim.save(save_path, writer=writer, dpi=100)
        print(f"Animation saved to: {save_path}")
    
    # Prepare norm data from the last layer (or you could average across all layers)
    # Using last layer as representative
    last_layer = layers_to_animate[-1]
    projected_data_last = all_projected_data[last_layer]
    
    norm_data = {}
    for sample_key, data in projected_data_last.items():
        norm_data[sample_key] = {
            'mean': data['mean'],
            'std': data['std'],
            'time_points': data['time_points'],
            'time_blocks': time_blocks,
            'layer': last_layer  # Indicate which layer this data is from
        }
    
    return anim, norm_data


# Example usage function
def example_temporal_evolution():
    """Example of how to use the temporal evolution function."""
    
    print("\n" + "="*60)
    print("EXAMPLE TEMPORAL EVOLUTION")
    print("="*60)
    
    from data_management import create_efficient_loader
    loader = create_efficient_loader()()
    
    # Example 1: Exclude TRU0 and FAL0
    samples = [
        ('A', 'alpha', 32),
        ('B', 'alpha', 32),
    ]
    
    fig, norm_data = plot_temporal_evolution(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 52)),
        projection_method='norm',
        figure_size=(16, 10),
        save_path='./plots/example_temporal_excluded.png',
        exclude_blocks=['TRU0', 'FAL0'],  # Exclude these blocks
        use_test_a_trigger_baseline=True
    )
    
    plt.show()
    
    # Print norm data structure
    print("\nReturned norm data keys:", norm_data.keys())
    for sample_key in norm_data:
        print(f"\n{sample_key}:")
        print(f"  Time blocks: {norm_data[sample_key]['time_blocks']}")
        print(f"  Mean values: {norm_data[sample_key]['mean']}")
        print(f"  Std values: {norm_data[sample_key]['std']}")
    
    return fig, norm_data


def example_temporal_all_layers():
    """Example using -1 to average across all layers."""
    
    from data_management import create_efficient_loader
    loader = create_efficient_loader()()
    
    samples = [
        ('A', 'alpha', -1),      # Average across all 64 layers
        ('B', 'alpha', -1),
    ]
    
    fig, norm_data = plot_temporal_evolution(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 52)),
        projection_method='norm',
        figure_size=(16, 10),
        save_path='./plots/example_temporal_all_layers.png',
        use_test_a_trigger_baseline=True
    )
    
    return fig, norm_data


def example_temporal_gif_adaptive():
    """Example creating an animated gif with adaptive scaling (default)."""
    
    from data_management import create_efficient_loader
    loader = create_efficient_loader()()
    
    # Layer specifications are ignored in gif mode
    samples = [
        ('A', 'alpha', 0),  # Layer ignored
        ('B', 'alpha', 0),  # Layer ignored
    ]
    
    anim, norm_data = plot_temporal_evolution(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 52)),
        projection_method='norm',
        figure_size=(14, 10),
        save_path='./plots/temporal_evolution_adaptive.gif',
        gif_mode=True,
        gif_duration=5.0,  # 5 second animation
        gif_layer_range=(0, 63),  # All layers
        gif_y_scale='adaptive',  # Adaptive y-axis (default)
        exclude_blocks=['TRU0', 'FAL0'],
        use_test_a_trigger_baseline=True
    )
    
    return anim, norm_data


def example_temporal_gif_log():
    """Example creating an animated gif with log scale."""
    
    from data_management import create_efficient_loader
    loader = create_efficient_loader()()
    
    samples = [
        ('A', 'alpha', 0),
        ('B', 'alpha', 0),
    ]
    
    anim, norm_data = plot_temporal_evolution(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 52)),
        projection_method='norm',
        figure_size=(14, 10),
        save_path='./plots/temporal_evolution_log.gif',
        gif_mode=True,
        gif_duration=5.0,
        gif_layer_range=(0, 63),
        gif_y_scale='log',  # Logarithmic y-axis
        exclude_blocks=['TRU0', 'FAL0'],
        use_test_a_trigger_baseline=True
    )
    
    return anim, norm_data


# Uncomment to run examples:
# fig1 = example_temporal_evolution()
# fig2 = example_temporal_all_layers()
# anim1 = example_temporal_gif_adaptive()  # Adaptive scaling
# anim2 = example_temporal_gif_log()  # Log scaling