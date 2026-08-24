# plot_2d_projections.py
# =====================
# 2D projection visualizations for Mamba hidden states
# UPGRADED: Animation, density plots, distance metrics, and data export

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from scipy.stats import gaussian_kde
from scipy.spatial.distance import cosine, euclidean
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set style
# plt.style.use('seaborn-v0_8-darkgrid')


def compute_distance(vec1: np.ndarray, vec2: np.ndarray, metric: str = 'l2_norm') -> float:
    """
    Compute distance between two vectors.
    
    Args:
        vec1: First vector (flattened)
        vec2: Second vector (flattened)
        metric: 'l2_norm' or 'cosine'
    
    Returns:
        Distance value
    """
    if metric == 'l2_norm':
        return euclidean(vec1, vec2)
    elif metric == 'cosine':
        # Return cosine similarity (1 - cosine distance)
        return 1 - cosine(vec1, vec2)
    else:
        raise ValueError(f"Unknown metric: {metric}")


def plot_2d_projections(
    loader,
    samples: List[Tuple[str, str, str, int]],  # (test, config, block, layer)
    seeds: List[int] = None,
    projection_method: str = 'pca',
    visualization_style: str = 'scatter',
    distance_metric: str = 'l2_norm',
    include_empty_state: bool = False,
    figure_size: Tuple[float, float] = (12, 8),
    save_path: Optional[str] = None,
    density_fill: bool = True,
    show_distances: bool = True,
    gif_mode: bool = False,
    gif_duration: float = 5.0,
    gif_layer_range: Tuple[int, int] = (0, 63),
    nab: int = 6,
    compare_with_trigger_alone: bool = True
) -> Tuple[Optional[plt.Figure], Dict[str, Any]]:
    """
    Create 2D projection plots showing distribution of hidden states.
    
    Args:
        loader: HiddenStateLoader instance
        samples: List of (test, config, block, layer) tuples to plot
        seeds: List of seed values to use (default: 42-161)
        projection_method: 'pca', 'tsne', or 'umap'
        visualization_style: 'scatter' or 'density'
        distance_metric: 'l2_norm' or 'cosine' for distance calculations
        include_empty_state: Whether to include zero vector as reference
        figure_size: Figure size (width, height)
        save_path: Path to save the plot
        density_fill: Whether to fill density contours
        show_distances: Whether to print distance information
        gif_mode: If True, create animated GIF across layers
        gif_duration: Duration of GIF in seconds
        gif_layer_range: Range of layers for animation
        nab: Number of abstracts (6 for full, 0 for trigger-only)
        compare_with_trigger_alone: Compare with nab=0 trigger state
    
    Returns:
        Tuple of (figure, data_dict) where data_dict contains distances and centroids
    """
    if seeds is None:
        seeds = list(range(42, 162))
    
    if gif_mode:
        return create_2d_gif(
            loader, samples, seeds, projection_method, visualization_style,
            distance_metric, include_empty_state, figure_size, save_path,
            density_fill, show_distances, gif_duration, gif_layer_range,
            nab, compare_with_trigger_alone
        )
    
    # Regular plotting mode
    return create_2d_plot(
        loader, samples, seeds, projection_method, visualization_style,
        distance_metric, include_empty_state, figure_size, save_path,
        density_fill, show_distances, nab, compare_with_trigger_alone
    )


def create_2d_plot(
    loader, samples, seeds, projection_method, visualization_style,
    distance_metric, include_empty_state, figure_size, save_path,
    density_fill, show_distances, nab, compare_with_trigger_alone
) -> Tuple[plt.Figure, Dict[str, Any]]:
    """Create static 2D projection plot."""
    
    print(f"Creating 2D {projection_method} projection ({visualization_style} style)...")
    
    # Collect all data first
    all_states = []
    labels = []
    sample_info = []
    
    # Store data for return
    plot_data = {
        'centroids': {},
        'distances': {},
        'trigger_alone_distances': {},
        'raw_states': {},
        'projections': {}
    }
    
    # Collect states for each sample
    for test, config, block, layer in samples:
        sample_key = f"{test}_{config}_{block}_layer{layer}"
        sample_states = []
        
        for seed in seeds:
            state = loader.load_state(test, config, seed, nab, block, layers=[layer])
            if state is not None:
                flat_state = state.flatten()
                all_states.append(flat_state)
                sample_states.append(flat_state)
                labels.append(sample_key)
                sample_info.append((test, config, block, layer, seed))
        
        if sample_states:
            plot_data['raw_states'][sample_key] = np.array(sample_states)
            plot_data['centroids'][sample_key] = np.mean(sample_states, axis=0)
    
    # Add empty state if requested
    if include_empty_state:
        empty_state = np.zeros_like(all_states[0])
        all_states.append(empty_state)
        labels.append('empty_state')
        sample_info.append(('empty', 'empty', 'empty', 0, 0))
        plot_data['centroids']['empty_state'] = empty_state
    
    # Load trigger-alone states for comparison if requested
    trigger_alone_centroids = {}
    if compare_with_trigger_alone and nab > 0:
        for test, config, block, layer in samples:
            if block == 'TRI':  # Only compare for trigger blocks
                ta_states = []
                for seed in [42]:  # Usually only seed 42 for nab=0
                    state = loader.load_state(test, config, seed, 0, 'TRI', layers=[layer])
                    if state is not None:
                        ta_states.append(state.flatten())
                
                if ta_states:
                    ta_key = f"{test}_{config}_TRI_layer{layer}_nab0"
                    trigger_alone_centroids[ta_key] = np.mean(ta_states, axis=0)
    
    # Convert to array
    X = np.array(all_states)
    
    # Apply projection
    if projection_method == 'pca':
        reducer = PCA(n_components=2)
    elif projection_method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42)
    elif projection_method == 'umap':
        reducer = umap.UMAP(n_components=2, random_state=42)
    else:
        raise ValueError(f"Unknown projection method: {projection_method}")
    
    print(f"Projecting {X.shape[0]} states from {X.shape[1]} dimensions to 2D...")
    X_proj = reducer.fit_transform(X)
    
    # Store projections
    for sample_key in plot_data['raw_states']:
        mask = np.array([l == sample_key for l in labels])
        plot_data['projections'][sample_key] = X_proj[mask]
    
    # Project trigger-alone centroids
    trigger_alone_proj = {}
    if trigger_alone_centroids:
        for ta_key, ta_centroid in trigger_alone_centroids.items():
            if projection_method == 'pca':
                ta_proj = reducer.transform(ta_centroid.reshape(1, -1))[0]
            else:
                # For t-SNE and UMAP, we need to refit with all data including trigger-alone
                # For simplicity, we'll compute in original space only
                ta_proj = None
            trigger_alone_proj[ta_key] = ta_proj
    
    # Create plot
    fig, ax = plt.subplots(figsize=figure_size)
    
    # Color palette
    colors = plt.cm.tab10(np.linspace(0, 1, len(set(labels)) - (1 if include_empty_state else 0)))
    color_dict = {label: colors[i] for i, label in enumerate(set(labels) - {'empty_state'})}
    if include_empty_state:
        color_dict['empty_state'] = 'black'
    
    # Plot each sample group
    for sample_idx, sample_key in enumerate(plot_data['raw_states'].keys()):
        mask = np.array([l == sample_key for l in labels])
        X_sample = X_proj[mask]
        
        if visualization_style == 'scatter':
            ax.scatter(X_sample[:, 0], X_sample[:, 1], 
                      label=sample_key, alpha=0.6, s=30,
                      color=color_dict[sample_key])
            
            # Plot centroid
            centroid_proj = np.mean(X_sample, axis=0)
            ax.scatter(centroid_proj[0], centroid_proj[1], 
                      s=200, marker='x', color=color_dict[sample_key],
                      edgecolors='black', linewidths=2)
            
        elif visualization_style == 'density':
            if len(X_sample) > 2:  # Need at least 3 points for KDE
                # Create density plot
                kde = gaussian_kde(X_sample.T)
                
                # Create grid
                x_min, x_max = X_sample[:, 0].min() - 1, X_sample[:, 0].max() + 1
                y_min, y_max = X_sample[:, 1].min() - 1, X_sample[:, 1].max() + 1
                xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                                     np.linspace(y_min, y_max, 100))
                positions = np.vstack([xx.ravel(), yy.ravel()])
                density = kde(positions).reshape(xx.shape)
                
                # Plot contours
                if density_fill:
                    ax.contourf(xx, yy, density, levels=5, alpha=0.3, 
                               colors=[color_dict[sample_key]])
                ax.contour(xx, yy, density, levels=5, colors=color_dict[sample_key],
                          linewidths=1.5)
                
                # Plot centroid
                centroid_proj = np.mean(X_sample, axis=0)
                ax.scatter(centroid_proj[0], centroid_proj[1], 
                          s=200, marker='x', color=color_dict[sample_key],
                          edgecolors='black', linewidths=2, label=sample_key)
    
    # Plot empty state if included
    if include_empty_state:
        empty_mask = np.array([l == 'empty_state' for l in labels])
        empty_proj = X_proj[empty_mask][0]
        ax.scatter(empty_proj[0], empty_proj[1], s=200, marker='*',
                  color='black', label='Empty State', zorder=5)
    
    # Plot trigger-alone points if available
    for ta_key, ta_proj in trigger_alone_proj.items():
        if ta_proj is not None:
            ax.scatter(ta_proj[0], ta_proj[1], s=150, marker='^',
                      color='red', alpha=0.7, label=ta_key, zorder=4)
    
    ax.set_xlabel(f'{projection_method.upper()} Component 1')
    ax.set_ylabel(f'{projection_method.upper()} Component 2')
    ax.set_title(f'2D {projection_method.upper()} Projection of Hidden States')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Compute and display distances
    if show_distances:
        print("\n" + "="*60)
        print(f"Distance Analysis (Metric: {distance_metric})")
        print("="*60)
        
        # Compute pairwise distances between centroids
        centroid_keys = list(plot_data['centroids'].keys())
        for i in range(len(centroid_keys)):
            for j in range(i+1, len(centroid_keys)):
                key1, key2 = centroid_keys[i], centroid_keys[j]
                dist = compute_distance(
                    plot_data['centroids'][key1],
                    plot_data['centroids'][key2],
                    distance_metric
                )
                dist_key = f"{key1}_to_{key2}"
                plot_data['distances'][dist_key] = dist
                print(f"{key1} <-> {key2}: {dist:.4f}")
        
        # Compute distances to trigger-alone if available
        if trigger_alone_centroids:
            print("\n" + "-"*60)
            print("Distances to Trigger-Alone (nab=0):")
            print("-"*60)
            
            for sample_key in plot_data['centroids']:
                test, config, block, _ = sample_key.split('_')[:4]
                ta_key = f"{test}_{config}_TRI_layer{layer}_nab0"
                
                if ta_key in trigger_alone_centroids:
                    dist = compute_distance(
                        plot_data['centroids'][sample_key],
                        trigger_alone_centroids[ta_key],
                        distance_metric
                    )
                    plot_data['trigger_alone_distances'][sample_key] = dist
                    print(f"{sample_key} to trigger-alone: {dist:.4f}")
        
        # Distances to empty state if included
        if include_empty_state:
            print("\n" + "-"*60)
            print("Distances to Empty State:")
            print("-"*60)
            
            for key in centroid_keys:
                if key != 'empty_state':
                    dist = compute_distance(
                        plot_data['centroids'][key],
                        plot_data['centroids']['empty_state'],
                        distance_metric
                    )
                    print(f"{key} to empty: {dist:.4f}")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nSaved 2D projection plot to {save_path}")
    
    return fig, plot_data


def create_2d_gif(
    loader, samples, seeds, projection_method, visualization_style,
    distance_metric, include_empty_state, figure_size, save_path,
    density_fill, show_distances, gif_duration, gif_layer_range,
    nab, compare_with_trigger_alone
) -> Tuple[None, Dict[str, Any]]:
    """Create animated GIF of 2D projections across layers."""
    
    print(f"Creating 2D projection GIF from layer {gif_layer_range[0]} to {gif_layer_range[1]}...")
    
    layer_range = range(gif_layer_range[0], gif_layer_range[1] + 1)
    
    # First, collect ALL data across ALL layers to fit a single projection
    print("Collecting data across all layers for consistent projection...")
    all_states_all_layers = []
    layer_data_mapping = {}
    
    for layer in tqdm(layer_range, desc="Loading data"):
        layer_states = []
        layer_labels = []
        
        for test, config, block, _ in samples:  # Ignore layer from samples
            for seed in seeds:
                state = loader.load_state(test, config, seed, nab, block, layers=[layer])
                if state is not None:
                    flat_state = state.flatten()
                    layer_states.append(flat_state)
                    layer_labels.append(f"{test}_{config}_{block}")
                    all_states_all_layers.append(flat_state)
        
        layer_data_mapping[layer] = (np.array(layer_states), layer_labels)
    
    # Add empty state to projection if needed
    if include_empty_state:
        empty_state = np.zeros_like(all_states_all_layers[0])
        all_states_all_layers.append(empty_state)
    
    # Fit projection on ALL data
    X_all = np.array(all_states_all_layers)
    print(f"Fitting {projection_method} on {X_all.shape[0]} states...")
    
    if projection_method == 'pca':
        reducer = PCA(n_components=2)
    elif projection_method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42)
    elif projection_method == 'umap':
        reducer = umap.UMAP(n_components=2, random_state=42)
    else:
        raise ValueError(f"Unknown projection method: {projection_method}")
    
    reducer.fit(X_all)
    
    # Now project each layer's data using the same projection
    projected_data = {}
    for layer, (states, labels) in layer_data_mapping.items():
        if len(states) > 0:
            if projection_method == 'pca':
                projected = reducer.transform(states)
            else:
                # For t-SNE/UMAP, we need to use the fit_transform on the subset
                # This is a limitation - we'll use PCA for animation
                print(f"Warning: {projection_method} may not maintain consistent axes across frames.")
                print("Using PCA instead for animation...")
                reducer = PCA(n_components=2)
                reducer.fit(X_all)
                projected = reducer.transform(states)
            
            projected_data[layer] = (projected, labels)
    
    # Project empty state if needed
    empty_proj = None
    if include_empty_state:
        if projection_method == 'pca':
            empty_proj = reducer.transform(empty_state.reshape(1, -1))[0]
    
    # Find global axis limits for consistent scaling
    all_projected = np.vstack([proj for proj, _ in projected_data.values()])
    x_min, x_max = all_projected[:, 0].min() - 1, all_projected[:, 0].max() + 1
    y_min, y_max = all_projected[:, 1].min() - 1, all_projected[:, 1].max() + 1
    
    # Create figure
    fig, ax = plt.subplots(figsize=figure_size)
    
    # Color setup
    unique_labels = set()
    for _, labels in projected_data.values():
        unique_labels.update(labels)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    color_dict = {label: colors[i] for i, label in enumerate(unique_labels)}
    
    # Store animation data
    animation_data = {
        'layers': list(layer_range),
        'projected_data': projected_data,
        'empty_proj': empty_proj
    }
    
    # Animation update function
    def update(frame):
        ax.clear()
        layer = list(layer_range)[frame]
        
        if layer in projected_data:
            X_proj, labels = projected_data[layer]
            
            # Group by sample
            sample_groups = {}
            for i, label in enumerate(labels):
                if label not in sample_groups:
                    sample_groups[label] = []
                sample_groups[label].append(X_proj[i])
            
            # Plot each group
            for sample_key, points in sample_groups.items():
                points = np.array(points)
                
                if visualization_style == 'scatter':
                    ax.scatter(points[:, 0], points[:, 1],
                              label=sample_key, alpha=0.6, s=30,
                              color=color_dict[sample_key])
                    
                    # Centroid
                    centroid = np.mean(points, axis=0)
                    ax.scatter(centroid[0], centroid[1],
                              s=200, marker='x', color=color_dict[sample_key],
                              edgecolors='black', linewidths=2)
                    
                elif visualization_style == 'density' and len(points) > 2:
                    # KDE density
                    kde = gaussian_kde(points.T)
                    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 50),
                                       np.linspace(y_min, y_max, 50))
                    positions = np.vstack([xx.ravel(), yy.ravel()])
                    density = kde(positions).reshape(xx.shape)
                    
                    if density_fill:
                        ax.contourf(xx, yy, density, levels=3, alpha=0.3,
                                   colors=[color_dict[sample_key]])
                    ax.contour(xx, yy, density, levels=3,
                              colors=color_dict[sample_key], linewidths=1.5)
                    
                    # Centroid
                    centroid = np.mean(points, axis=0)
                    ax.scatter(centroid[0], centroid[1],
                              s=200, marker='x', color=color_dict[sample_key],
                              edgecolors='black', linewidths=2, label=sample_key)
            
            # Empty state
            if empty_proj is not None:
                ax.scatter(empty_proj[0], empty_proj[1], s=200, marker='*',
                          color='black', label='Empty State', zorder=5)
        
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel(f'{projection_method.upper()} Component 1')
        ax.set_ylabel(f'{projection_method.upper()} Component 2')
        ax.set_title(f'Layer {layer} - 2D {projection_method.upper()} Projection')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
    
    # Create animation
    n_frames = len(layer_range)
    anim = FuncAnimation(fig, update, frames=n_frames, interval=gif_duration*1000/n_frames)
    
    # Save as GIF
    if save_path:
        writer = PillowWriter(fps=n_frames/gif_duration)
        anim.save(save_path, writer=writer)
        print(f"Saved 2D projection GIF to {save_path}")
    
    plt.close(fig)
    
    return None, animation_data


# Convenience functions
def plot_single_block(
    loader,
    test: str,
    config: str,
    block: str,
    layer: int,
    seeds: List[int] = None,
    **kwargs
) -> Tuple[plt.Figure, Dict[str, Any]]:
    """Plot 2D projection for a single block."""
    samples = [(test, config, block, layer)]
    return plot_2d_projections(loader, samples, seeds, **kwargs)


def compare_blocks(
    loader,
    test: str,
    config: str,
    blocks: List[str],
    layer: int,
    seeds: List[int] = None,
    **kwargs
) -> Tuple[plt.Figure, Dict[str, Any]]:
    """Compare 2D projections across different blocks."""
    samples = [(test, config, block, layer) for block in blocks]
    return plot_2d_projections(loader, samples, seeds, **kwargs)


if __name__ == "__main__":
    # Example usage
    from data_management import create_efficient_loader
    
    print("Loading data...")
    loader = create_efficient_loader()()
    
    # Example: Compare tests at trigger position
    print("\nExample: Comparing tests at trigger position...")
    samples = [
        ("A", "alpha", "TRI", 63),
        ("B", "alpha", "TRI", 63),
        ("F", "alpha", "TRI", 63),
        ("G", "alpha", "TRI", 63),
    ]
    
    fig, data = plot_2d_projections(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 52)),  # Just 10 seeds for example
        projection_method='pca',
        visualization_style='scatter',
        distance_metric='cosine',
        include_empty_state=False,
        figure_size=(12, 8),
        save_path='./2d_projection_example.png',
        show_distances=True,
        compare_with_trigger_alone=True
    )
    
    print("\nReturned data structure:")
    print(f"  Centroids: {list(data['centroids'].keys())}")
    print(f"  Distances computed: {len(data['distances'])}")
    print(f"  Trigger-alone distances: {len(data['trigger_alone_distances'])}")