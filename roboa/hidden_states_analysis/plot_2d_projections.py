# Final 2D Projection Plotting Function with Reverse Support, GIF Animation, and Cosine Similarity
# ===============================================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import pdist, squareform
from scipy.stats import gaussian_kde
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")

__all__ = [
    'plot_2d_projections',
    'example_with_reverse_tests',
    'example_with_cosine_similarity',
    'example_gif_animation',
    'example_all_features',
    'example_with_trigger_only',
    'example_comparison_l2_vs_cosine',
]


def plot_2d_projections(
    loader,  # HiddenStateLoader instance
    samples: List[Tuple[str, str, str, Union[int, Tuple[int, int]]]],  # List of (TEST, CONFIG, BLOCK, LAYER)
    seeds: List[int] = None,
    projection_method: str = 'tsne',  # 'tsne' or 'pca'
    visualization_style: str = 'scatter',  # 'scatter' or 'density'
    add_centroids: bool = True,
    connect_centroids: bool = True,
    show_distances: bool = True,
    distance_metric: str = 'l2',  # 'l2' or 'cosine'
    include_empty_state: bool = False,
    include_trigger_only: bool = False,  # Include trigger-only state (nab=0)
    trigger_only_config: str = 'alpha',  # Config to use for trigger-only (alpha or aleph)
    figure_size: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None,
    nab: int = 6,
    perplexity: int = 30,  # For t-SNE
    n_components: int = 2,  # Should be 2 for 2D projection
    alpha: float = 0.6,  # Point transparency
    centroid_size: int = 200,  # Size of centroid markers
    distance_fontsize: int = 8,
    normalize_blocks: bool = True,  # Use block name normalization
    density_levels: int = 10,  # Number of contour levels for density plots
    density_fill: bool = True,  # Whether to fill density contours
    return_empty_distances: bool = True,  # Also return distances from EMPTY_STATE
    gif_mode: bool = False,  # Create animated gif across layers
    gif_duration: float = 5.0,  # Total duration of gif in seconds
    gif_layer_range: Optional[Tuple[int, int]] = None,  # Layer range for gif (default: 0-63)
) -> Union[plt.Figure, animation.FuncAnimation, Tuple]:
    """
    Create 2D projections of hidden states across multiple samples.
    
    Key features:
    - TEST can include "rev" suffix for reverse versions (e.g., "Krev", "Brev")
    - Layer -1 means average across all 64 layers
    - Green lines for empty state connections, blue for trigger-only, red for others
    - True density contours when visualization_style='density'
    - Distances calculated in original high-dimensional space using L2 or cosine similarity
    - GIF mode: Create animation across all layers with adaptive axes
    - Trigger-only: Auto-detects test types from samples (excluding A) and loads separate trigger-only clusters
    
    Args:
        loader: HiddenStateLoader instance
        samples: List of tuples (TEST, CONFIG, BLOCK, LAYER/LAYER_RANGE)
                 TEST can be: 'A', 'B', 'Brev', 'K', 'Krev', etc.
                 LAYER can be: -1 (all layers), single int, or tuple (start, end)
                 In gif_mode, LAYER is ignored and animation is created across layers
        seeds: List of seeds to use (default: all 120 seeds)
        projection_method: 'tsne' or 'pca'
        visualization_style: 'scatter' for points or 'density' for contour plots
        add_centroids: Add black crosses at cluster centroids
        connect_centroids: Draw lines between centroids (green for empty, red for others)
        show_distances: Show distances/similarities between centroids in ORIGINAL space
        distance_metric: 'l2' for L2 norm distance or 'cosine' for cosine similarity
        include_empty_state: Include zero vector as additional centroid
        include_trigger_only: Include trigger-only states (nab=0) for each test type (auto-detected from samples, excluding A)
        trigger_only_config: Config to use for trigger-only state ('alpha' or 'aleph')
        figure_size: Figure size in inches
        save_path: Path to save figure (or .gif if gif_mode=True)
        nab: Number of abstracts (usually 6)
        perplexity: t-SNE perplexity parameter
        n_components: Number of components (should be 2)
        alpha: Point transparency
        centroid_size: Size of centroid markers
        distance_fontsize: Font size for distance labels
        normalize_blocks: Use block name normalization for flexibility
        density_levels: Number of contour levels for density plots
        density_fill: Whether to fill density contours
        return_empty_distances: If True, also return list of (label, distance_from_empty)
        gif_mode: If True, create animated gif showing evolution across layers (adaptive axes)
        gif_duration: Total duration of gif animation in seconds (default: 5.0)
        gif_layer_range: Tuple of (start_layer, end_layer) for gif, default is (0, 63)
        
    Returns:
        matplotlib Figure object, and optionally a list of distances if return_empty_distances=True
        Or FuncAnimation object if gif_mode=True
    """
    
    def parse_test_name(test_str):
        """Parse test name to extract base test and reverse flag."""
        if test_str.endswith('revrev'):
            return test_str[:-6], True
        elif test_str.endswith('rev'):
            return test_str[:-3], True
        else:
            return test_str, False
    
    def compute_distance(vec1, vec2, metric='l2'):
        """Compute distance or similarity between two vectors based on metric."""
        if metric == 'l2':
            return np.linalg.norm(vec1 - vec2)
        elif metric == 'cosine':
            # Compute cosine similarity (returns value between -1 and 1, typically 0 to 1 for our data)
            # We reshape to 2D for sklearn's cosine_similarity
            sim = cosine_similarity(vec1.reshape(1, -1), vec2.reshape(1, -1))[0, 0]
            return float(sim)
        else:
            raise ValueError(f"Unknown distance metric: {metric}")
    
    if seeds is None:
        seeds = list(range(42, 162))  # All 120 seeds
    
    # Validate distance metric
    if distance_metric not in ['l2', 'cosine']:
        raise ValueError(f"distance_metric must be 'l2' or 'cosine', got: {distance_metric}")
    
    # GIF mode: create animation across layers
    if gif_mode:
        if gif_layer_range is None:
            gif_layer_range = (0, 63)
        
        return _create_layer_animation_2d(
            loader, samples, seeds, projection_method, visualization_style,
            add_centroids, connect_centroids, show_distances, distance_metric,
            include_empty_state, include_trigger_only, trigger_only_config,
            figure_size, save_path, nab, perplexity, n_components, alpha,
            centroid_size, distance_fontsize, normalize_blocks, density_levels,
            density_fill, gif_duration, gif_layer_range, parse_test_name
        )
    
    print(f"Loading data for {len(samples)} samples across {len(seeds)} seeds...")
    print(f"Distance metric: {distance_metric.upper()}")
    
    # Prepare data storage
    all_data = []
    all_labels = []
    sample_data = {}  # For computing centroids in original space
    
    # Load data for each sample
    for i, (test_str, config, block, layer_spec) in enumerate(samples):
        # Parse test name for reverse indicator
        test, is_reverse = parse_test_name(test_str)
        
        # Build display name
        test_display = f"{test}rev" if is_reverse else test
        
        # Handle layer specification
        if layer_spec == -1:
            layers = list(range(64))
            layer_label = "L_all"
            print(f"  Loading sample {i+1}/{len(samples)}: Test {test_display}, Config {config}, Block {block}, ALL LAYERS (averaged)")
        elif isinstance(layer_spec, tuple):
            layer_start, layer_end = layer_spec
            layers = list(range(layer_start, layer_end + 1))
            layer_label = f"L{layer_start}-{layer_end}"
            print(f"  Loading sample {i+1}/{len(samples)}: Test {test_display}, Config {config}, Block {block}, Layers {layer_start}-{layer_end}")
        else:
            layers = [layer_spec]
            layer_label = f"L{layer_spec}"
            print(f"  Loading sample {i+1}/{len(samples)}: Test {test_display}, Config {config}, Block {block}, Layer {layer_spec}")
        
        # Normalize block name if needed
        if normalize_blocks and hasattr(loader, 'normalize_block_name'):
            actual_block = loader.normalize_block_name(block, config)
        else:
            actual_block = block
        
        # Handle special cases for missing blocks
        if block == 'AWA' and config not in ['aleph', 'beth']:
            states = np.zeros((len(seeds), len(layers), 2560))
            successful_seeds = seeds
        elif block == 'REC' and config not in ['beta', 'beth']:
            fallback_block = 'DIS6'
            if hasattr(loader, 'normalize_block_name'):
                fallback_block = loader.normalize_block_name('DIS6', config)
            states, successful_seeds = loader.load_batch(test, config, seeds, nab, fallback_block, is_reverse, layers)
        else:
            # Normal loading with reverse flag
            states, successful_seeds = loader.load_batch(test, config, seeds, nab, actual_block, is_reverse, layers)
        
        if len(states) == 0:
            print(f"    Warning: No data loaded for Test {test_display}, block '{block}'")
            continue
        
        # Average across layers
        if len(layers) > 1:
            states = states.mean(axis=1)  # Average across layers
            print(f"    Averaged {len(layers)} layers")
        else:
            states = states[:, 0, :]  # Remove layer dimension
        
        # Store for later use (in original space)
        sample_key = f"{test_display}_{config}_{block}_{layer_label}"
        sample_data[sample_key] = states
        
        # Add to combined dataset
        all_data.append(states)
        all_labels.extend([sample_key] * len(states))
    
    if len(all_data) == 0:
        print("Error: No data loaded")
        return (None, None) if return_empty_distances else None
    
    # Combine all data
    all_data = np.vstack(all_data)
    
    # Add trigger-only states if requested (one per test type, excluding 'A')
    if include_trigger_only:
        print(f"\n  Loading trigger-only states (config {trigger_only_config}, nab=0) across {len(seeds)} seeds...")
        
        # Extract unique test types from samples (excluding 'A')
        unique_tests = set()
        for test_str, config, block, layer_spec in samples:
            test, is_reverse = parse_test_name(test_str)
            if test.upper() != 'A':  # Exclude test A
                unique_tests.add(test)
        
        print(f"    Loading trigger-only for tests: {sorted(unique_tests)}")
        
        # Determine layer specification from first sample for consistency
        first_layer_spec = samples[0][3] if len(samples) > 0 else 32
        
        # Handle layer specification
        if first_layer_spec == -1:
            trigger_layers = list(range(64))
            trigger_layer_label = "L_all"
        elif isinstance(first_layer_spec, tuple):
            layer_start, layer_end = first_layer_spec
            trigger_layers = list(range(layer_start, layer_end + 1))
            trigger_layer_label = f"L{layer_start}-{layer_end}"
        else:
            trigger_layers = [first_layer_spec]
            trigger_layer_label = f"L{first_layer_spec}"
        
        # Determine which block to use - try to infer from samples
        trigger_block = 'TRI'  # Default to TRI
        if len(samples) > 0:
            # Use block from first sample
            trigger_block = samples[0][2]
        
        # Normalize block name if needed
        if normalize_blocks and hasattr(loader, 'normalize_block_name'):
            actual_trigger_block = loader.normalize_block_name(trigger_block, trigger_only_config)
        else:
            actual_trigger_block = trigger_block
        
        # Load trigger-only for each test type
        for test_type in sorted(unique_tests):
            try:
                # Load trigger-only states with nab=0 for all seeds
                trigger_states, successful_seeds = loader.load_batch(
                    test_type,
                    trigger_only_config,
                    seeds,  # Use all requested seeds
                    0,  # nab=0 for trigger-only
                    actual_trigger_block,
                    False,  # Not reverse
                    trigger_layers
                )
                
                if len(trigger_states) > 0:
                    # Average across layers if needed
                    if len(trigger_layers) > 1:
                        trigger_states_avg = trigger_states.mean(axis=1)  # (n_seeds, hidden_dim)
                    else:
                        trigger_states_avg = trigger_states[:, 0, :]  # (n_seeds, hidden_dim)
                    
                    # Add to data with test-specific label
                    trigger_label = f"TRIGGER_ONLY_{test_type}"
                    all_data = np.vstack([all_data, trigger_states_avg])
                    all_labels.extend([trigger_label] * len(trigger_states_avg))
                    sample_data[trigger_label] = trigger_states_avg
                    
                    print(f"    Successfully loaded trigger-only for test {test_type}: {len(trigger_states_avg)} seeds")
                else:
                    print(f"    Warning: Could not load trigger-only states for test {test_type}")
            except Exception as e:
                print(f"    Warning: Failed to load trigger-only states for test {test_type}: {e}")
    
    # Add empty state if requested
    if include_empty_state:
        empty_state = np.zeros((1, all_data.shape[1]))
        all_data = np.vstack([all_data, empty_state])
        all_labels.append("EMPTY_STATE")
        sample_data["EMPTY_STATE"] = empty_state
    
    print(f"\nTotal data shape: {all_data.shape}")
    print(f"Data is in {all_data.shape[1]}-dimensional space")
    print(f"Applying {projection_method.upper()} projection to 2D...")
    
    # Apply projection
    if projection_method.lower() == 'pca':
        projector = PCA(n_components=n_components)
        projected = projector.fit_transform(all_data)
        var_ratios = projector.explained_variance_ratio_
        print(f"  Explained variance ratio: {var_ratios}")

    elif projection_method.lower() == 'tsne':
        # Adjust perplexity if needed
        n_samples = all_data.shape[0]
        perplexity = min(perplexity, max(5, n_samples // 4))  # Keep reasonable
        projector = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
        projected = projector.fit_transform(all_data)
    else:
        raise ValueError(f"Unknown projection method: {projection_method}")
    
    # Compute centroids in ORIGINAL space (high-dimensional)
    unique_labels = list(sample_data.keys())
    centroids_original = {}
    for label in unique_labels:
        centroids_original[label] = sample_data[label].mean(axis=0)
    
    # Compute centroids in PROJECTED space (for visualization)
    centroids_projected = {}
    label_to_indices = {label: [] for label in unique_labels}
    for idx, label in enumerate(all_labels):
        label_to_indices[label].append(idx)
    
    for label, indices in label_to_indices.items():
        centroids_projected[label] = projected[indices].mean(axis=0)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figure_size)
    
    # Choose color palette
    colors = sns.color_palette("husl", len(unique_labels))
    color_map = {label: colors[i] for i, label in enumerate(unique_labels)}
    
    # Plot based on visualization style
    if visualization_style == 'scatter':
        # Scatter plot
        for label in unique_labels:
            indices = label_to_indices[label]
            label_projected = projected[indices]
            ax.scatter(label_projected[:, 0], label_projected[:, 1],
                      c=[color_map[label]], label=label, alpha=alpha, s=50)
    
    elif visualization_style == 'density':
        # Density contour plots
        for label in unique_labels:
            indices = label_to_indices[label]
            label_projected = projected[indices]
            
            if len(label_projected) < 3:
                # Not enough points for KDE, fall back to scatter
                ax.scatter(label_projected[:, 0], label_projected[:, 1],
                          c=[color_map[label]], label=label, alpha=alpha, s=50)
                continue
            
            # Compute KDE
            try:
                kde = gaussian_kde(label_projected.T)
                
                # Create grid for contour
                x_min, x_max = label_projected[:, 0].min(), label_projected[:, 0].max()
                y_min, y_max = label_projected[:, 1].min(), label_projected[:, 1].max()
                x_range = x_max - x_min
                y_range = y_max - y_min
                xx, yy = np.mgrid[x_min-0.2*x_range:x_max+0.2*x_range:100j,
                                  y_min-0.2*y_range:y_max+0.2*y_range:100j]
                positions = np.vstack([xx.ravel(), yy.ravel()])
                density = kde(positions).reshape(xx.shape)
                
                # Plot contours
                if density_fill:
                    ax.contourf(xx, yy, density, levels=density_levels, 
                               cmap=sns.light_palette(color_map[label], as_cmap=True),
                               alpha=0.5)
                ax.contour(xx, yy, density, levels=density_levels,
                          colors=[color_map[label]], linewidths=1.5, alpha=0.8)
                
                # Add a few scatter points for legend
                ax.scatter([], [], c=[color_map[label]], label=label, s=50)
                
            except Exception as e:
                print(f"  Warning: Could not compute KDE for {label}, falling back to scatter: {e}")
                ax.scatter(label_projected[:, 0], label_projected[:, 1],
                          c=[color_map[label]], label=label, alpha=alpha, s=50)
    
    # Add centroids
    if add_centroids:
        for label, centroid in centroids_projected.items():
            # Different markers for special states
            if label == "EMPTY_STATE":
                ax.scatter(centroid[0], centroid[1], c='red', marker='*', 
                          s=centroid_size*1.5, linewidths=3, zorder=5)
            elif label.startswith("TRIGGER_ONLY"):
                ax.scatter(centroid[0], centroid[1], c='blue', marker='D', 
                          s=centroid_size*1.2, linewidths=3, zorder=5)
            else:
                ax.scatter(centroid[0], centroid[1], c='black', marker='x', 
                          s=centroid_size, linewidths=3, zorder=5)
            
            # Add label near centroid
            ax.annotate(label, xy=(centroid[0], centroid[1]), 
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=8, fontweight='bold')
    
    # Connect centroids and show distances
    if connect_centroids and len(centroids_projected) > 1:
        centroid_labels = list(centroids_projected.keys())
        
        for i in range(len(centroid_labels)):
            for j in range(i + 1, len(centroid_labels)):
                label1, label2 = centroid_labels[i], centroid_labels[j]
                
                # Determine line color: green for empty, blue for trigger-only, red otherwise
                if "EMPTY_STATE" in [label1, label2]:
                    line_color = 'green'
                    distance_color = 'darkgreen'
                elif any(label.startswith("TRIGGER_ONLY") for label in [label1, label2]):
                    line_color = 'blue'
                    distance_color = 'darkblue'
                else:
                    line_color = 'red'
                    distance_color = 'darkred'
                
                # Draw line in projected space
                x_values = [centroids_projected[label1][0], centroids_projected[label2][0]]
                y_values = [centroids_projected[label1][1], centroids_projected[label2][1]]
                ax.plot(x_values, y_values, color=line_color, linestyle='-', 
                       alpha=0.3, linewidth=1, zorder=1)
                
                # Calculate and show distance/similarity in ORIGINAL space
                if show_distances and label1 in centroids_original and label2 in centroids_original:
                    # Distance/similarity in original high-dimensional space
                    dist_original = compute_distance(
                        centroids_original[label1], 
                        centroids_original[label2],
                        metric=distance_metric
                    )
                    
                    # For verification: also calculate distance in projected space
                    dist_projected = np.linalg.norm(centroids_projected[label1] - centroids_projected[label2])
                    
                    # Position for distance label (midpoint of line)
                    mid_x = (x_values[0] + x_values[1]) / 2
                    mid_y = (y_values[0] + y_values[1]) / 2
                    
                    # Show original space distance/similarity
                    if distance_metric == 'cosine':
                        # For cosine, show similarity (0-1, higher is more similar)
                        label_text = f'{dist_original:.3f}'
                    else:
                        # For L2, show distance (higher is more different)
                        label_text = f'{dist_original:.1f}'
                    
                    ax.annotate(label_text, xy=(mid_x, mid_y),
                               fontsize=distance_fontsize, color=distance_color,
                               ha='center', va='bottom',
                               bbox=dict(boxstyle='round,pad=0.2', 
                                       facecolor='white', alpha=0.8))
                    
                    # Print every centroid-pair distance
                    metric_name = 'cosine_sim' if distance_metric == 'cosine' else 'L2_dist'
                    print(f"Distance {label1} <-> {label2}: {metric_name}={dist_original:.4f}, projected_L2={dist_projected:.4f}")
    
    # Distances from EMPTY_STATE: compute and optionally print/return
    empty_dist_list = None
    if include_empty_state and "EMPTY_STATE" in centroids_original:
        empty_vec = centroids_original["EMPTY_STATE"]
        empty_dist_list = []
        for label, vec in centroids_original.items():
            if label == "EMPTY_STATE":
                continue
            d = compute_distance(vec, empty_vec, metric=distance_metric)
            empty_dist_list.append((label, d))
        
        # Sort: for cosine (similarity), sort descending; for L2 (distance), sort ascending
        if distance_metric == 'cosine':
            empty_dist_list.sort(key=lambda x: x[1], reverse=True)  # Highest similarity first
        else:
            empty_dist_list.sort(key=lambda x: x[1])  # Lowest distance first
        
        # Only print if number of input samples > 3
        if show_distances and len(samples) > 3:
            metric_name = 'cosine similarity' if distance_metric == 'cosine' else 'L2 distance'
            for label, d in empty_dist_list:
                print(f"Empty-state {metric_name} to {label}: {d:.4f}")
    
    # Labels and title
    if projection_method.lower() == 'pca':
        ax.set_xlabel(f'PC1 ({var_ratios[0]*100:.1f}%)', fontsize=12)
        ax.set_ylabel(f'PC2 ({var_ratios[1]*100:.1f}%)', fontsize=12)
    else:
        ax.set_xlabel(f'{projection_method.upper()} Component 1', fontsize=12)
        ax.set_ylabel(f'{projection_method.upper()} Component 2', fontsize=12)
    
    # Update title to reflect metric
    metric_display = 'Cosine Similarity' if distance_metric == 'cosine' else 'L2 Distance'
    title = f'2D {projection_method.upper()} Projection of Hidden States\n'
    title += f'{metric_display} shown in original {all_data.shape[1]}D space'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Legend
    if len(unique_labels) <= 15:  # Only show legend if not too many labels
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    # Grid
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nFigure saved to: {save_path}")
    
    if return_empty_distances:
        return fig, empty_dist_list
    return fig


def _create_layer_animation_2d(
    loader, samples, seeds, projection_method, visualization_style,
    add_centroids, connect_centroids, show_distances, distance_metric,
    include_empty_state, include_trigger_only, trigger_only_config,
    figure_size, save_path, nab, perplexity, n_components, alpha,
    centroid_size, distance_fontsize, normalize_blocks, density_levels,
    density_fill, gif_duration, gif_layer_range, parse_test_name
):
    """Helper function to create layer animation for gif mode."""
    
    def compute_distance(vec1, vec2, metric='l2'):
        """Compute distance or similarity between two vectors based on metric."""
        if metric == 'l2':
            return np.linalg.norm(vec1 - vec2)
        elif metric == 'cosine':
            sim = cosine_similarity(vec1.reshape(1, -1), vec2.reshape(1, -1))[0, 0]
            return float(sim)
        else:
            raise ValueError(f"Unknown distance metric: {metric}")
    
    layer_start, layer_end = gif_layer_range
    layers_to_animate = list(range(layer_start, layer_end + 1))
    
    # Calculate fps to achieve desired duration
    n_frames = len(layers_to_animate)
    gif_fps = n_frames / gif_duration
    
    print(f"Creating 2D projection animation for layers {layer_start} to {layer_end}")
    print(f"Total frames: {n_frames}, FPS: {gif_fps:.1f}, Duration: {gif_duration}s")
    print(f"Distance metric: {distance_metric.upper()}")
    
    # Prepare sample configs without layer specification
    sample_configs = [(test_str, config, block) for test_str, config, block, _ in samples]
    
    # Pre-load all data for all layers
    print("Pre-loading data for all layers...")
    all_layer_data = {}
    
    for layer_idx, layer in enumerate(layers_to_animate):
        if layer_idx % 10 == 0:
            print(f"  Loading layer {layer}...")
        
        all_data = []
        all_labels = []
        sample_data = {}
        
        for test_str, config, block in sample_configs:
            test, is_reverse = parse_test_name(test_str)
            test_display = f"{test}rev" if is_reverse else test
            
            # Normalize block name if needed
            if normalize_blocks and hasattr(loader, 'normalize_block_name'):
                actual_block = loader.normalize_block_name(block, config)
            else:
                actual_block = block
            
            # Handle special cases for missing blocks
            if block == 'AWA' and config not in ['aleph', 'beth']:
                states = np.zeros((len(seeds), 1, 2560))
                successful_seeds = seeds
            elif block == 'REC' and config not in ['beta', 'beth']:
                fallback_block = 'DIS6'
                if hasattr(loader, 'normalize_block_name'):
                    fallback_block = loader.normalize_block_name('DIS6', config)
                states, successful_seeds = loader.load_batch(test, config, seeds, nab, fallback_block, is_reverse, [layer])
            else:
                states, successful_seeds = loader.load_batch(test, config, seeds, nab, actual_block, is_reverse, [layer])
            
            if len(states) == 0:
                continue
            
            states = states[:, 0, :]  # Single layer
            
            sample_key = f"{test_display}_{config}_{block}_L{layer}"
            sample_data[sample_key] = states
            
            all_data.append(states)
            all_labels.extend([sample_key] * len(states))
        
        if len(all_data) == 0:
            continue
        
        all_data = np.vstack(all_data)
        
        # Add trigger-only states if requested (one per test type, excluding 'A')
        if include_trigger_only:
            # Extract unique test types from sample_configs (excluding 'A')
            unique_tests = set()
            for test_str, config, block in sample_configs:
                test, is_reverse = parse_test_name(test_str)
                if test.upper() != 'A':
                    unique_tests.add(test)
            
            # Determine which block to use
            trigger_block = sample_configs[0][2] if len(sample_configs) > 0 else 'TRI'
            
            # Normalize block name if needed
            if normalize_blocks and hasattr(loader, 'normalize_block_name'):
                actual_trigger_block = loader.normalize_block_name(trigger_block, trigger_only_config)
            else:
                actual_trigger_block = trigger_block
            
            # Load trigger-only for each test type
            for test_type in sorted(unique_tests):
                try:
                    trigger_states, _ = loader.load_batch(
                        test_type, trigger_only_config, seeds, 0, actual_trigger_block, False, [layer]
                    )
                    if len(trigger_states) > 0:
                        trigger_states_avg = trigger_states[:, 0, :]  # (n_seeds, hidden_dim)
                        trigger_label = f"TRIGGER_ONLY_{test_type}"
                        all_data = np.vstack([all_data, trigger_states_avg])
                        all_labels.extend([trigger_label] * len(trigger_states_avg))
                        sample_data[trigger_label] = trigger_states_avg
                except:
                    pass  # Silently skip if trigger-only fails
        
        # Add empty state if requested
        if include_empty_state:
            empty_state = np.zeros((1, all_data.shape[1]))
            all_data = np.vstack([all_data, empty_state])
            all_labels.append("EMPTY_STATE")
            sample_data["EMPTY_STATE"] = empty_state
        
        all_layer_data[layer] = {
            'all_data': all_data,
            'all_labels': all_labels,
            'sample_data': sample_data
        }
    
    print("Computing projections for all layers...")
    
    # Compute projections for all layers
    all_projected_data = {}
    
    for layer in layers_to_animate:
        if layer not in all_layer_data:
            continue
        
        layer_info = all_layer_data[layer]
        all_data = layer_info['all_data']
        all_labels = layer_info['all_labels']
        sample_data = layer_info['sample_data']
        
        # Apply projection
        if projection_method.lower() == 'pca':
            projector = PCA(n_components=n_components)
            projected = projector.fit_transform(all_data)
        elif projection_method.lower() == 'tsne':
            n_samples = all_data.shape[0]
            perp = min(perplexity, max(5, n_samples // 4))
            projector = TSNE(n_components=n_components, perplexity=perp, random_state=42)
            projected = projector.fit_transform(all_data)
        
        # Compute centroids
        unique_labels = list(sample_data.keys())
        centroids_original = {}
        for label in unique_labels:
            centroids_original[label] = sample_data[label].mean(axis=0)
        
        centroids_projected = {}
        label_to_indices = {label: [] for label in unique_labels}
        for idx, label in enumerate(all_labels):
            label_to_indices[label].append(idx)
        
        for label, indices in label_to_indices.items():
            centroids_projected[label] = projected[indices].mean(axis=0)
        
        all_projected_data[layer] = {
            'projected': projected,
            'all_labels': all_labels,
            'unique_labels': unique_labels,
            'label_to_indices': label_to_indices,
            'centroids_original': centroids_original,
            'centroids_projected': centroids_projected
        }
    
    # Create figure and animation
    fig, ax = plt.subplots(figsize=figure_size)
    
    # Get consistent color map across all layers
    first_layer_data = all_projected_data[layers_to_animate[0]]
    unique_labels_base = [label.rsplit('_L', 1)[0] if '_L' in label else label 
                          for label in first_layer_data['unique_labels']]
    unique_labels_base = sorted(set(unique_labels_base))
    colors = sns.color_palette("husl", len(unique_labels_base))
    color_map = {label: colors[i] for i, label in enumerate(unique_labels_base)}
    
    def init():
        ax.clear()
        return []
    
    def update(frame_idx):
        ax.clear()
        
        layer = layers_to_animate[frame_idx]
        if layer not in all_projected_data:
            return []
        
        data = all_projected_data[layer]
        projected = data['projected']
        all_labels = data['all_labels']
        unique_labels = data['unique_labels']
        label_to_indices = data['label_to_indices']
        centroids_original = data['centroids_original']
        centroids_projected = data['centroids_projected']
        
        # Map current labels to base colors
        current_color_map = {}
        for label in unique_labels:
            base_label = label.rsplit('_L', 1)[0] if '_L' in label else label
            current_color_map[label] = color_map.get(base_label, colors[0])
        
        # Plot based on visualization style
        if visualization_style == 'scatter':
            for label in unique_labels:
                indices = label_to_indices[label]
                label_projected = projected[indices]
                ax.scatter(label_projected[:, 0], label_projected[:, 1],
                          c=[current_color_map[label]], label=label, alpha=alpha, s=50)
        
        elif visualization_style == 'density':
            for label in unique_labels:
                indices = label_to_indices[label]
                label_projected = projected[indices]
                
                if len(label_projected) < 3:
                    ax.scatter(label_projected[:, 0], label_projected[:, 1],
                              c=[current_color_map[label]], label=label, alpha=alpha, s=50)
                    continue
                
                try:
                    kde = gaussian_kde(label_projected.T)
                    x_min, x_max = label_projected[:, 0].min(), label_projected[:, 0].max()
                    y_min, y_max = label_projected[:, 1].min(), label_projected[:, 1].max()
                    x_range = x_max - x_min
                    y_range = y_max - y_min
                    xx, yy = np.mgrid[x_min-0.2*x_range:x_max+0.2*x_range:100j,
                                      y_min-0.2*y_range:y_max+0.2*y_range:100j]
                    positions = np.vstack([xx.ravel(), yy.ravel()])
                    density = kde(positions).reshape(xx.shape)
                    
                    if density_fill:
                        ax.contourf(xx, yy, density, levels=density_levels,
                                   cmap=sns.light_palette(current_color_map[label], as_cmap=True),
                                   alpha=0.5)
                    ax.contour(xx, yy, density, levels=density_levels,
                              colors=[current_color_map[label]], linewidths=1.5, alpha=0.8)
                    ax.scatter([], [], c=[current_color_map[label]], label=label, s=50)
                except:
                    ax.scatter(label_projected[:, 0], label_projected[:, 1],
                              c=[current_color_map[label]], label=label, alpha=alpha, s=50)
        
        # Add centroids
        if add_centroids:
            for label, centroid in centroids_projected.items():
                if label == "EMPTY_STATE":
                    ax.scatter(centroid[0], centroid[1], c='red', marker='*',
                              s=centroid_size*1.5, linewidths=3, zorder=5)
                elif label.startswith("TRIGGER_ONLY"):
                    ax.scatter(centroid[0], centroid[1], c='blue', marker='D',
                              s=centroid_size*1.2, linewidths=3, zorder=5)
                else:
                    ax.scatter(centroid[0], centroid[1], c='black', marker='x',
                              s=centroid_size, linewidths=3, zorder=5)
                ax.annotate(label, xy=(centroid[0], centroid[1]),
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=8, fontweight='bold')
        
        # Connect centroids
        if connect_centroids and len(centroids_projected) > 1:
            centroid_labels = list(centroids_projected.keys())
            for i in range(len(centroid_labels)):
                for j in range(i + 1, len(centroid_labels)):
                    label1, label2 = centroid_labels[i], centroid_labels[j]
                    
                    if "EMPTY_STATE" in [label1, label2]:
                        line_color = 'green'
                        distance_color = 'darkgreen'
                    elif any(label.startswith("TRIGGER_ONLY") for label in [label1, label2]):
                        line_color = 'blue'
                        distance_color = 'darkblue'
                    else:
                        line_color = 'red'
                        distance_color = 'darkred'
                    
                    x_values = [centroids_projected[label1][0], centroids_projected[label2][0]]
                    y_values = [centroids_projected[label1][1], centroids_projected[label2][1]]
                    ax.plot(x_values, y_values, color=line_color, linestyle='-',
                           alpha=0.3, linewidth=1, zorder=1)
                    
                    if show_distances and label1 in centroids_original and label2 in centroids_original:
                        dist_original = compute_distance(
                            centroids_original[label1],
                            centroids_original[label2],
                            metric=distance_metric
                        )
                        mid_x = (x_values[0] + x_values[1]) / 2
                        mid_y = (y_values[0] + y_values[1]) / 2
                        
                        label_text = f'{dist_original:.3f}' if distance_metric == 'cosine' else f'{dist_original:.1f}'
                        
                        ax.annotate(label_text, xy=(mid_x, mid_y),
                                   fontsize=distance_fontsize, color=distance_color,
                                   ha='center', va='bottom',
                                   bbox=dict(boxstyle='round,pad=0.2',
                                           facecolor='white', alpha=0.8))
        
        # Labels and title
        ax.set_xlabel(f'{projection_method.upper()} Component 1', fontsize=12)
        ax.set_ylabel(f'{projection_method.upper()} Component 2', fontsize=12)
        
        metric_display = 'Cosine Similarity' if distance_metric == 'cosine' else 'L2 Distance'
        title = f'2D {projection_method.upper()} Projection - Layer {layer}\n'
        title += f'Seeds: {len(seeds)}, NAB: {nab}, Metric: {metric_display}'
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        if len(unique_labels) <= 15:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        
        ax.grid(True, alpha=0.3)
        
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
    
    return anim


# Example usage function
def example_with_reverse_tests():
    """Example showing how to use reverse test notation."""
    
    print("\n" + "="*60)
    print("EXAMPLE WITH REVERSE TEST NOTATION")
    print("="*60)
    
    # Assuming loader is already initialized
    from data_management import create_efficient_loader
    loader = create_efficient_loader()
    
    # Define samples mixing regular and reverse tests
    samples = [
        ('A', 'alpha', 'INF1', 32),       # Regular test A
        ('B', 'alpha', 'INF1', 32),       # Regular test B
        ('Brev', 'alpha', 'INF1', 32),    # Reverse test B
        ('K', 'alpha', 'TRI', -1),        # Regular test K, all layers
        ('Krev', 'alpha', 'TRI', -1),     # Reverse test K, all layers
    ]
    
    # Create the plot with L2 distance
    fig = plot_2d_projections(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 52)),
        projection_method='pca',
        visualization_style='scatter',
        add_centroids=True,
        connect_centroids=True,
        show_distances=True,
        distance_metric='l2',  # Default L2 distance
        include_empty_state=True,
        figure_size=(16, 12),
        save_path='./plots/example_with_reverse.png',
    )
    
    plt.show()
    
    return fig


def example_with_cosine_similarity():
    """Example showing how to use cosine similarity instead of L2 distance."""
    
    print("\n" + "="*60)
    print("EXAMPLE WITH COSINE SIMILARITY")
    print("="*60)
    
    from data_management import create_efficient_loader
    loader = create_efficient_loader()
    
    # Define samples
    samples = [
        ('A', 'alpha', 'TRI', 32),
        ('B', 'alpha', 'TRI', 32),
        ('Brev', 'alpha', 'TRI', 32),
        ('K', 'alpha', 'TRI', 32),
    ]
    
    # Create plot with cosine similarity
    fig = plot_2d_projections(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 162)),
        projection_method='pca',
        visualization_style='density',
        add_centroids=True,
        connect_centroids=True,
        show_distances=True,
        distance_metric='cosine',  # Use cosine similarity
        include_empty_state=True,
        figure_size=(16, 12),
        save_path='./plots/example_with_cosine.png',
        density_fill=False,
    )
    
    plt.show()
    
    return fig


def example_gif_animation():
    """Example creating an animated gif across layers."""
    
    print("\n" + "="*60)
    print("EXAMPLE GIF ANIMATION ACROSS LAYERS")
    print("="*60)
    
    from data_management import create_efficient_loader
    loader = create_efficient_loader()
    
    # Layer specifications are ignored in gif mode
    samples = [
        ('A', 'alpha', 'TRI', 0),      # Layer ignored
        ('B', 'alpha', 'TRI', 0),      # Layer ignored
        ('Brev', 'alpha', 'TRI', 0),   # Layer ignored
    ]
    
    anim = plot_2d_projections(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 52)),
        projection_method='pca',
        visualization_style='scatter',
        add_centroids=True,
        connect_centroids=True,
        show_distances=True,
        distance_metric='l2',  # Can also use 'cosine'
        include_empty_state=True,
        figure_size=(14, 10),
        save_path='./plots/2d_projection_animation.gif',
        gif_mode=True,  # Enable gif mode
        gif_duration=5.0,  # 5 second animation
        gif_layer_range=(0, 63),  # All layers
    )
    
    return anim


def example_all_features():
    """Example showing all new features combined."""
    
    print("\n" + "="*60)
    print("EXAMPLE WITH ALL NEW FEATURES")
    print("="*60)
    
    from data_management import create_efficient_loader
    loader = create_efficient_loader()
    
    # Combining all features:
    # - Reverse tests (Brev, Krev)
    # - Layer -1 for averaging all layers
    # - Mixed layer specifications
    # - Cosine similarity metric
    samples = [
        ('A', 'alpha', 'TRI', -1),        # All layers averaged
        ('B', 'alpha', 'TRI', 32),        # Single layer
        ('Brev', 'alpha', 'TRI', 32),     # Reverse B, single layer
        ('K', 'alpha', 'DIS6', (30, 35)), # Layer range
        ('Krev', 'alpha', 'DIS6', -1),    # Reverse K, all layers
    ]
    
    # Create plot with density contours and cosine similarity
    fig = plot_2d_projections(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 52)),
        projection_method='tsne',
        visualization_style='density',  # Density contours
        add_centroids=True,
        connect_centroids=True,
        show_distances=True,
        distance_metric='cosine',  # Use cosine similarity
        include_empty_state=True,  # Green lines to empty state
        figure_size=(18, 14),
        save_path='./plots/all_features_demo.png',
        density_levels=8,
        density_fill=True,
    )
    
    return fig


def example_with_trigger_only():
    """Example showing how to include trigger-only state."""
    
    print("\n" + "="*60)
    print("EXAMPLE WITH TRIGGER-ONLY STATE")
    print("="*60)
    
    from data_management import create_efficient_loader
    loader = create_efficient_loader()
    
    # Define samples
    samples = [
        ('A', 'alpha', 'TRI', 32),
        ('B', 'alpha', 'TRI', 32),
        ('K', 'alpha', 'TRI', 32),
        ('F', 'alpha', 'TRI', 32),
    ]
    
    # Create plot with trigger-only state and cosine similarity
    fig = plot_2d_projections(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 162)),
        projection_method='pca',
        visualization_style='density',
        add_centroids=True,
        connect_centroids=True,
        show_distances=True,
        distance_metric='cosine',  # Use cosine similarity
        include_trigger_only=True,  # Include trigger-only states (auto-detected per test)
        trigger_only_config='alpha',  # Use alpha config
        include_empty_state=False,
        figure_size=(16, 12),
        save_path='./plots/example_with_trigger_only.png',
        density_fill=False,
    )
    
    plt.show()
    
    return fig


def example_comparison_l2_vs_cosine():
    """Example comparing L2 distance vs cosine similarity side-by-side."""
    
    print("\n" + "="*60)
    print("EXAMPLE: L2 DISTANCE VS COSINE SIMILARITY COMPARISON")
    print("="*60)
    
    from data_management import create_efficient_loader
    loader = create_efficient_loader()
    
    samples = [
        ('A', 'alpha', 'TRI', 32),
        ('B', 'alpha', 'TRI', 32),
        ('K', 'alpha', 'TRI', 32),
    ]
    
    # Create plot with L2 distance
    print("\n--- Creating plot with L2 distance ---")
    fig1 = plot_2d_projections(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 162)),
        projection_method='pca',
        visualization_style='scatter',
        add_centroids=True,
        connect_centroids=True,
        show_distances=True,
        distance_metric='l2',
        include_empty_state=True,
        figure_size=(12, 10),
        save_path='./plots/comparison_l2.png',
    )
    
    # Create plot with cosine similarity
    print("\n--- Creating plot with cosine similarity ---")
    fig2 = plot_2d_projections(
        loader=loader,
        samples=samples,
        seeds=list(range(42, 162)),
        projection_method='pca',
        visualization_style='scatter',
        add_centroids=True,
        connect_centroids=True,
        show_distances=True,
        distance_metric='cosine',
        include_empty_state=True,
        figure_size=(12, 10),
        save_path='./plots/comparison_cosine.png',
    )
    
    plt.show()
    
    return fig1, fig2


# Uncomment to run examples:
# fig = example_with_reverse_tests()
# fig = example_with_cosine_similarity()
# fig = example_all_features()
# fig = example_with_trigger_only()
# anim = example_gif_animation()
# fig1, fig2 = example_comparison_l2_vs_cosine()