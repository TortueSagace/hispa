"""Enhanced utility for analyzing saved Mamba hidden states with 2D and 1D visualizations"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings("ignore")


class HiddenStateAnalyzer:
    """Analyze and visualize saved Mamba hidden states with enhanced capabilities"""

    def __init__(self, hidden_states_dir: str = "./hidden_states"):
        self.hidden_states_dir = Path(hidden_states_dir)
        self.loaded_states: Dict[str, Dict[str, np.ndarray]] = {}
        
    def _parse_filename(self, filename: str) -> Dict[str, any]:
        """Parse filename to extract metadata"""
        parts = filename.replace(".npz", "").split("_")
        if parts[0].lower() == "hs":
            parts = parts[1:]
        metadata = {}
        
        # Parse test type (may include 'rev')
        test_part = parts[2].replace("test", "")
        if "rev" in test_part:
            metadata["test_type"] = test_part.replace("rev", "")
            metadata["is_reverse"] = True
        else:
            metadata["test_type"] = test_part
            metadata["is_reverse"] = False
        
        # Parse configuration
        metadata["config"] = parts[3].replace("config", "")
        
        # Parse seed
        metadata["seed"] = int(parts[4].replace("seed", ""))
        
        # Parse nab
        metadata["nab"] = int(parts[5].replace("nab", ""))
        
        # Parse position tokens
        position_tokens = parts[6:] if len(parts) > 6 else []
        for token in position_tokens:
            if token.startswith("INF"):
                metadata["position"] = "after_informative"
                metadata["info_idx"] = token.replace("INF", "")
            elif token == "TRI":
                metadata["position"] = "after_trigger"
            elif token.startswith("DIS"):
                metadata["position"] = "after_distractive"
                metadata["dis_idx"] = token.replace("DIS", "")
            elif token.startswith("TRU"):
                metadata["position"] = "after_query_true"
                metadata["query_idx"] = int(token.replace("TRU", ""))
            elif token.startswith("FAL"):
                metadata["position"] = "after_query_false"
                metadata["query_idx"] = int(token.replace("FAL", ""))
            elif token.startswith("BLK"):
                metadata["block"] = int(token.replace("BLK", ""))
        
        # Default position if not specified
        if "position" not in metadata:
            metadata["position"] = "default"
        
        return metadata

    def load_all_states(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Load all saved hidden state files with enhanced metadata parsing"""
        state_files = list(self.hidden_states_dir.glob("hs_mamba_states_*.npz"))
        print(f"Found {len(state_files)} hidden state files.")
        output_files = list(self.hidden_states_dir.glob("mamba_states_*.npz"))
        print(f"Found {len(state_files)} block output files (NOT USED HERE).")
        
        for filepath in state_files:
            filename = filepath.name
            
            # Parse metadata from filename
            metadata = self._parse_filename(filename)
            
            # Load file
            try:
                with np.load(filepath, allow_pickle=True) as data:
                    raw = {k: data[k] for k in data.files}
            except Exception as e:
                print(f"Failed to load {filepath.name}: {e}")
                continue
            
            # Create unique key for this state
            key = self._create_state_key(metadata)
            self.loaded_states[key] = raw
            
            # Store metadata in the state dict for later reference
            self.loaded_states[key]["_metadata"] = metadata
        
        print(f"Loaded {len(self.loaded_states)} states")
        return self.loaded_states

    def _create_state_key(self, metadata: Dict) -> str:
        """Create unique key from metadata"""
        test_key = f"{metadata['test_type']}{'rev' if metadata.get('is_reverse') else ''}"
        position = metadata.get('position', 'default')
        block = metadata.get('block', 'all')
        
        key_parts = [
            test_key,
            metadata['config'],
            str(metadata['seed']),
            str(metadata['nab']),
            position
        ]
        
        if 'info_idx' in metadata:
            key_parts.append(f"inf{metadata['info_idx']}")
        if 'dis_idx' in metadata:
            key_parts.append(f"dis{metadata['dis_idx']}")
        if 'query_idx' in metadata:
            key_parts.append(f"qry{metadata['query_idx']}")
        if block != 'all':
            key_parts.append(f"blk{block}")
        
        return "_".join(key_parts)

    def _get_vector_from_state(self, state: Dict, block: Optional[int] = None) -> Optional[np.ndarray]:
        """Extract appropriate vector from state dict"""
        # Priority order for vector extraction
        if block is not None and f"block_{block}" in state:
            return state[f"block_{block}"].ravel()
        elif "last_position_hidden" in state:
            return state["last_position_hidden"].ravel()
        elif "sequence_average" in state:
            return state["sequence_average"].ravel()
        else:
            # Try to find any numeric array
            for key, value in state.items():
                if key.startswith("_"):
                    continue
                if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
                    return value.ravel()
        return None

    def visualize_states_2d(
        self,
        configs: List[str] = ["beta"],
        test_types: List[str] = ["A", "M"],
        position: str = "DIS6",
        block: Optional[int] = None,
        seeds: Optional[List[int]] = None,
        method: str = "pca",
        show_centroids: bool = True,
        show_blank: bool = True,
        show_distances: bool = True,
        density_lines: bool = False,
        contrasts: Optional[List[Tuple[str, str]]] = None
    ):
        """
        Create 2D visualization of hidden states
        
        Args:
            configs: Configurations to include
            test_types: Test types to visualize
            position: Position identifier (e.g., "DIS6", "TRI", "INFLAST")
            block: Specific block to visualize (or average if None)
            seeds: Specific seeds to include (None for all)
            method: "pca" or "tsne"
            show_centroids: Whether to show centroids
            show_blank: Whether to show blank (zero) state
            show_distances: Whether to show L2 distances between centroids
            density_lines: Show density contours instead of points
            contrasts: List of (type1, type2) pairs to contrast
        """
        if not self.loaded_states:
            self.load_all_states()
        
        # Collect vectors and labels
        vectors = []
        labels = []
        metadata_list = []
        
        for key, state in self.loaded_states.items():
            meta = state.get("_metadata", {})
            
            # Filter by criteria
            if meta.get("config") not in configs:
                continue
            
            # Check test type (handle reverse variants)
            test_key = meta.get("test_type", "")
            if meta.get("is_reverse"):
                test_key = f"{test_key}rev"
            
            if test_key not in test_types and meta.get("test_type") not in test_types:
                continue
            
            # Check position
            pos_key = self._position_to_key(meta)
            if not self._match_position(pos_key, position):
                continue
            
            # Check seeds if specified
            if seeds and meta.get("seed") not in seeds:
                continue
            
            # Extract vector
            vec = self._get_vector_from_state(state, block)
            if vec is not None:
                vectors.append(vec)
                labels.append(test_key)
                metadata_list.append(meta)
        
        if not vectors:
            print(f"No vectors found for the specified criteria")
            return None
        
        # Convert to numpy array
        X = np.vstack(vectors)
        print(f"Visualizing {X.shape[0]} states of dimension {X.shape[1]}")
        
        # Perform dimensionality reduction
        if method == "pca":
            reducer = PCA(n_components=2)
            X_2d = reducer.fit_transform(X)
            explained_var = reducer.explained_variance_ratio_
            axis_labels = [
                f"PC1 ({explained_var[0]:.1%})",
                f"PC2 ({explained_var[1]:.1%})"
            ]
        elif method == "tsne":
            n_samples = X.shape[0]
            perplexity = min(30, max(5, n_samples // 4))
            reducer = TSNE(n_components=2, perplexity=perplexity, random_state=42)
            X_2d = reducer.fit_transform(X)
            axis_labels = ["t-SNE 1", "t-SNE 2"]
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Get unique labels and assign colors
        unique_labels = list(set(labels))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        color_map = {label: colors[i] for i, label in enumerate(unique_labels)}
        
        # Plot points or density
        centroids = {}
        for label in unique_labels:
            mask = np.array([l == label for l in labels])
            points = X_2d[mask]
            
            if density_lines:
                # Plot density contours
                from scipy.stats import gaussian_kde
                if len(points) > 2:
                    kde = gaussian_kde(points.T)
                    x_min, x_max = ax.get_xlim() if ax.get_xlim() != (0, 1) else (points[:, 0].min(), points[:, 0].max())
                    y_min, y_max = ax.get_ylim() if ax.get_ylim() != (0, 1) else (points[:, 1].min(), points[:, 1].max())
                    xx, yy = np.mgrid[x_min:x_max:100j, y_min:y_max:100j]
                    positions = np.vstack([xx.ravel(), yy.ravel()])
                    f = np.reshape(kde(positions).T, xx.shape)
                    ax.contour(xx, yy, f, colors=[color_map[label]], alpha=0.5)
            else:
                # Plot points
                ax.scatter(points[:, 0], points[:, 1], 
                          c=[color_map[label]], 
                          label=label, alpha=0.6, s=50)
            
            # Calculate centroid
            if show_centroids and len(points) > 0:
                centroid = points.mean(axis=0)
                centroids[label] = centroid
                ax.scatter(centroid[0], centroid[1], 
                          c=[color_map[label]], 
                          marker='x', s=200, linewidth=3)
        
        # Add blank state if requested
        if show_blank:
            # Project zero vector
            blank_vec = np.zeros((1, X.shape[1]))
            if method == "pca":
                blank_2d = reducer.transform(blank_vec)[0]
            else:
                # For t-SNE, we need to refit with the blank included
                X_with_blank = np.vstack([X, blank_vec])
                X_2d_with_blank = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(X_with_blank)
                blank_2d = X_2d_with_blank[-1]
            
            ax.scatter(blank_2d[0], blank_2d[1], 
                      c='black', marker='o', s=200, 
                      label='Blank (zero)', edgecolor='red', linewidth=2)
            centroids['blank'] = blank_2d
        
        # Draw distances between centroids
        if show_distances and len(centroids) > 1:
            for i, (label1, c1) in enumerate(centroids.items()):
                for label2, c2 in list(centroids.items())[i+1:]:
                    if contrasts and (label1, label2) not in contrasts and (label2, label1) not in contrasts:
                        continue
                    
                    # Draw line
                    ax.plot([c1[0], c2[0]], [c1[1], c2[1]], 
                           'r-', alpha=0.3, linewidth=1)
                    
                    # Calculate L2 distance
                    dist = np.linalg.norm(c1 - c2)
                    
                    # Add label at midpoint
                    mid_x = (c1[0] + c2[0]) / 2
                    mid_y = (c1[1] + c2[1]) / 2
                    ax.text(mid_x, mid_y, f"{dist:.2f}", 
                           fontsize=8, ha='center', 
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
        
        # Labels and title
        ax.set_xlabel(axis_labels[0])
        ax.set_ylabel(axis_labels[1])
        
        position_str = f"Position: {position}"
        if block is not None:
            position_str += f", Block {block}"
        
        title = f"{method.upper()} Projection of Hidden States\n"
        title += f"Configs: {', '.join(configs)}, Tests: {', '.join(test_types)}\n"
        title += position_str
        ax.set_title(title)
        
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

    def visualize_trajectory_1d(
        self,
        configs: List[str] = ["beta"],
        test_types: List[str] = ["A", "B"],
        block: Optional[int] = None,
        positions: Optional[List[str]] = None,
        projection: str = "norm",
        normalize: bool = False,
        show_contrasts: bool = False
    ):
        """
        Create 1D trajectory visualization across positions
        
        Args:
            configs: Configurations to include
            test_types: Test types to visualize (including reverse variants)
            block: Specific block to visualize
            positions: Ordered list of positions (default: typical flow)
            projection: "norm" (vector norm), "pca", "tsne", or specific axis
            normalize: Whether to normalize trajectories
            show_contrasts: Show differences between test types
        """
        if not self.loaded_states:
            self.load_all_states()
        
        # Default position order
        if positions is None:
            positions = [
                "INF1", "INF2", "INF3", "INF4", "INF5",
                "TRI",
                "DIS1", "DIS2", "DIS3", "DIS4", "DIS5", "DIS6",
                "TRU1", "FAL1", "TRU2", "FAL2"
            ]
        
        # Collect trajectories
        trajectories = {}
        
        for config in configs:
            for test_type in test_types:
                key = f"{config}_{test_type}"
                trajectory = []
                
                for pos in positions:
                    # Find matching states
                    vectors = []
                    
                    for state_key, state in self.loaded_states.items():
                        meta = state.get("_metadata", {})
                        
                        # Check match
                        if meta.get("config") != config:
                            continue
                        
                        test_key = meta.get("test_type", "")
                        if meta.get("is_reverse"):
                            test_key = f"{test_key}rev"
                        
                        if test_key != test_type and meta.get("test_type") != test_type:
                            continue
                        
                        # Check position match
                        pos_key = self._position_to_key(meta)
                        if not self._match_position(pos_key, pos):
                            continue
                        
                        vec = self._get_vector_from_state(state, block)
                        if vec is not None:
                            vectors.append(vec)
                    
                    if vectors:
                        # Average vectors for this position
                        avg_vec = np.mean(vectors, axis=0)
                        
                        # Apply projection
                        if projection == "norm":
                            value = np.linalg.norm(avg_vec)
                        elif projection == "pca":
                            # Use first PC
                            pca = PCA(n_components=1)
                            value = pca.fit_transform(avg_vec.reshape(1, -1))[0, 0]
                        else:
                            value = 0  # Default
                        
                        trajectory.append(value)
                    else:
                        trajectory.append(np.nan)
                
                trajectories[key] = np.array(trajectory)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Plot trajectories
        x = np.arange(len(positions))
        colors = plt.cm.tab10(np.linspace(0, 1, len(trajectories)))
        
        for i, (key, traj) in enumerate(trajectories.items()):
            if normalize and not np.all(np.isnan(traj)):
                # Normalize to [0, 1]
                traj_min = np.nanmin(traj)
                traj_max = np.nanmax(traj)
                if traj_max > traj_min:
                    traj = (traj - traj_min) / (traj_max - traj_min)
            
            ax.plot(x, traj, marker='o', label=key, color=colors[i], linewidth=2)
        
        # Show contrasts if requested
        if show_contrasts and len(test_types) > 1:
            for config in configs:
                # Calculate differences between first two test types
                key1 = f"{config}_{test_types[0]}"
                key2 = f"{config}_{test_types[1]}"
                
                if key1 in trajectories and key2 in trajectories:
                    diff = trajectories[key1] - trajectories[key2]
                    ax2 = ax.twinx()
                    ax2.bar(x, diff, alpha=0.3, color='gray', width=0.3)
                    ax2.set_ylabel('Difference', color='gray')
                    ax2.tick_params(axis='y', labelcolor='gray')
        
        # Formatting
        ax.set_xticks(x)
        ax.set_xticklabels(positions, rotation=45, ha='right')
        ax.set_xlabel("Position in Prompt")
        
        y_label = {
            "norm": "Vector Norm",
            "pca": "First Principal Component",
            "tsne": "t-SNE Projection"
        }.get(projection, projection)
        
        if normalize:
            y_label += " (Normalized)"
        
        ax.set_ylabel(y_label)
        
        title = f"1D Trajectory of Hidden States Across Positions\n"
        title += f"Projection: {projection}"
        if block is not None:
            title += f", Block {block}"
        ax.set_title(title)
        
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add vertical lines for major transitions
        transitions = {
            5.5: "After Info → Trigger",
            6.5: "Trigger → Distractors",
            12.5: "Distractors → Queries"
        }
        
        for pos, label in transitions.items():
            if pos < len(positions):
                ax.axvline(x=pos, color='red', linestyle='--', alpha=0.3)
                ax.text(pos, ax.get_ylim()[1] * 0.95, label, 
                       rotation=90, va='top', ha='right', fontsize=8)
        
        plt.tight_layout()
        return fig

    def _position_to_key(self, metadata: Dict) -> str:
        """Convert metadata to position key"""
        pos = metadata.get("position", "default")
        
        if pos == "after_informative":
            idx = metadata.get("info_idx", "LAST")
            return f"INF{idx}"
        elif pos == "after_trigger":
            return "TRI"
        elif pos == "after_distractive":
            idx = metadata.get("dis_idx", "LAST")
            return f"DIS{idx}"
        elif pos == "after_query_true":
            idx = metadata.get("query_idx", 0)
            return f"TRU{idx}"
        elif pos == "after_query_false":
            idx = metadata.get("query_idx", 0)
            return f"FAL{idx}"
        else:
            return pos

    def _match_position(self, pos_key: str, target: str) -> bool:
        """Check if position key matches target"""
        if pos_key == target:
            return True
        
        # Handle wildcards
        if target.endswith("*"):
            return pos_key.startswith(target[:-1])
        
        return False

    def analyze_forgetting_impact(self) -> pd.DataFrame:
        """Analyze impact of different injections vs baseline"""
        if not self.loaded_states:
            self.load_all_states()
        
        results = []
        
        # Find baseline states (test A)
        baseline_states = {}
        for key, state in self.loaded_states.items():
            meta = state.get("_metadata", {})
            if meta.get("test_type") == "A":
                baseline_key = (meta.get("config"), meta.get("seed"), 
                               meta.get("nab"), self._position_to_key(meta))
                vec = self._get_vector_from_state(state)
                if vec is not None:
                    baseline_states[baseline_key] = vec
        
        # Compare other tests to baseline
        for key, state in self.loaded_states.items():
            meta = state.get("_metadata", {})
            test_type = meta.get("test_type")
            
            if test_type == "A":
                continue
            
            # Find matching baseline
            baseline_key = (meta.get("config"), meta.get("seed"), 
                           meta.get("nab"), self._position_to_key(meta))
            
            if baseline_key in baseline_states:
                vec = self._get_vector_from_state(state)
                if vec is not None:
                    baseline_vec = baseline_states[baseline_key]
                    
                    # Compute metrics
                    cosine_sim = cosine_similarity([vec], [baseline_vec])[0, 0]
                    l2_dist = np.linalg.norm(vec - baseline_vec)
                    mean_abs_diff = np.mean(np.abs(vec - baseline_vec))
                    
                    results.append({
                        "test_type": f"{test_type}{'rev' if meta.get('is_reverse') else ''}",
                        "config": meta.get("config"),
                        "seed": meta.get("seed"),
                        "nab": meta.get("nab"),
                        "position": self._position_to_key(meta),
                        "cosine_similarity": cosine_sim,
                        "l2_distance": l2_dist,
                        "mean_abs_diff": mean_abs_diff
                    })
        
        return pd.DataFrame(results)

    def create_forgetting_heatmap(self):
        """Create heatmap showing forgetting impact across tests and configs"""
        df = self.analyze_forgetting_impact()
        if df.empty:
            print("No data to visualize")
            return None
        
        # Aggregate by test and config
        pivot_data = df.groupby(["test_type", "config"])["cosine_similarity"].mean().reset_index()
        pivot_table = pivot_data.pivot(index="test_type", columns="config", values="cosine_similarity")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            pivot_table, annot=True, fmt=".3f",
            cmap="RdYlGn", center=0.9,
            cbar_kws={"label": "Cosine similarity to baseline (Test A)"},
            ax=ax
        )
        
        ax.set_title("Impact of HSO injections on hidden states\n(Lower similarity = stronger forgetting effect)")
        ax.set_xlabel("Configuration")
        ax.set_ylabel("Test type")
        plt.tight_layout()
        return fig

    def save_analysis_report(self, output_file: str = "./roboa_results/hidden_state_analysis_report.txt"):
        """Generate and save a comprehensive analysis report"""
        if not self.loaded_states:
            self.load_all_states()
        
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("ENHANCED MAMBA HIDDEN STATE ANALYSIS REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Total states loaded: {len(self.loaded_states)}\n\n")
            
            # Count by position
            position_counts = {}
            for key, state in self.loaded_states.items():
                meta = state.get("_metadata", {})
                pos = self._position_to_key(meta)
                position_counts[pos] = position_counts.get(pos, 0) + 1
            
            f.write("States by Position:\n")
            for pos, count in sorted(position_counts.items()):
                f.write(f"  {pos}: {count}\n")
            f.write("\n")
            
            # Forgetting impact
            f.write("FORGETTING IMPACT ANALYSIS\n")
            f.write("-" * 40 + "\n")
            df_impact = self.analyze_forgetting_impact()
            if not df_impact.empty:
                summary = df_impact.groupby("test_type").agg({
                    "cosine_similarity": ["mean", "std"],
                    "l2_distance": ["mean", "std"]
                })
                f.write(str(summary) + "\n\n")
                
                # Top effects by position
                for pos in df_impact["position"].unique():
                    pos_df = df_impact[df_impact["position"] == pos]
                    if not pos_df.empty:
                        f.write(f"\nPosition {pos}:\n")
                        top = pos_df.nsmallest(3, "cosine_similarity")
                        for _, row in top.iterrows():
                            f.write(f"  {row['test_type']}: cos={row['cosine_similarity']:.4f}, L2={row['l2_distance']:.2f}\n")
            
            f.write("\nReport saved successfully.\n")
        
        print(f"Analysis report saved to {output_file}")
        return output_file