"""
Hidden States Analysis Package
==============================

Tools for analyzing partial amnesia in Mamba model hidden states.

Modules:
--------
- verify_files: Check that all required hidden state .npz files exist.
- data_management: Efficient data loading without loading all into memory.
- plot_2d_projections: 2D visualization of hidden states (PCA, t-SNE).
- plot_temporal_evolution: Temporal evolution and norm tracking.
- analyze_amnesia: Main orchestration script.

Typical import:
---------------
from roboa.hidden_states_analysis import create_efficient_loader
"""

from .data_management import *
from .plot_2d_projections import *
from .plot_temporal_evolution import *
from .verify_files import *

__all__ = [
    'analyze_data_requirements',
    'create_efficient_loader',
    'verify_hidden_states_files',
    'plot_2d_projections',
    'example_with_reverse_tests',
    'example_with_cosine_similarity',
    'example_gif_animation',
    'example_all_features',
    'example_with_trigger_only',
    'example_comparison_l2_vs_cosine',
    'plot_temporal_evolution',
    'example_temporal_evolution',
    'example_temporal_all_layers',
    'example_temporal_gif_adaptive',
    'example_temporal_gif_log',
]