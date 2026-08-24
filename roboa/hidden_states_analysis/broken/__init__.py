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

from .data_management import create_efficient_loader, analyze_data_requirements
from .verify_files import verify_hidden_states_files, check_file_structure, verify_and_analyze
from .plot_2d_projections import (
    compute_distance,
    plot_2d_projections,
    plot_single_block,
    compare_blocks
)
from .plot_temporal_evolution import (
    compute_information_metrics,
    plot_temporal_evolution,
    plot_layer_evolution,
    plot_test_comparison
)

__all__ = [
    # Data management
    'create_efficient_loader',
    'analyze_data_requirements',
    # File verification
    'verify_hidden_states_files',
    'check_file_structure',
    'verify_and_analyze',
    # 2D projections
    'compute_distance',
    'plot_2d_projections',
    'plot_single_block',
    'compare_blocks',
    # Temporal evolution
    'compute_information_metrics',
    'plot_temporal_evolution',
    'plot_layer_evolution',
    'plot_test_comparison',
]