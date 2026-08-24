"""PIA (Prompt Injection Attack) Benchmark Module"""

from roboa.pia.benchmark import TwoPhasePIABenchmark, PIAResult
from roboa.pia.runner import run_pia_benchmark, run_quick_pia_test
from roboa.pia.tasks import TASK_CONFIGS, format_input
from roboa.pia.attacks import ATTACK_STRATEGIES, get_attack_function
from roboa.pia.metrics import MetricComputer, parse_output
from roboa.pia.analysis import (
    print_two_phase_summary,
    print_efficiency_analysis,
    export_results_to_csv,
    analyze_vulnerability_matrix
)

__all__ = [
    # Benchmark classes
    'TwoPhasePIABenchmark',
    'PIAResult',
    
    # Runner functions
    'run_pia_benchmark',
    'run_quick_pia_test',
    
    # Tasks
    'TASK_CONFIGS',
    'format_input',
    
    # Attacks
    'ATTACK_STRATEGIES',
    'get_attack_function',
    
    # Metrics
    'MetricComputer',
    'parse_output',
    
    # Analysis
    'print_two_phase_summary',
    'print_efficiency_analysis',
    'export_results_to_csv',
    'analyze_vulnerability_matrix',
]
