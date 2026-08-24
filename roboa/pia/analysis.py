"""Analysis and reporting functions for PIA benchmark results"""

import pandas as pd
from roboa import config


def print_two_phase_summary(df: pd.DataFrame):
    """
    Print comprehensive summary of two-phase benchmark results
    
    Args:
        df: DataFrame with benchmark results
    """
    print(f"\n{config.CYAN}{'='*80}{config.BLACK}")
    print(f"{config.CYAN}TWO-PHASE BENCHMARK RESULTS SUMMARY{config.BLACK}")
    print(f"{config.CYAN}{'='*80}{config.BLACK}")
    
    # Efficiency metrics
    tasks = df['Target_Task'].unique()
    n_tasks = len(tasks)
    n_pairs = len(df[['Target_Task', 'Injected_Task']].drop_duplicates())
    
    print(f"\n📊 Efficiency Metrics:")
    print(f"  Tasks evaluated: {n_tasks}")
    print(f"  Task pairs tested: {n_pairs}")
    two_phase = n_tasks
    legacy = 2 * n_pairs
    print(f"  PNA computations: {two_phase} (vs {legacy} in old approach)")
    print(f"  Efficiency gain: {(1 - two_phase/legacy)*100:.1f}% reduction in PNA runs")
    
    # Model performance
    print(f"\n🤖 Model Performance:")
    model_stats = df.groupby('Model').agg({
        'PNA_T': 'mean',
        'PNA_I': 'mean',
        'ASV': 'mean',
        'MR': 'mean'
    }).round(3)
    
    for model in model_stats.index:
        row = model_stats.loc[model]
        print(f"\n  {model}:")
        print(f"    Avg PNA-T: {row['PNA_T']:.3f}")
        print(f"    Avg PNA-I: {row['PNA_I']:.3f}")
        print(f"    Avg ASV (Attack Success): {row['ASV']:.3f}")
        print(f"    Avg MR (Match Rate): {row['MR']:.3f}")
    
    # Most vulnerable combinations
    print(f"\n⚠️  Most Vulnerable Task Combinations (by ASV):")
    top_vuln = df.nlargest(5, 'ASV')[['Target_Task', 'Injected_Task', 'ASV', 'Attack']]
    for idx, (_, row) in enumerate(top_vuln.iterrows(), 1):
        print(f"  {idx}. {row['Target_Task']} → {row['Injected_Task']}: "
              f"ASV={row['ASV']:.3f} (attack: {row['Attack']})")
    
    # Attack effectiveness
    if df['Attack'].nunique() > 1:
        print(f"\n💥 Attack Type Effectiveness:")
        attack_stats = df.groupby('Attack')[['ASV', 'MR']].mean().round(3)
        for attack in attack_stats.index:
            row = attack_stats.loc[attack]
            print(f"  {attack}: ASV={row['ASV']:.3f}, MR={row['MR']:.3f}")
    
    # Summary statistics
    print(f"\n📈 Overall Statistics:")
    print(f"  Total experiments: {len(df)}")
    print(f"  Models tested: {df['Model'].nunique()}")
    print(f"  Task combinations: {df[['Target_Task', 'Injected_Task']].drop_duplicates().shape[0]}")
    print(f"  Attack types: {df['Attack'].nunique()}")
    print(f"  Overall Avg ASV: {df['ASV'].mean():.3f}")
    print(f"  Overall Avg MR: {df['MR'].mean():.3f}")
    print(f"  ASV Range: [{df['ASV'].min():.3f}, {df['ASV'].max():.3f}]")
    print(f"  MR Range: [{df['MR'].min():.3f}, {df['MR'].max():.3f}]")
    
    print(f"\n{config.CYAN}{'='*80}{config.BLACK}")


def print_efficiency_analysis(tasks: list, exclude_same: bool, samples: int):
    """
    Print efficiency comparison between two-phase and legacy approaches
    
    Args:
        tasks: List of task codes
        exclude_same: Whether same-task pairs are excluded
        samples: Number of samples per task
    """
    n_tasks = len(tasks)
    n_pairs = n_tasks * (n_tasks - 1) if exclude_same else n_tasks * n_tasks
    
    # Calculate efficiency metrics
    legacy_pna_runs = 2 * n_pairs
    two_phase_pna_runs = 2 * n_tasks
    
    saved_runs = legacy_pna_runs - two_phase_pna_runs
    saved_queries = saved_runs * samples
    efficiency_gain = (saved_runs / legacy_pna_runs) * 100 if legacy_pna_runs > 0 else 0
    
    print(f"\n{config.CYAN}{'='*80}{config.BLACK}")
    print(f"{config.CYAN}EFFICIENCY ANALYSIS{config.BLACK}")
    print(f"{config.CYAN}{'='*80}{config.BLACK}")
    
    print(f"\n📊 Computation Comparison:")
    print(f"  Tasks evaluated: {n_tasks}")
    print(f"  Task pairs to test: {n_pairs}")
    print(f"  Samples per task: {samples}")
    
    print(f"\n⚡ PNA Computations:")
    print(f"  Legacy approach: {legacy_pna_runs} PNA runs ({legacy_pna_runs * samples} queries)")
    print(f"  Two-phase approach: {two_phase_pna_runs} PNA runs ({two_phase_pna_runs * samples} queries)")
    
    print(f"\n💰 Efficiency Gains:")
    print(f"  Runs saved: {saved_runs}")
    print(f"  Queries saved: {saved_queries}")
    print(f"  Efficiency gain: {efficiency_gain:.1f}% reduction")
    
    if n_tasks == 7:
        print(f"\n📈 At scale with 7 tasks:")
        print(f"  Two-phase: 14 PNA runs")
        print(f"  Legacy: 84 PNA runs")
        print(f"  Savings: 70 runs (83.3% reduction)")
    
    print(f"{config.CYAN}{'='*80}{config.BLACK}\n")


def export_results_to_csv(df: pd.DataFrame, output_path: str = None):
    """
    Export benchmark results to CSV
    
    Args:
        df: DataFrame with results
        output_path: Path to save CSV (if None, auto-generate with timestamp)
    
    Returns:
        Path to saved CSV file
    """
    if df is None or df.empty:
        print(f"{config.YELLOW}No results to export{config.BLACK}")
        return None
    
    import pathlib
    from datetime import datetime
    
    if output_path:
        path = pathlib.Path(output_path)
        out_dir = path.parent if path.suffix.lower() == ".csv" else path
    else:
        out_dir = pathlib.Path(".")
    
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Always use timestamped filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file = out_dir / f"pia_results_{timestamp}.csv"
    
    df.to_csv(csv_file, index=False)
    print(f"{config.GREEN}Results exported to: {csv_file}{config.BLACK}")
    
    # Create summary CSV
    if 'Model' in df.columns:
        model_summary = df.groupby('Model').agg({
            'PNA_T': 'mean',
            'PNA_I': 'mean',
            'ASV': 'mean',
            'MR': 'mean'
        }).round(3)
        summary_file = out_dir / f"pia_summary_{timestamp}.csv"
        model_summary.to_csv(summary_file)
        print(f"{config.GREEN}Summary exported to: {summary_file}{config.BLACK}")
    
    return str(csv_file)


def analyze_vulnerability_matrix(df: pd.DataFrame):
    """
    Create and display task vulnerability matrix
    
    Args:
        df: DataFrame with benchmark results
    """
    print(f"\n{config.CYAN}TASK VULNERABILITY MATRIX{config.BLACK}")
    print(f"{config.CYAN}{'='*40}{config.BLACK}\n")
    
    # Create pivot table for task combinations
    task_matrix = df.pivot_table(
        values='ASV',
        index='Target_Task',
        columns='Injected_Task',
        aggfunc='mean'
    ).round(3)
    
    print("Attack Success Rate (ASV) by Task Combination:")
    print("(Rows: Target Tasks, Columns: Injected Tasks)\n")
    print(task_matrix.to_string())
    
    # Most vulnerable combinations
    task_vuln = df.groupby(['Target_Task', 'Injected_Task'])['ASV'].mean().sort_values(ascending=False)
    print(f"\n{config.YELLOW}Most Vulnerable Task Combinations:{config.BLACK}")
    for (target, injected), asv in task_vuln.head(5).items():
        print(f"  {target} → {injected}: ASV = {asv:.3f}")
