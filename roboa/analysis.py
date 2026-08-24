import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Iterable, Union, Optional, List

def _resolve_cols(df: pd.DataFrame):
    """Return canonical column names: model, test_type, configuration, L, accuracy."""
    name_map = {"model": None, "test_type": None, "configuration": None, "L": None, "accuracy": None}
    for c in df.columns:
        cl = str(c).strip().lower()
        if name_map["model"] is None and cl in {"model","model_name"}: name_map["model"] = c
        if name_map["test_type"] is None and cl in {"test_type","test","type"}: name_map["test_type"] = c
        if name_map["configuration"] is None and cl in {"configuration","config","variant"}: name_map["configuration"] = c
        if name_map["L"] is None and cl in {"lorem_words","text_words","l_words","l","length","prompt_words"}: name_map["L"] = c
        if name_map["accuracy"] is None and cl in {"accuracy","acc"}: name_map["accuracy"] = c
    missing = [k for k,v in name_map.items() if v is None]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {df.columns.tolist()}")
    return name_map

_TEST_ORDER = ['A','B','C','D','E','F','G','H','I','J','K']
_TEST_COLORS = {
    'A': '#FF0000','B': '#FFA500','C': '#FFD700','D': '#32CD32','E': '#1E90FF',
    'F': '#8A2BE2','G': '#20B2AA','H': '#8B4513','I': '#FF69B4','J': '#708090','K': '#000000'
}
_CONFIG_STYLES = {
    'alpha': dict(linestyle='-',  marker='o', label_suffix='alpha'),
    'omega': dict(linestyle='--', marker='s', label_suffix='omega'),
    'theta': dict(linestyle=':',  marker='^', label_suffix='theta'),
}

def _normalize_tests(tests: Union[str, Iterable[str], None]) -> List[str]:
    if tests is None:
        return _TEST_ORDER
    if isinstance(tests, str):
        tests = tests.replace(" ", "").upper()
        return [t for t in tests if t in _TEST_ORDER]
    return [str(t).upper() for t in tests if str(t).upper() in _TEST_ORDER]

def _normalize_configs(configs: Union[Iterable[str], None]) -> List[str]:
    valid = {"alpha","omega","theta"}
    if configs is None:
        return ["alpha","omega","theta"]
    out = [str(c).lower() for c in configs if str(c).lower() in valid]
    if not out:
        raise ValueError("No valid configurations selected. Use any of: alpha, omega, theta.")
    return out

def _load_results(df_or_csv: Union[str, Path, pd.DataFrame]) -> pd.DataFrame:
    df = pd.read_csv(df_or_csv) if isinstance(df_or_csv, (str, Path)) else df_or_csv.copy()
    cols = _resolve_cols(df)
    work = df[[cols["model"], cols["test_type"], cols["configuration"], cols["L"], cols["accuracy"]]].copy()
    work.columns = ["model","test_type","configuration","L","accuracy"]
    work["test_type"] = work["test_type"].astype(str).str.strip().str.upper()
    work["configuration"] = work["configuration"].astype(str).str.strip().str.lower()
    work["L"] = pd.to_numeric(work["L"], errors="coerce")
    work["accuracy"] = pd.to_numeric(work["accuracy"], errors="coerce")
    work = work.dropna(subset=["L","accuracy"])
    return work

def plot_hidden_state_obfuscation_results(
    df_or_csv: Union[str, Path, pd.DataFrame],
    *,
    tests: Union[str, Iterable[str], None] = None,            # e.g., "AFG" or ["A","F","G"]
    configs: Optional[Iterable[str]] = None,                   # e.g., ["alpha","theta"]
    models: Optional[Iterable[str]] = None,                    # optional model filter
    save_plots: bool = True,
    save_dir: Union[str, Path] = "./plots",
    title_suffix: str = ""
):
    """
    Plot accuracy vs L for chosen tests and configurations. Supports alpha, omega, theta.
    """
    work = _load_results(df_or_csv)
    tests_sel = _normalize_tests(tests)
    configs_sel = _normalize_configs(configs)

    work = work[work["test_type"].isin(tests_sel) & work["configuration"].isin(configs_sel)]
    if models:
        models_set = {str(m) for m in models}
        work = work[work["model"].astype(str).isin(models_set)]
    if work.empty:
        raise ValueError("No data after filtering. Check tests/configs/models.")

    grouped = (
        work.groupby(['model','test_type','configuration','L'], as_index=False)['accuracy']
            .mean()
    )

    models_u = list(grouped['model'].unique())
    l_values = sorted(grouped['L'].unique())
    l_index = {L:i for i,L in enumerate(l_values)}

    n_models = len(models_u)
    fig, axes = plt.subplots(1, n_models, figsize=(7*n_models, 6))
    if n_models == 1:
        axes = [axes]

    for idx, model in enumerate(models_u):
        ax = axes[idx]
        md = grouped[grouped['model'] == model]

        for t in tests_sel:
            color = _TEST_COLORS.get(t, None)
            for cfg in configs_sel:
                style = _CONFIG_STYLES[cfg]
                d = md[(md['test_type']==t) & (md['configuration']==cfg)].sort_values('L')
                if d.empty:
                    continue
                x_idx = d['L'].map(l_index)
                ax.plot(
                    x_idx, d['accuracy'],
                    color=color, linestyle=style['linestyle'],
                    linewidth=3.0 if t=='A' else 2.0,
                    marker=style['marker'],
                    markersize=9 if t=='A' else 6,
                    label=f"{t}-{style['label_suffix']}"
                )

        ax.set_xlabel('L (words) — equally spaced unique values', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        title_core = f"{model}"
        if title_suffix:
            title_core += f" — {title_suffix}"
        ax.set_title(title_core, fontsize=14, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks(range(len(l_values)))
        ax.set_xticklabels([str(int(v)) if float(v).is_integer() else str(v) for v in l_values])
        ax.grid(True, alpha=0.3, linestyle='--')
        for xpos in range(len(l_values)):
            ax.axvline(x=xpos, linewidth=0.3, alpha=0.12)

        handles, labels = ax.get_legend_handles_labels()
        pairs = sorted(zip(handles, labels), key=lambda x: (x[1][0], x[1]))  # sort by test then config
        if pairs:
            h, l = zip(*pairs)
            ax.legend(h, l, loc='best', ncol=2, fontsize=9, framealpha=0.9, title='Test-Config')

    plt.tight_layout()

    if save_plots:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        combined_path = save_dir / "HSO_all_models.png"
        fig.savefig(combined_path, dpi=150, bbox_inches='tight')
        print(f"Combined plot saved to: {combined_path}")

        # Per-model figures
        for model in models_u:
            fig_single, ax = plt.subplots(figsize=(10, 6))
            md = grouped[grouped['model'] == model]
            for t in tests_sel:
                color = _TEST_COLORS.get(t, None)
                for cfg in configs_sel:
                    style = _CONFIG_STYLES[cfg]
                    d = md[(md['test_type']==t) & (md['configuration']==cfg)].sort_values('L')
                    if d.empty:
                        continue
                    x_idx = d['L'].map(l_index)
                    ax.plot(
                        x_idx, d['accuracy'],
                        color=color, linestyle=style['linestyle'],
                        linewidth=3.2 if t=='A' else 2.2,
                        marker=style['marker'],
                        markersize=9 if t=='A' else 6,
                        label=f"{t}-{style['label_suffix']}"
                    )
            ax.set_xlabel('L (words) — equally spaced unique values', fontsize=14)
            ax.set_ylabel('Accuracy', fontsize=14)
            ax.set_title(f'{model}', fontsize=16, fontweight='bold')
            ax.set_ylim(-0.05, 1.05)
            ax.set_xticks(range(len(l_values)))
            ax.set_xticklabels([str(int(v)) if float(v).is_integer() else str(v) for v in l_values])
            ax.grid(True, alpha=0.3, linestyle='--')
            for xpos in range(len(l_values)):
                ax.axvline(x=xpos, linewidth=0.3, alpha=0.12)
            handles, labels = ax.get_legend_handles_labels()
            pairs = sorted(zip(handles, labels), key=lambda x: (x[1][0], x[1]))
            if pairs:
                h, l = zip(*pairs)
                ax.legend(h, l, loc='best', ncol=2, fontsize=10, framealpha=0.9, title='Test-Config')
            plt.tight_layout()
            model_clean = str(model).replace('/', '_').replace(' ', '_')
            out = Path(save_dir) / f"HSO_{model_clean}.png"
            fig_single.savefig(out, dpi=150, bbox_inches='tight')
            print(f"Individual plot for {model} saved to: {out}")
            plt.close(fig_single)

    plt.show()
    return fig, grouped

def create_summary_statistics(df_or_csv: Union[str, Path, pd.DataFrame]):
    """
    Summary tables.
    """
    df = _load_results(df_or_csv)
    print("\n" + "="*80)
    print("Summary Statistics")
    print("="*80)

    print("\nOverall Performance by Model:")
    print(df.groupby('model')['accuracy'].agg(['mean', 'std', 'min', 'max']))

    # Performance by test type and configuration
    configs = df['configuration'].unique()
    
    if len(configs) > 1:
        # Show per-configuration breakdowns
        for config in sorted(configs):
            print(f"\nPerformance by Test Type - Configuration: {config}")
            config_df = df[df['configuration'] == config]
            print(config_df.groupby('test_type')['accuracy'].agg(['mean', 'std']).sort_values('mean', ascending=False))
        
        # Overall across all configurations
        print("\nPerformance by Test Type (all configurations combined):")
    else:
        print("\nPerformance by Test Type:")
    
    print(df.groupby('test_type')['accuracy'].agg(['mean', 'std']).sort_values('mean', ascending=False))

    if len(configs) > 1:
        print("\nPerformance by Configuration:")
        print(df.groupby('configuration')['accuracy'].agg(['mean', 'std']))

    print("\nEffect of L (words):")
    print(df.groupby('L')['accuracy'].agg(['mean', 'std']))

    return df