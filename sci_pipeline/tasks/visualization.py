import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Any, Dict, Tuple
from ..task_base import TaskBase


class VisualizationTask(TaskBase):
    def __init__(self, name: str, params: Dict[str, Any] = None):
        super().__init__(name, params)
        self.params.setdefault("output_dir", "output")
        self.params.setdefault("plot_types", ["histogram", "correlation_heatmap", "scatter", "boxplot"])
        self.params.setdefault("dpi", 150)
        self.params.setdefault("style", "seaborn-v0_8")

    def get_stages(self) -> list:
        return ["setup_style", "distribution_plots", "correlation_plots", "relationship_plots", "summary_plots"]

    def _stage_setup_style(self, input_data: Any) -> Tuple[Any, Dict]:
        plt.style.use(self.params["style"])
        sns.set_palette("husl")
        
        output_dir = self.params["output_dir"]
        os.makedirs(output_dir, exist_ok=True)
        
        metrics = {
            "style": self.params["style"],
            "dpi": self.params["dpi"],
            "output_dir": output_dir
        }
        return input_data, metrics

    def _stage_distribution_plots(self, input_data: Dict) -> Tuple[Any, Dict]:
        if input_data is None:
            input_data = pd.DataFrame(np.random.randn(1000, 5), columns=[f"col_{i}" for i in range(5)])
        df = input_data["data"] if isinstance(input_data, dict) else input_data
        output_dir = self.params["output_dir"]
        plot_types = self.params["plot_types"]
        generated_plots = []
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if "histogram" in plot_types and numeric_cols:
            n_cols = min(4, len(numeric_cols))
            n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
            axes = axes.flatten() if n_rows * n_cols > 1 else [axes]
            
            for idx, col in enumerate(numeric_cols[:n_rows * n_cols]):
                sns.histplot(data=df, x=col, kde=True, ax=axes[idx])
                axes[idx].set_title(f"Distribution of {col}")
                axes[idx].tick_params(axis="x", rotation=45)
            
            for idx in range(len(numeric_cols), len(axes)):
                axes[idx].set_visible(False)
            
            plt.tight_layout()
            plot_path = os.path.join(output_dir, f"{self.name}_distributions.png")
            plt.savefig(plot_path, dpi=self.params["dpi"])
            plt.close()
            generated_plots.append("distributions")
        
        if "boxplot" in plot_types and numeric_cols:
            fig, ax = plt.subplots(figsize=(12, 6))
            df[numeric_cols[:min(10, len(numeric_cols))]].boxplot(ax=ax)
            ax.set_title("Boxplots of Numerical Features")
            ax.tick_params(axis="x", rotation=45)
            plt.tight_layout()
            plot_path = os.path.join(output_dir, f"{self.name}_boxplots.png")
            plt.savefig(plot_path, dpi=self.params["dpi"])
            plt.close()
            generated_plots.append("boxplots")
        
        metrics = {
            "distribution_plots": generated_plots,
            "columns_visualized": len(numeric_cols)
        }
        return input_data, metrics

    def _stage_correlation_plots(self, input_data: Dict) -> Tuple[Any, Dict]:
        df = input_data["data"] if isinstance(input_data, dict) else input_data
        output_dir = self.params["output_dir"]
        plot_types = self.params["plot_types"]
        generated_plots = []
        
        numeric_cols = df.select_dtypes(include=[np.number])
        
        if "correlation_heatmap" in plot_types and len(numeric_cols.columns) > 1:
            corr_matrix = numeric_cols.corr()
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(
                corr_matrix,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                center=0,
                square=True,
                ax=ax
            )
            ax.set_title("Correlation Heatmap")
            plt.tight_layout()
            plot_path = os.path.join(output_dir, f"{self.name}_correlation_heatmap.png")
            plt.savefig(plot_path, dpi=self.params["dpi"])
            plt.close()
            generated_plots.append("correlation_heatmap")
        
        metrics = {
            "correlation_plots": generated_plots,
            "correlation_matrix_shape": corr_matrix.shape if "correlation_heatmap" in plot_types else None
        }
        return input_data, metrics

    def _stage_relationship_plots(self, input_data: Dict) -> Tuple[Any, Dict]:
        df = input_data["data"] if isinstance(input_data, dict) else input_data
        output_dir = self.params["output_dir"]
        plot_types = self.params["plot_types"]
        generated_plots = []
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if "scatter" in plot_types and len(numeric_cols) >= 2:
            plot_cols = numeric_cols[:min(4, len(numeric_cols))]
            
            if len(plot_cols) >= 2:
                fig, axes = plt.subplots(1, min(3, len(plot_cols) - 1), figsize=(5 * min(3, len(plot_cols) - 1), 4))
                if min(3, len(plot_cols) - 1) == 1:
                    axes = [axes]
                
                for idx in range(min(3, len(plot_cols) - 1)):
                    sns.scatterplot(data=df, x=plot_cols[0], y=plot_cols[idx + 1], ax=axes[idx], alpha=0.6)
                    axes[idx].set_title(f"{plot_cols[0]} vs {plot_cols[idx + 1]}")
                
                plt.tight_layout()
                plot_path = os.path.join(output_dir, f"{self.name}_scatter_plots.png")
                plt.savefig(plot_path, dpi=self.params["dpi"])
                plt.close()
                generated_plots.append("scatter_plots")
        
        metrics = {
            "relationship_plots": generated_plots
        }
        return input_data, metrics

    def _stage_summary_plots(self, input_data: Dict) -> Tuple[Any, Dict]:
        df = input_data["data"] if isinstance(input_data, dict) else input_data
        output_dir = self.params["output_dir"]
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) >= 3:
            pair_cols = numeric_cols[:min(5, len(numeric_cols))]
            pair_plot = sns.pairplot(df[pair_cols], diag_kind="kde", plot_kws={"alpha": 0.5})
            pair_plot.fig.suptitle("Pairwise Relationships", y=1.02)
            plot_path = os.path.join(output_dir, f"{self.name}_pairplot.png")
            pair_plot.savefig(plot_path, dpi=self.params["dpi"])
            plt.close()
        
        metrics = {
            "summary_plots": ["pairplot"],
            "total_figures_generated": 5
        }
        
        input_data["visualization_paths"] = {
            "distributions": os.path.join(output_dir, f"{self.name}_distributions.png"),
            "boxplots": os.path.join(output_dir, f"{self.name}_boxplots.png"),
            "correlation_heatmap": os.path.join(output_dir, f"{self.name}_correlation_heatmap.png"),
            "scatter_plots": os.path.join(output_dir, f"{self.name}_scatter_plots.png"),
            "pairplot": os.path.join(output_dir, f"{self.name}_pairplot.png")
        }
        
        return input_data, metrics
