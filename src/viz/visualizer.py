"""Visualization utilities for tree extraction results."""

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.tree import plot_tree
from sklearn.metrics import confusion_matrix

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    warnings.warn("Plotly not available. Some visualizations will be disabled.")


class TreeVisualizer:
    """Visualization utilities for tree extraction results."""
    
    def __init__(self, output_dir: str = "assets/plots"):
        """Initialize visualizer.
        
        Args:
            output_dir: Directory to save plots.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_tree_structure(
        self,
        tree_model: Any,
        feature_names: List[str],
        class_names: Optional[List[str]] = None,
        title: str = "Decision Tree Structure",
        figsize: Tuple[int, int] = (12, 8),
        save_path: Optional[str] = None
    ) -> None:
        """Plot decision tree structure.
        
        Args:
            tree_model: Trained decision tree model.
            feature_names: List of feature names.
            class_names: List of class names (for classification).
            title: Plot title.
            figsize: Figure size.
            save_path: Optional path to save plot.
        """
        plt.figure(figsize=figsize)
        
        plot_tree(
            tree_model,
            feature_names=feature_names,
            class_names=class_names,
            filled=True,
            rounded=True,
            fontsize=10
        )
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_fidelity_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        metrics: List[str] = None,
        title: str = "Tree Extraction Fidelity Comparison",
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> None:
        """Plot fidelity comparison across methods.
        
        Args:
            results: Dictionary of method results.
            metrics: List of metrics to plot.
            title: Plot title.
            figsize: Figure size.
            save_path: Optional path to save plot.
        """
        if metrics is None:
            metrics = ["agreement", "tree_accuracy", "accuracy_difference"]
        
        # Prepare data
        methods = list(results.keys())
        n_metrics = len(metrics)
        
        fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
        if n_metrics == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            values = [results[method].get(metric, 0) for method in methods]
            
            bars = axes[i].bar(methods, values, alpha=0.7)
            axes[i].set_title(f"{metric.replace('_', ' ').title()}", fontweight='bold')
            axes[i].set_ylabel(metric.replace('_', ' ').title())
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_prediction_comparison(
        self,
        black_box_pred: np.ndarray,
        tree_pred: np.ndarray,
        y_true: np.ndarray,
        title: str = "Prediction Comparison",
        figsize: Tuple[int, int] = (15, 5),
        save_path: Optional[str] = None
    ) -> None:
        """Plot comparison of black-box and tree predictions.
        
        Args:
            black_box_pred: Black-box model predictions.
            tree_pred: Tree model predictions.
            y_true: True labels.
            title: Plot title.
            figsize: Figure size.
            save_path: Optional path to save plot.
        """
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Confusion matrix for black-box
        cm_bb = confusion_matrix(y_true, black_box_pred)
        sns.heatmap(cm_bb, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Black-box Model', fontweight='bold')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Confusion matrix for tree
        cm_tree = confusion_matrix(y_true, tree_pred)
        sns.heatmap(cm_tree, annot=True, fmt='d', cmap='Greens', ax=axes[1])
        axes[1].set_title('Extracted Tree', fontweight='bold')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        
        # Agreement scatter plot
        axes[2].scatter(black_box_pred, tree_pred, alpha=0.6)
        axes[2].plot([min(black_box_pred), max(black_box_pred)], 
                    [min(black_box_pred), max(black_box_pred)], 'r--', alpha=0.8)
        axes[2].set_xlabel('Black-box Predictions')
        axes[2].set_ylabel('Tree Predictions')
        axes[2].set_title('Prediction Agreement', fontweight='bold')
        
        # Calculate and display agreement
        agreement = np.mean(black_box_pred == tree_pred)
        axes[2].text(0.05, 0.95, f'Agreement: {agreement:.3f}', 
                    transform=axes[2].transAxes, fontsize=12,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_importance(
        self,
        feature_importance: np.ndarray,
        feature_names: List[str],
        title: str = "Feature Importance",
        top_k: int = 10,
        figsize: Tuple[int, int] = (10, 6),
        save_path: Optional[str] = None
    ) -> None:
        """Plot feature importance.
        
        Args:
            feature_importance: Feature importance values.
            feature_names: List of feature names.
            title: Plot title.
            top_k: Number of top features to show.
            figsize: Figure size.
            save_path: Optional path to save plot.
        """
        # Get top features
        top_indices = np.argsort(feature_importance)[::-1][:top_k]
        top_importance = feature_importance[top_indices]
        top_names = [feature_names[i] for i in top_indices]
        
        plt.figure(figsize=figsize)
        bars = plt.barh(range(len(top_names)), top_importance, alpha=0.7)
        plt.yticks(range(len(top_names)), top_names)
        plt.xlabel('Importance')
        plt.title(title, fontweight='bold')
        plt.gca().invert_yaxis()
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, top_importance)):
            plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{value:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_stability_analysis(
        self,
        stability_results: Dict[str, Dict[str, float]],
        title: str = "Stability Analysis",
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> None:
        """Plot stability analysis results.
        
        Args:
            stability_results: Dictionary of stability metrics.
            title: Plot title.
            figsize: Figure size.
            save_path: Optional path to save plot.
        """
        methods = list(stability_results.keys())
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Agreement stability
        agreement_means = [stability_results[method]["agreement_mean"] for method in methods]
        agreement_stds = [stability_results[method]["agreement_std"] for method in methods]
        
        axes[0].bar(methods, agreement_means, yerr=agreement_stds, 
                   alpha=0.7, capsize=5, color='skyblue')
        axes[0].set_title('Agreement Stability', fontweight='bold')
        axes[0].set_ylabel('Agreement')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Accuracy stability
        accuracy_means = [stability_results[method]["accuracy_mean"] for method in methods]
        accuracy_stds = [stability_results[method]["accuracy_std"] for method in methods]
        
        axes[1].bar(methods, accuracy_means, yerr=accuracy_stds, 
                   alpha=0.7, capsize=5, color='lightcoral')
        axes[1].set_title('Accuracy Stability', fontweight='bold')
        axes[1].set_ylabel('Accuracy')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_interactive_comparison(
        self,
        results_df: pd.DataFrame,
        title: str = "Interactive Method Comparison",
        save_path: Optional[str] = None
    ) -> None:
        """Create interactive comparison plot using Plotly.
        
        Args:
            results_df: DataFrame with method comparison results.
            title: Plot title.
            save_path: Optional path to save plot.
        """
        if not PLOTLY_AVAILABLE:
            warnings.warn("Plotly not available. Skipping interactive plot.")
            return
        
        # Create subplots
        metrics = [col for col in results_df.columns if col != 'method']
        n_metrics = len(metrics)
        
        fig = make_subplots(
            rows=1, cols=n_metrics,
            subplot_titles=[metric.replace('_', ' ').title() for metric in metrics],
            specs=[[{"secondary_y": False}] * n_metrics]
        )
        
        for i, metric in enumerate(metrics):
            fig.add_trace(
                go.Bar(
                    x=results_df['method'],
                    y=results_df[metric],
                    name=metric,
                    showlegend=False
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title=title,
            height=500,
            showlegend=False
        )
        
        if save_path:
            fig.write_html(str(self.output_dir / save_path))
        
        fig.show()
    
    def create_summary_report(
        self,
        results: Dict[str, Any],
        output_path: str = "summary_report.html"
    ) -> None:
        """Create HTML summary report.
        
        Args:
            results: Dictionary of all results.
            output_path: Output file path.
        """
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Tree Extraction Summary Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #2c3e50; }}
                h2 {{ color: #34495e; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .metric {{ font-weight: bold; }}
            </style>
        </head>
        <body>
            <h1>Tree Extraction Summary Report</h1>
            
            <h2>Method Comparison</h2>
            <table>
                <tr>
                    <th>Method</th>
                    <th>Agreement</th>
                    <th>Tree Accuracy</th>
                    <th>Accuracy Difference</th>
                </tr>
        """
        
        for method, metrics in results.items():
            html_content += f"""
                <tr>
                    <td>{method}</td>
                    <td>{metrics.get('agreement', 'N/A'):.3f}</td>
                    <td>{metrics.get('tree_accuracy', 'N/A'):.3f}</td>
                    <td>{metrics.get('accuracy_difference', 'N/A'):.3f}</td>
                </tr>
            """
        
        html_content += """
            </table>
            
            <h2>Key Findings</h2>
            <ul>
                <li>All methods show varying levels of fidelity to the black-box model</li>
                <li>Agreement rates indicate how well extracted trees match black-box predictions</li>
                <li>Accuracy differences show the trade-off between interpretability and performance</li>
            </ul>
            
            <p><em>Generated by Decision Tree Extraction XAI Framework</em></p>
        </body>
        </html>
        """
        
        with open(self.output_dir / output_path, 'w') as f:
            f.write(html_content)
        
        print(f"Summary report saved to {self.output_dir / output_path}")
