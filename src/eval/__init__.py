"""Comprehensive evaluation framework for tree extraction methods."""

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.model_selection import cross_val_score
from scipy.stats import spearmanr, kendalltau
from scipy.spatial.distance import jensenshannon


class TreeExtractionEvaluator:
    """Comprehensive evaluator for tree extraction methods."""
    
    def __init__(self, random_state: int = 42):
        """Initialize evaluator.
        
        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.results = {}
    
    def evaluate_fidelity(
        self,
        black_box_model: Any,
        extracted_tree: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        method_name: str = "unknown"
    ) -> Dict[str, float]:
        """Evaluate fidelity of extracted tree to black-box model.
        
        Args:
            black_box_model: Original black-box model.
            extracted_tree: Extracted tree model.
            X_test: Test features.
            y_test: Test targets.
            method_name: Name of extraction method.
            
        Returns:
            Dictionary of fidelity metrics.
        """
        # Get predictions
        black_box_pred = black_box_model.predict(X_test)
        tree_pred = extracted_tree.predict(X_test)
        
        # Handle feature selection for some methods
        if hasattr(extracted_tree, 'feature_mapping_'):
            X_test_selected = X_test[:, extracted_tree.feature_mapping_]
            tree_pred = extracted_tree.predict(X_test_selected)
        
        # Basic agreement metrics
        agreement = np.mean(black_box_pred == tree_pred)
        
        # Accuracy comparison
        if hasattr(black_box_model, 'predict_proba'):
            # Classification metrics
            black_box_acc = accuracy_score(y_test, black_box_pred)
            tree_acc = accuracy_score(y_test, tree_pred)
            
            # Additional classification metrics
            black_box_f1 = f1_score(y_test, black_box_pred, average='weighted')
            tree_f1 = f1_score(y_test, tree_pred, average='weighted')
            
            metrics = {
                "agreement": agreement,
                "black_box_accuracy": black_box_acc,
                "tree_accuracy": tree_acc,
                "accuracy_difference": abs(black_box_acc - tree_acc),
                "black_box_f1": black_box_f1,
                "tree_f1": tree_f1,
                "f1_difference": abs(black_box_f1 - tree_f1)
            }
        else:
            # Regression metrics
            black_box_mse = mean_squared_error(y_test, black_box_pred)
            tree_mse = mean_squared_error(y_test, tree_pred)
            black_box_r2 = r2_score(y_test, black_box_pred)
            tree_r2 = r2_score(y_test, tree_pred)
            
            metrics = {
                "agreement": agreement,
                "black_box_mse": black_box_mse,
                "tree_mse": tree_mse,
                "mse_difference": abs(black_box_mse - tree_mse),
                "black_box_r2": black_box_r2,
                "tree_r2": tree_r2,
                "r2_difference": abs(black_box_r2 - tree_r2)
            }
        
        # Probability distribution comparison (if available)
        if hasattr(black_box_model, 'predict_proba') and hasattr(extracted_tree, 'predict_proba'):
            try:
                black_box_proba = black_box_model.predict_proba(X_test)
                tree_proba = extracted_tree.predict_proba(X_test)
                
                # Jensen-Shannon divergence
                js_divergence = np.mean([
                    jensenshannon(bb_p, t_p) 
                    for bb_p, t_p in zip(black_box_proba, tree_proba)
                ])
                
                metrics["js_divergence"] = js_divergence
            except Exception as e:
                warnings.warn(f"Could not compute probability metrics: {e}")
        
        # Store results
        self.results[method_name] = metrics
        
        return metrics
    
    def evaluate_stability(
        self,
        extraction_method: Any,
        black_box_model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        n_seeds: int = 5
    ) -> Dict[str, float]:
        """Evaluate stability across different random seeds.
        
        Args:
            extraction_method: Tree extraction method instance.
            black_box_model: Original black-box model.
            X_train: Training features.
            y_train: Training targets.
            X_test: Test features.
            n_seeds: Number of different seeds to test.
            
        Returns:
            Dictionary of stability metrics.
        """
        agreements = []
        accuracies = []
        
        for seed in range(n_seeds):
            # Set seed
            np.random.seed(seed)
            
            # Extract tree
            extracted_tree = extraction_method.extract_tree(
                black_box_model, X_train, y_train
            )
            
            # Evaluate fidelity
            fidelity_metrics = self.evaluate_fidelity(
                black_box_model, extracted_tree, X_test, 
                black_box_model.predict(X_test), f"seed_{seed}"
            )
            
            agreements.append(fidelity_metrics["agreement"])
            if "tree_accuracy" in fidelity_metrics:
                accuracies.append(fidelity_metrics["tree_accuracy"])
            else:
                accuracies.append(-fidelity_metrics["tree_mse"])  # Use negative MSE as accuracy proxy
        
        # Calculate stability metrics
        agreement_std = np.std(agreements)
        accuracy_std = np.std(accuracies)
        
        return {
            "agreement_mean": np.mean(agreements),
            "agreement_std": agreement_std,
            "agreement_cv": agreement_std / np.mean(agreements) if np.mean(agreements) > 0 else 0,
            "accuracy_mean": np.mean(accuracies),
            "accuracy_std": accuracy_std,
            "accuracy_cv": accuracy_std / np.mean(accuracies) if np.mean(accuracies) > 0 else 0
        }
    
    def evaluate_complexity(
        self,
        extracted_tree: Any,
        method_name: str = "unknown"
    ) -> Dict[str, Any]:
        """Evaluate complexity of extracted tree.
        
        Args:
            extracted_tree: Extracted tree model.
            method_name: Name of extraction method.
            
        Returns:
            Dictionary of complexity metrics.
        """
        complexity_metrics = {}
        
        if hasattr(extracted_tree, 'tree_'):
            # Standard sklearn tree
            tree = extracted_tree.tree_
            complexity_metrics.update({
                "n_nodes": tree.node_count,
                "n_leaves": tree.n_leaves,
                "max_depth": tree.max_depth,
                "avg_depth": self._calculate_avg_depth(tree),
                "complexity_score": tree.node_count + tree.n_leaves
            })
        elif hasattr(extracted_tree, 'rules_'):
            # Rule-based model
            n_rules = len(extracted_tree.rules_) if hasattr(extracted_tree, 'rules_') else 0
            complexity_metrics.update({
                "n_rules": n_rules,
                "complexity_score": n_rules
            })
        else:
            # Unknown model type
            complexity_metrics = {
                "n_nodes": "unknown",
                "n_leaves": "unknown",
                "max_depth": "unknown",
                "complexity_score": "unknown"
            }
        
        return complexity_metrics
    
    def _calculate_avg_depth(self, tree: Any) -> float:
        """Calculate average depth of tree nodes.
        
        Args:
            tree: sklearn tree object.
            
        Returns:
            Average depth.
        """
        depths = []
        
        def _get_depths(node_id, depth):
            if tree.children_left[node_id] != tree.children_right[node_id]:
                _get_depths(tree.children_left[node_id], depth + 1)
                _get_depths(tree.children_right[node_id], depth + 1)
            else:
                depths.append(depth)
        
        _get_depths(0, 0)
        return np.mean(depths) if depths else 0
    
    def create_leaderboard(
        self,
        methods: List[str],
        metrics: List[str] = None
    ) -> pd.DataFrame:
        """Create a leaderboard comparing different methods.
        
        Args:
            methods: List of method names to compare.
            metrics: List of metrics to include (default: all available).
            
        Returns:
            DataFrame with method comparison.
        """
        if metrics is None:
            # Get all available metrics
            all_metrics = set()
            for method_results in self.results.values():
                all_metrics.update(method_results.keys())
            metrics = list(all_metrics)
        
        # Create comparison DataFrame
        comparison_data = []
        for method in methods:
            if method in self.results:
                row = {"method": method}
                for metric in metrics:
                    row[metric] = self.results[method].get(metric, np.nan)
                comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        # Sort by agreement (if available) or accuracy
        if "agreement" in df.columns:
            df = df.sort_values("agreement", ascending=False)
        elif "tree_accuracy" in df.columns:
            df = df.sort_values("tree_accuracy", ascending=False)
        
        return df
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics across all evaluated methods.
        
        Returns:
            Dictionary of summary statistics.
        """
        if not self.results:
            return {"message": "No results available"}
        
        summary = {
            "n_methods": len(self.results),
            "methods": list(self.results.keys())
        }
        
        # Aggregate metrics across methods
        all_agreements = [r.get("agreement", np.nan) for r in self.results.values()]
        all_accuracies = [r.get("tree_accuracy", np.nan) for r in self.results.values()]
        
        summary.update({
            "agreement_stats": {
                "mean": np.nanmean(all_agreements),
                "std": np.nanstd(all_agreements),
                "min": np.nanmin(all_agreements),
                "max": np.nanmax(all_agreements)
            },
            "accuracy_stats": {
                "mean": np.nanmean(all_accuracies),
                "std": np.nanstd(all_accuracies),
                "min": np.nanmin(all_accuracies),
                "max": np.nanmax(all_accuracies)
            }
        })
        
        return summary
