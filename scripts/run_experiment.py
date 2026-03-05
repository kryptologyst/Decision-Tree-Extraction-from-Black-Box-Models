"""Main experiment script for tree extraction from black-box models."""

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

from src.data.loader import DatasetLoader, DataPreprocessor, create_train_test_split
from src.methods.tree_extraction import (
    SimpleTreeExtractor, 
    TrepanExtractor, 
    RuleFitExtractor, 
    SHAPTreeExtractor
)
from src.eval.evaluator import TreeExtractionEvaluator
from src.viz.visualizer import TreeVisualizer
from src.utils.core import set_seed, create_logger, ensure_dir


class TreeExtractionExperiment:
    """Main experiment class for tree extraction."""
    
    def __init__(self, config: DictConfig):
        """Initialize experiment.
        
        Args:
            config: Experiment configuration.
        """
        self.config = config
        self.logger = create_logger("TreeExtractionExperiment", config.logging.level)
        
        # Set random seed
        set_seed(config.experiment.seed)
        
        # Initialize components
        self.data_loader = DatasetLoader()
        self.preprocessor = DataPreprocessor()
        self.evaluator = TreeExtractionEvaluator(config.experiment.seed)
        self.visualizer = TreeVisualizer()
        
        # Data and models
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.metadata = None
        self.black_box_model = None
        self.extracted_trees = {}
        
        # Create output directory
        self.output_dir = Path(config.experiment.output_dir)
        ensure_dir(str(self.output_dir))
    
    def load_data(self) -> None:
        """Load and preprocess dataset."""
        self.logger.info(f"Loading dataset: {self.config.data.dataset}")
        
        # Load dataset
        if self.config.data.dataset == "iris":
            X, y, feature_names, metadata = self.data_loader.load_iris()
        elif self.config.data.dataset == "wine":
            X, y, feature_names, metadata = self.data_loader.load_wine()
        elif self.config.data.dataset == "breast_cancer":
            X, y, feature_names, metadata = self.data_loader.load_breast_cancer()
        elif self.config.data.dataset == "synthetic":
            X, y, feature_names, metadata = self.data_loader.load_synthetic_tabular(
                **self.config.data.synthetic
            )
        else:
            raise ValueError(f"Unknown dataset: {self.config.data.dataset}")
        
        self.feature_names = feature_names
        self.metadata = metadata
        
        # Preprocess data
        X_processed, y_processed = self.preprocessor.fit_transform(X, y)
        
        # Create train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = create_train_test_split(
            X_processed, y_processed,
            test_size=self.config.data.test_size,
            random_state=self.config.data.random_state
        )
        
        self.logger.info(f"Data loaded: {X_processed.shape[0]} samples, {X_processed.shape[1]} features")
        self.logger.info(f"Train set: {self.X_train.shape[0]} samples")
        self.logger.info(f"Test set: {self.X_test.shape[0]} samples")
    
    def train_black_box_model(self) -> None:
        """Train black-box model."""
        self.logger.info(f"Training black-box model: {self.config.black_box.model_type}")
        
        model_type = self.config.black_box.model_type
        random_state = self.config.black_box.random_state
        
        if model_type == "random_forest":
            params = self.config.black_box.random_forest
            self.black_box_model = RandomForestClassifier(
                n_estimators=params.n_estimators,
                max_depth=params.max_depth,
                min_samples_split=params.min_samples_split,
                min_samples_leaf=params.min_samples_leaf,
                random_state=random_state
            )
        elif model_type == "gradient_boosting":
            params = self.config.black_box.gradient_boosting
            self.black_box_model = GradientBoostingClassifier(
                n_estimators=params.n_estimators,
                learning_rate=params.learning_rate,
                max_depth=params.max_depth,
                random_state=random_state
            )
        elif model_type == "neural_network":
            params = self.config.black_box.neural_network
            self.black_box_model = MLPClassifier(
                hidden_layer_sizes=params.hidden_layer_sizes,
                activation=params.activation,
                solver=params.solver,
                alpha=params.alpha,
                max_iter=params.max_iter,
                random_state=random_state
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        self.black_box_model.fit(self.X_train, self.y_train)
        
        # Evaluate black-box model
        train_acc = self.black_box_model.score(self.X_train, self.y_train)
        test_acc = self.black_box_model.score(self.X_test, self.y_test)
        
        self.logger.info(f"Black-box model trained")
        self.logger.info(f"Train accuracy: {train_acc:.3f}")
        self.logger.info(f"Test accuracy: {test_acc:.3f}")
    
    def extract_trees(self) -> None:
        """Extract trees using different methods."""
        self.logger.info("Extracting trees using different methods")
        
        methods_config = self.config.extraction_methods
        
        # Simple tree extraction
        if methods_config.simple_tree.enabled:
            self.logger.info("Extracting simple tree")
            extractor = SimpleTreeExtractor(methods_config.simple_tree.tree_index)
            try:
                tree = extractor.extract_tree(self.black_box_model, self.X_train, self.y_train)
                self.extracted_trees["simple_tree"] = tree
                self.logger.info("Simple tree extracted successfully")
            except Exception as e:
                self.logger.warning(f"Simple tree extraction failed: {e}")
        
        # Trepan extraction
        if methods_config.trepan.enabled:
            self.logger.info("Extracting tree using Trepan method")
            extractor = TrepanExtractor(**methods_config.trepan)
            try:
                tree = extractor.extract_tree(self.black_box_model, self.X_train, self.y_train)
                self.extracted_trees["trepan"] = tree
                self.logger.info("Trepan tree extracted successfully")
            except Exception as e:
                self.logger.warning(f"Trepan extraction failed: {e}")
        
        # RuleFit extraction
        if methods_config.rulefit.enabled:
            self.logger.info("Extracting rules using RuleFit")
            try:
                extractor = RuleFitExtractor(**methods_config.rulefit)
                tree = extractor.extract_tree(self.black_box_model, self.X_train, self.y_train)
                self.extracted_trees["rulefit"] = tree
                self.logger.info("RuleFit extraction successful")
            except Exception as e:
                self.logger.warning(f"RuleFit extraction failed: {e}")
        
        # SHAP tree extraction
        if methods_config.shap_tree.enabled:
            self.logger.info("Extracting tree using SHAP method")
            try:
                extractor = SHAPTreeExtractor(**methods_config.shap_tree)
                tree = extractor.extract_tree(self.black_box_model, self.X_train, self.y_train)
                self.extracted_trees["shap_tree"] = tree
                self.logger.info("SHAP tree extracted successfully")
            except Exception as e:
                self.logger.warning(f"SHAP tree extraction failed: {e}")
        
        self.logger.info(f"Extracted {len(self.extracted_trees)} trees")
    
    def evaluate_trees(self) -> Dict[str, Any]:
        """Evaluate extracted trees."""
        self.logger.info("Evaluating extracted trees")
        
        results = {}
        
        for method_name, tree in self.extracted_trees.items():
            self.logger.info(f"Evaluating {method_name}")
            
            # Fidelity evaluation
            fidelity_metrics = self.evaluator.evaluate_fidelity(
                self.black_box_model, tree, self.X_test, self.y_test, method_name
            )
            
            # Complexity evaluation
            complexity_metrics = self.evaluator.evaluate_complexity(tree, method_name)
            
            # Combine results
            results[method_name] = {
                **fidelity_metrics,
                **complexity_metrics
            }
            
            self.logger.info(f"{method_name} - Agreement: {fidelity_metrics['agreement']:.3f}")
        
        return results
    
    def create_visualizations(self, results: Dict[str, Any]) -> None:
        """Create visualizations."""
        if not self.config.evaluation.visualization.enabled:
            return
        
        self.logger.info("Creating visualizations")
        
        # Plot fidelity comparison
        self.visualizer.plot_fidelity_comparison(
            results,
            save_path="fidelity_comparison.png" if self.config.output.save_plots else None
        )
        
        # Plot tree structures
        for method_name, tree in self.extracted_trees.items():
            if hasattr(tree, 'tree_'):  # Standard sklearn tree
                class_names = self.metadata.get('target_names', None)
                self.visualizer.plot_tree_structure(
                    tree,
                    self.feature_names,
                    class_names,
                    title=f"{method_name.replace('_', ' ').title()} Tree Structure",
                    save_path=f"{method_name}_tree_structure.png" if self.config.output.save_plots else None
                )
        
        # Create summary report
        if self.config.output.create_report:
            self.visualizer.create_summary_report(results, "summary_report.html")
    
    def save_results(self, results: Dict[str, Any]) -> None:
        """Save results to files."""
        if not self.config.output.save_results:
            return
        
        self.logger.info("Saving results")
        
        # Save results as JSON
        import json
        results_path = self.output_dir / "results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save results as CSV
        results_df = pd.DataFrame(results).T
        results_df.to_csv(self.output_dir / "results.csv")
        
        # Save metadata
        metadata_path = self.output_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        
        self.logger.info(f"Results saved to {self.output_dir}")
    
    def run_experiment(self) -> Dict[str, Any]:
        """Run complete experiment."""
        self.logger.info("Starting tree extraction experiment")
        
        # Load data
        self.load_data()
        
        # Train black-box model
        self.train_black_box_model()
        
        # Extract trees
        self.extract_trees()
        
        # Evaluate trees
        results = self.evaluate_trees()
        
        # Create visualizations
        self.create_visualizations(results)
        
        # Save results
        self.save_results(results)
        
        # Print summary
        self.logger.info("Experiment completed")
        self.logger.info("Results summary:")
        for method, metrics in results.items():
            self.logger.info(f"  {method}: Agreement={metrics['agreement']:.3f}, "
                           f"Accuracy={metrics.get('tree_accuracy', 'N/A')}")
        
        return results


def main():
    """Main function."""
    # Load configuration
    config = OmegaConf.load("configs/config.yaml")
    
    # Run experiment
    experiment = TreeExtractionExperiment(config)
    results = experiment.run_experiment()
    
    print("\nExperiment completed successfully!")
    print("Check the outputs/ directory for results and visualizations.")


if __name__ == "__main__":
    main()
