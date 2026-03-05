"""Advanced decision tree extraction methods from black-box models."""

import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import cross_val_score
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP not available. Some methods will be disabled.")

try:
    from imodels import RuleFitClassifier, RuleFitRegressor
    IMODELS_AVAILABLE = True
except ImportError:
    IMODELS_AVAILABLE = False
    warnings.warn("imodels not available. RuleFit methods will be disabled.")


class TreeExtractor(ABC):
    """Abstract base class for tree extraction methods."""
    
    @abstractmethod
    def extract_tree(
        self, 
        black_box_model: Any, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        **kwargs
    ) -> Any:
        """Extract interpretable tree from black-box model.
        
        Args:
            black_box_model: Trained black-box model.
            X_train: Training features.
            y_train: Training targets.
            **kwargs: Additional parameters.
            
        Returns:
            Extracted tree model.
        """
        pass
    
    @abstractmethod
    def evaluate_fidelity(
        self, 
        black_box_model: Any, 
        extracted_tree: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate fidelity of extracted tree to black-box model.
        
        Args:
            black_box_model: Original black-box model.
            extracted_tree: Extracted tree model.
            X_test: Test features.
            y_test: Test targets.
            
        Returns:
            Dictionary of fidelity metrics.
        """
        pass


class SimpleTreeExtractor(TreeExtractor):
    """Simple tree extraction using individual trees from ensemble."""
    
    def __init__(self, tree_index: int = 0):
        """Initialize simple tree extractor.
        
        Args:
            tree_index: Index of tree to extract from ensemble.
        """
        self.tree_index = tree_index
    
    def extract_tree(
        self, 
        black_box_model: Any, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        **kwargs
    ) -> Any:
        """Extract a single tree from ensemble model.
        
        Args:
            black_box_model: Trained ensemble model.
            X_train: Training features (unused).
            y_train: Training targets (unused).
            **kwargs: Additional parameters (unused).
            
        Returns:
            Individual tree from ensemble.
        """
        if hasattr(black_box_model, 'estimators_'):
            if self.tree_index >= len(black_box_model.estimators_):
                raise ValueError(f"Tree index {self.tree_index} out of range")
            return black_box_model.estimators_[self.tree_index]
        else:
            raise ValueError("Model does not have estimators_ attribute")
    
    def evaluate_fidelity(
        self, 
        black_box_model: Any, 
        extracted_tree: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate fidelity metrics.
        
        Args:
            black_box_model: Original black-box model.
            extracted_tree: Extracted tree model.
            X_test: Test features.
            y_test: Test targets.
            
        Returns:
            Dictionary of fidelity metrics.
        """
        # Predictions
        black_box_pred = black_box_model.predict(X_test)
        tree_pred = extracted_tree.predict(X_test)
        
        # Agreement
        agreement = np.mean(black_box_pred == tree_pred)
        
        # Accuracy comparison
        if hasattr(black_box_model, 'predict_proba'):
            # Classification
            black_box_acc = accuracy_score(y_test, black_box_pred)
            tree_acc = accuracy_score(y_test, tree_pred)
        else:
            # Regression
            black_box_acc = -mean_squared_error(y_test, black_box_pred)
            tree_acc = -mean_squared_error(y_test, tree_pred)
        
        return {
            "agreement": agreement,
            "black_box_accuracy": black_box_acc,
            "tree_accuracy": tree_acc,
            "accuracy_difference": abs(black_box_acc - tree_acc)
        }


class TrepanExtractor(TreeExtractor):
    """Trepan-style tree extraction using synthetic data generation."""
    
    def __init__(
        self, 
        max_depth: int = 5, 
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        n_synthetic_samples: int = 1000,
        random_state: int = 42
    ):
        """Initialize Trepan extractor.
        
        Args:
            max_depth: Maximum tree depth.
            min_samples_split: Minimum samples to split.
            min_samples_leaf: Minimum samples per leaf.
            n_synthetic_samples: Number of synthetic samples to generate.
            random_state: Random seed.
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.n_synthetic_samples = n_synthetic_samples
        self.random_state = random_state
    
    def _generate_synthetic_data(
        self, 
        X_train: np.ndarray, 
        black_box_model: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic data using black-box model.
        
        Args:
            X_train: Training features.
            black_box_model: Black-box model for labeling.
            
        Returns:
            Tuple of (synthetic_X, synthetic_y).
        """
        np.random.seed(self.random_state)
        
        # Generate synthetic features within training distribution
        synthetic_X = []
        for i in range(X_train.shape[1]):
            feature_values = np.random.choice(
                X_train[:, i], 
                size=self.n_synthetic_samples,
                replace=True
            )
            synthetic_X.append(feature_values)
        
        synthetic_X = np.column_stack(synthetic_X)
        
        # Label using black-box model
        synthetic_y = black_box_model.predict(synthetic_X)
        
        return synthetic_X, synthetic_y
    
    def extract_tree(
        self, 
        black_box_model: Any, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        **kwargs
    ) -> Any:
        """Extract tree using Trepan approach.
        
        Args:
            black_box_model: Trained black-box model.
            X_train: Training features.
            y_train: Training targets.
            **kwargs: Additional parameters (unused).
            
        Returns:
            Extracted decision tree.
        """
        # Generate synthetic data
        synthetic_X, synthetic_y = self._generate_synthetic_data(X_train, black_box_model)
        
        # Combine real and synthetic data
        combined_X = np.vstack([X_train, synthetic_X])
        combined_y = np.hstack([y_train, synthetic_y])
        
        # Train decision tree on combined data
        if hasattr(black_box_model, 'predict_proba'):
            # Classification
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state
            )
        else:
            # Regression
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state
            )
        
        tree.fit(combined_X, combined_y)
        return tree
    
    def evaluate_fidelity(
        self, 
        black_box_model: Any, 
        extracted_tree: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate fidelity metrics.
        
        Args:
            black_box_model: Original black-box model.
            extracted_tree: Extracted tree model.
            X_test: Test features.
            y_test: Test targets.
            
        Returns:
            Dictionary of fidelity metrics.
        """
        # Predictions
        black_box_pred = black_box_model.predict(X_test)
        tree_pred = extracted_tree.predict(X_test)
        
        # Agreement
        agreement = np.mean(black_box_pred == tree_pred)
        
        # Accuracy comparison
        if hasattr(black_box_model, 'predict_proba'):
            # Classification
            black_box_acc = accuracy_score(y_test, black_box_pred)
            tree_acc = accuracy_score(y_test, tree_pred)
        else:
            # Regression
            black_box_acc = -mean_squared_error(y_test, black_box_pred)
            tree_acc = -mean_squared_error(y_test, tree_pred)
        
        return {
            "agreement": agreement,
            "black_box_accuracy": black_box_acc,
            "tree_accuracy": tree_acc,
            "accuracy_difference": abs(black_box_acc - tree_acc)
        }


class RuleFitExtractor(TreeExtractor):
    """RuleFit-based tree extraction."""
    
    def __init__(
        self, 
        max_rules: int = 100,
        random_state: int = 42
    ):
        """Initialize RuleFit extractor.
        
        Args:
            max_rules: Maximum number of rules.
            random_state: Random seed.
        """
        if not IMODELS_AVAILABLE:
            raise ImportError("imodels package required for RuleFitExtractor")
        
        self.max_rules = max_rules
        self.random_state = random_state
    
    def extract_tree(
        self, 
        black_box_model: Any, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        **kwargs
    ) -> Any:
        """Extract rules using RuleFit.
        
        Args:
            black_box_model: Trained black-box model (unused).
            X_train: Training features.
            y_train: Training targets.
            **kwargs: Additional parameters (unused).
            
        Returns:
            RuleFit model.
        """
        # Determine if classification or regression
        if len(np.unique(y_train)) <= 10:  # Heuristic for classification
            rulefit = RuleFitClassifier(
                max_rules=self.max_rules,
                random_state=self.random_state
            )
        else:
            rulefit = RuleFitRegressor(
                max_rules=self.max_rules,
                random_state=self.random_state
            )
        
        rulefit.fit(X_train, y_train)
        return rulefit
    
    def evaluate_fidelity(
        self, 
        black_box_model: Any, 
        extracted_tree: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate fidelity metrics.
        
        Args:
            black_box_model: Original black-box model.
            extracted_tree: Extracted RuleFit model.
            X_test: Test features.
            y_test: Test targets.
            
        Returns:
            Dictionary of fidelity metrics.
        """
        # Predictions
        black_box_pred = black_box_model.predict(X_test)
        tree_pred = extracted_tree.predict(X_test)
        
        # Agreement
        agreement = np.mean(black_box_pred == tree_pred)
        
        # Accuracy comparison
        if hasattr(black_box_model, 'predict_proba'):
            # Classification
            black_box_acc = accuracy_score(y_test, black_box_pred)
            tree_acc = accuracy_score(y_test, tree_pred)
        else:
            # Regression
            black_box_acc = -mean_squared_error(y_test, black_box_pred)
            tree_acc = -mean_squared_error(y_test, tree_pred)
        
        # Rule complexity
        n_rules = len(extracted_tree.rules_) if hasattr(extracted_tree, 'rules_') else 0
        
        return {
            "agreement": agreement,
            "black_box_accuracy": black_box_acc,
            "tree_accuracy": tree_acc,
            "accuracy_difference": abs(black_box_acc - tree_acc),
            "n_rules": n_rules
        }


class SHAPTreeExtractor(TreeExtractor):
    """Tree extraction using SHAP feature importance."""
    
    def __init__(
        self, 
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int = 42
    ):
        """Initialize SHAP tree extractor.
        
        Args:
            max_depth: Maximum tree depth.
            min_samples_split: Minimum samples to split.
            min_samples_leaf: Minimum samples per leaf.
            random_state: Random seed.
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP package required for SHAPTreeExtractor")
        
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
    
    def extract_tree(
        self, 
        black_box_model: Any, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        **kwargs
    ) -> Any:
        """Extract tree using SHAP-based feature selection.
        
        Args:
            black_box_model: Trained black-box model.
            X_train: Training features.
            y_train: Training targets.
            **kwargs: Additional parameters (unused).
            
        Returns:
            Extracted decision tree.
        """
        # Calculate SHAP values
        explainer = shap.TreeExplainer(black_box_model)
        shap_values = explainer.shap_values(X_train)
        
        # Get feature importance from SHAP
        if isinstance(shap_values, list):
            # Multi-class case
            feature_importance = np.mean(np.abs(shap_values), axis=0).mean(axis=0)
        else:
            # Binary/single output case
            feature_importance = np.mean(np.abs(shap_values), axis=0)
        
        # Select top features
        top_features = np.argsort(feature_importance)[::-1][:min(10, len(feature_importance))]
        
        # Train tree on selected features
        X_selected = X_train[:, top_features]
        
        if hasattr(black_box_model, 'predict_proba'):
            # Classification
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state
            )
        else:
            # Regression
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state
            )
        
        tree.fit(X_selected, y_train)
        
        # Store feature mapping for later use
        tree.feature_mapping_ = top_features
        
        return tree
    
    def evaluate_fidelity(
        self, 
        black_box_model: Any, 
        extracted_tree: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate fidelity metrics.
        
        Args:
            black_box_model: Original black-box model.
            extracted_tree: Extracted tree model.
            X_test: Test features.
            y_test: Test targets.
            
        Returns:
            Dictionary of fidelity metrics.
        """
        # Use selected features for tree prediction
        if hasattr(extracted_tree, 'feature_mapping_'):
            X_test_selected = X_test[:, extracted_tree.feature_mapping_]
        else:
            X_test_selected = X_test
        
        # Predictions
        black_box_pred = black_box_model.predict(X_test)
        tree_pred = extracted_tree.predict(X_test_selected)
        
        # Agreement
        agreement = np.mean(black_box_pred == tree_pred)
        
        # Accuracy comparison
        if hasattr(black_box_model, 'predict_proba'):
            # Classification
            black_box_acc = accuracy_score(y_test, black_box_pred)
            tree_acc = accuracy_score(y_test, tree_pred)
        else:
            # Regression
            black_box_acc = -mean_squared_error(y_test, black_box_pred)
            tree_acc = -mean_squared_error(y_test, tree_pred)
        
        return {
            "agreement": agreement,
            "black_box_accuracy": black_box_acc,
            "tree_accuracy": tree_acc,
            "accuracy_difference": abs(black_box_acc - tree_acc)
        }
