"""Unit tests for tree extraction methods."""

import pytest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.methods.tree_extraction import (
    SimpleTreeExtractor, 
    TrepanExtractor
)
from src.eval.evaluator import TreeExtractionEvaluator
from src.data.loader import DatasetLoader


class TestSimpleTreeExtractor:
    """Test cases for SimpleTreeExtractor."""
    
    def setup_method(self):
        """Set up test data."""
        X, y = make_classification(
            n_samples=100, 
            n_features=5, 
            n_classes=2, 
            random_state=42
        )
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        self.rf_model = RandomForestClassifier(n_estimators=10, random_state=42)
        self.rf_model.fit(self.X_train, self.y_train)
        
        self.extractor = SimpleTreeExtractor()
    
    def test_extract_tree(self):
        """Test tree extraction."""
        tree = self.extractor.extract_tree(
            self.rf_model, self.X_train, self.y_train
        )
        
        assert tree is not None
        assert hasattr(tree, 'predict')
        assert hasattr(tree, 'tree_')
    
    def test_evaluate_fidelity(self):
        """Test fidelity evaluation."""
        tree = self.extractor.extract_tree(
            self.rf_model, self.X_train, self.y_train
        )
        
        metrics = self.extractor.evaluate_fidelity(
            self.rf_model, tree, self.X_test, self.y_test
        )
        
        assert 'agreement' in metrics
        assert 'black_box_accuracy' in metrics
        assert 'tree_accuracy' in metrics
        assert 'accuracy_difference' in metrics
        
        assert 0 <= metrics['agreement'] <= 1
        assert 0 <= metrics['black_box_accuracy'] <= 1
        assert 0 <= metrics['tree_accuracy'] <= 1
        assert metrics['accuracy_difference'] >= 0
    
    def test_invalid_tree_index(self):
        """Test invalid tree index."""
        extractor = SimpleTreeExtractor(tree_index=100)
        
        with pytest.raises(ValueError):
            extractor.extract_tree(
                self.rf_model, self.X_train, self.y_train
            )


class TestTrepanExtractor:
    """Test cases for TrepanExtractor."""
    
    def setup_method(self):
        """Set up test data."""
        X, y = make_classification(
            n_samples=100, 
            n_features=5, 
            n_classes=2, 
            random_state=42
        )
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        self.rf_model = RandomForestClassifier(n_estimators=10, random_state=42)
        self.rf_model.fit(self.X_train, self.y_train)
        
        self.extractor = TrepanExtractor(
            max_depth=3,
            n_synthetic_samples=100,
            random_state=42
        )
    
    def test_extract_tree(self):
        """Test tree extraction."""
        tree = self.extractor.extract_tree(
            self.rf_model, self.X_train, self.y_train
        )
        
        assert tree is not None
        assert hasattr(tree, 'predict')
        assert hasattr(tree, 'tree_')
    
    def test_evaluate_fidelity(self):
        """Test fidelity evaluation."""
        tree = self.extractor.extract_tree(
            self.rf_model, self.X_train, self.y_train
        )
        
        metrics = self.extractor.evaluate_fidelity(
            self.rf_model, tree, self.X_test, self.y_test
        )
        
        assert 'agreement' in metrics
        assert 'black_box_accuracy' in metrics
        assert 'tree_accuracy' in metrics
        assert 'accuracy_difference' in metrics
        
        assert 0 <= metrics['agreement'] <= 1
        assert 0 <= metrics['black_box_accuracy'] <= 1
        assert 0 <= metrics['tree_accuracy'] <= 1
        assert metrics['accuracy_difference'] >= 0
    
    def test_synthetic_data_generation(self):
        """Test synthetic data generation."""
        synthetic_X, synthetic_y = self.extractor._generate_synthetic_data(
            self.X_train, self.rf_model
        )
        
        assert synthetic_X.shape[0] == self.extractor.n_synthetic_samples
        assert synthetic_X.shape[1] == self.X_train.shape[1]
        assert len(synthetic_y) == self.extractor.n_synthetic_samples


class TestTreeExtractionEvaluator:
    """Test cases for TreeExtractionEvaluator."""
    
    def setup_method(self):
        """Set up test data."""
        X, y = make_classification(
            n_samples=100, 
            n_features=5, 
            n_classes=2, 
            random_state=42
        )
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        self.rf_model = RandomForestClassifier(n_estimators=10, random_state=42)
        self.rf_model.fit(self.X_train, self.y_train)
        
        self.evaluator = TreeExtractionEvaluator()
    
    def test_evaluate_fidelity(self):
        """Test fidelity evaluation."""
        tree = self.rf_model.estimators_[0]
        
        metrics = self.evaluator.evaluate_fidelity(
            self.rf_model, tree, self.X_test, self.y_test, "test_method"
        )
        
        assert 'agreement' in metrics
        assert 'black_box_accuracy' in metrics
        assert 'tree_accuracy' in metrics
        assert 'accuracy_difference' in metrics
        
        assert 0 <= metrics['agreement'] <= 1
        assert 0 <= metrics['black_box_accuracy'] <= 1
        assert 0 <= metrics['tree_accuracy'] <= 1
        assert metrics['accuracy_difference'] >= 0
    
    def test_evaluate_complexity(self):
        """Test complexity evaluation."""
        tree = self.rf_model.estimators_[0]
        
        metrics = self.evaluator.evaluate_complexity(tree, "test_method")
        
        assert 'n_nodes' in metrics
        assert 'n_leaves' in metrics
        assert 'max_depth' in metrics
        assert 'complexity_score' in metrics
        
        assert metrics['n_nodes'] > 0
        assert metrics['n_leaves'] > 0
        assert metrics['max_depth'] > 0
        assert metrics['complexity_score'] > 0
    
    def test_create_leaderboard(self):
        """Test leaderboard creation."""
        tree1 = self.rf_model.estimators_[0]
        tree2 = self.rf_model.estimators_[1]
        
        # Evaluate both trees
        self.evaluator.evaluate_fidelity(
            self.rf_model, tree1, self.X_test, self.y_test, "method1"
        )
        self.evaluator.evaluate_fidelity(
            self.rf_model, tree2, self.X_test, self.y_test, "method2"
        )
        
        # Create leaderboard
        leaderboard = self.evaluator.create_leaderboard(["method1", "method2"])
        
        assert len(leaderboard) == 2
        assert 'method' in leaderboard.columns
        assert 'agreement' in leaderboard.columns


class TestDatasetLoader:
    """Test cases for DatasetLoader."""
    
    def setup_method(self):
        """Set up test loader."""
        self.loader = DatasetLoader()
    
    def test_load_iris(self):
        """Test Iris dataset loading."""
        X, y, feature_names, metadata = self.loader.load_iris()
        
        assert X.shape[1] == 4
        assert len(np.unique(y)) == 3
        assert len(feature_names) == 4
        assert 'name' in metadata
        assert metadata['name'] == 'Iris'
    
    def test_load_synthetic(self):
        """Test synthetic dataset generation."""
        X, y, feature_names, metadata = self.loader.load_synthetic_tabular(
            n_samples=100,
            n_features=5,
            n_classes=2
        )
        
        assert X.shape == (100, 5)
        assert len(np.unique(y)) == 2
        assert len(feature_names) == 5
        assert metadata['n_samples'] == 100
        assert metadata['n_features'] == 5
        assert metadata['n_classes'] == 2


if __name__ == "__main__":
    pytest.main([__file__])
