"""Data loading and preprocessing utilities."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


class DatasetLoader:
    """Dataset loader with metadata support."""
    
    def __init__(self, data_dir: str = "data"):
        """Initialize dataset loader.
        
        Args:
            data_dir: Directory containing datasets.
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
    def load_iris(self) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
        """Load Iris dataset with metadata.
        
        Returns:
            Tuple of (X, y, feature_names, metadata).
        """
        data = load_iris()
        metadata = {
            "name": "Iris",
            "description": "Classic iris flower classification dataset",
            "n_samples": len(data.data),
            "n_features": data.data.shape[1],
            "n_classes": len(np.unique(data.target)),
            "feature_types": ["continuous"] * 4,
            "target_names": data.target_names.tolist(),
            "sensitive_attributes": [],
            "monotonic_features": [],
        }
        return data.data, data.target, data.feature_names.tolist(), metadata
    
    def load_wine(self) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
        """Load Wine dataset with metadata.
        
        Returns:
            Tuple of (X, y, feature_names, metadata).
        """
        data = load_wine()
        metadata = {
            "name": "Wine",
            "description": "Wine classification dataset",
            "n_samples": len(data.data),
            "n_features": data.data.shape[1],
            "n_classes": len(np.unique(data.target)),
            "feature_types": ["continuous"] * data.data.shape[1],
            "target_names": data.target_names.tolist(),
            "sensitive_attributes": [],
            "monotonic_features": [],
        }
        return data.data, data.target, data.feature_names.tolist(), metadata
    
    def load_breast_cancer(self) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
        """Load Breast Cancer dataset with metadata.
        
        Returns:
            Tuple of (X, y, feature_names, metadata).
        """
        data = load_breast_cancer()
        metadata = {
            "name": "Breast Cancer",
            "description": "Breast cancer classification dataset",
            "n_samples": len(data.data),
            "n_features": data.data.shape[1],
            "n_classes": len(np.unique(data.target)),
            "feature_types": ["continuous"] * data.data.shape[1],
            "target_names": data.target_names.tolist(),
            "sensitive_attributes": [],
            "monotonic_features": [],
        }
        return data.data, data.target, data.feature_names.tolist(), metadata
    
    def load_synthetic_tabular(
        self, 
        n_samples: int = 1000, 
        n_features: int = 10, 
        n_classes: int = 2,
        noise: float = 0.1,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
        """Generate synthetic tabular dataset.
        
        Args:
            n_samples: Number of samples.
            n_features: Number of features.
            n_classes: Number of classes.
            noise: Noise level.
            random_state: Random seed.
            
        Returns:
            Tuple of (X, y, feature_names, metadata).
        """
        np.random.seed(random_state)
        
        # Generate features
        X = np.random.randn(n_samples, n_features)
        
        # Generate target with some structure
        weights = np.random.randn(n_features)
        y_logits = X @ weights + np.random.randn(n_samples) * noise
        
        if n_classes == 2:
            y = (y_logits > 0).astype(int)
        else:
            y = np.digitize(y_logits, np.percentile(y_logits, np.linspace(0, 100, n_classes + 1)[1:-1]))
        
        feature_names = [f"feature_{i}" for i in range(n_features)]
        metadata = {
            "name": "Synthetic Tabular",
            "description": f"Synthetic dataset with {n_samples} samples and {n_features} features",
            "n_samples": n_samples,
            "n_features": n_features,
            "n_classes": n_classes,
            "feature_types": ["continuous"] * n_features,
            "target_names": [f"class_{i}" for i in range(n_classes)],
            "sensitive_attributes": [],
            "monotonic_features": [],
        }
        
        return X, y, feature_names, metadata
    
    def save_metadata(self, metadata: Dict[str, Any], filename: str) -> None:
        """Save dataset metadata to JSON file.
        
        Args:
            metadata: Metadata dictionary.
            filename: Output filename.
        """
        with open(self.data_dir / filename, "w") as f:
            json.dump(metadata, f, indent=2)
    
    def load_metadata(self, filename: str) -> Dict[str, Any]:
        """Load dataset metadata from JSON file.
        
        Args:
            filename: Input filename.
            
        Returns:
            Metadata dictionary.
        """
        with open(self.data_dir / filename, "r") as f:
            return json.load(f)


class DataPreprocessor:
    """Data preprocessing pipeline."""
    
    def __init__(self, scaler: Optional[Any] = None):
        """Initialize preprocessor.
        
        Args:
            scaler: Optional pre-fitted scaler.
        """
        self.scaler = scaler or StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_fitted = False
    
    def fit_transform(
        self, 
        X: np.ndarray, 
        y: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fit preprocessor and transform data.
        
        Args:
            X: Feature matrix.
            y: Optional target vector.
            
        Returns:
            Tuple of (X_transformed, y_transformed).
        """
        X_transformed = self.scaler.fit_transform(X)
        
        if y is not None:
            y_transformed = self.label_encoder.fit_transform(y)
            self.is_fitted = True
            return X_transformed, y_transformed
        
        self.is_fitted = True
        return X_transformed, None
    
    def transform(
        self, 
        X: np.ndarray, 
        y: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transform data using fitted preprocessor.
        
        Args:
            X: Feature matrix.
            y: Optional target vector.
            
        Returns:
            Tuple of (X_transformed, y_transformed).
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        X_transformed = self.scaler.transform(X)
        
        if y is not None:
            y_transformed = self.label_encoder.transform(y)
            return X_transformed, y_transformed
        
        return X_transformed, None
    
    def inverse_transform_labels(self, y: np.ndarray) -> np.ndarray:
        """Inverse transform labels.
        
        Args:
            y: Encoded labels.
            
        Returns:
            Original labels.
        """
        return self.label_encoder.inverse_transform(y)


def create_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create train-test split with optional stratification.
    
    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Test set proportion.
        random_state: Random seed.
        stratify: Whether to stratify by target.
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    stratify_param = y if stratify else None
    return train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=stratify_param
    )
