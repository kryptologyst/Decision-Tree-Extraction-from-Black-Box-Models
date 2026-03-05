#!/usr/bin/env python3
"""Quick start script for tree extraction experiments."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.methods.tree_extraction import SimpleTreeExtractor, TrepanExtractor
from src.data.loader import DatasetLoader
from src.eval.evaluator import TreeExtractionEvaluator
from src.viz.visualizer import TreeVisualizer
from src.utils.core import set_seed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def main():
    """Run a quick tree extraction experiment."""
    print("🌳 Decision Tree Extraction XAI Framework")
    print("=" * 50)
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Load Iris dataset
    print("Loading Iris dataset...")
    loader = DatasetLoader()
    X, y, feature_names, metadata = loader.load_iris()
    
    # Preprocess and split data
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Dataset: {metadata['name']}")
    print(f"Features: {metadata['n_features']}")
    print(f"Classes: {metadata['n_classes']}")
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train black-box model
    print("\nTraining Random Forest black-box model...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    train_acc = rf_model.score(X_train, y_train)
    test_acc = rf_model.score(X_test, y_test)
    print(f"Black-box model accuracy: {test_acc:.3f}")
    
    # Extract trees
    print("\nExtracting interpretable trees...")
    
    # Simple tree extraction
    simple_extractor = SimpleTreeExtractor()
    simple_tree = simple_extractor.extract_tree(rf_model, X_train, y_train)
    
    # Trepan extraction
    trepan_extractor = TrepanExtractor(max_depth=5, n_synthetic_samples=1000)
    trepan_tree = trepan_extractor.extract_tree(rf_model, X_train, y_train)
    
    print(f"Simple tree nodes: {simple_tree.tree_.node_count}")
    print(f"Trepan tree nodes: {trepan_tree.tree_.node_count}")
    
    # Evaluate fidelity
    print("\nEvaluating tree fidelity...")
    evaluator = TreeExtractionEvaluator()
    
    simple_metrics = evaluator.evaluate_fidelity(
        rf_model, simple_tree, X_test, y_test, "Simple Tree"
    )
    trepan_metrics = evaluator.evaluate_fidelity(
        rf_model, trepan_tree, X_test, y_test, "Trepan"
    )
    
    # Display results
    print("\nResults Summary:")
    print("-" * 30)
    print(f"Simple Tree - Agreement: {simple_metrics['agreement']:.3f}, "
          f"Accuracy: {simple_metrics['tree_accuracy']:.3f}")
    print(f"Trepan      - Agreement: {trepan_metrics['agreement']:.3f}, "
          f"Accuracy: {trepan_metrics['tree_accuracy']:.3f}")
    
    # Create visualizations
    print("\nCreating visualizations...")
    visualizer = TreeVisualizer()
    
    results_dict = {
        "Simple Tree": simple_metrics,
        "Trepan": trepan_metrics
    }
    
    visualizer.plot_fidelity_comparison(results_dict)
    visualizer.plot_tree_structure(
        trepan_tree, feature_names, metadata['target_names'],
        title="Trepan Extracted Tree Structure"
    )
    
    print("\n✅ Experiment completed successfully!")
    print("Check the assets/plots/ directory for saved visualizations.")
    print("\n⚠️  Remember: This is for research/education only.")
    print("   XAI outputs may be unstable or misleading.")
    print("   Not suitable for regulated decisions without human review.")


if __name__ == "__main__":
    main()
