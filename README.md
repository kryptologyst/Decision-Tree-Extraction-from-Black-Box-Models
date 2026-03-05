# Decision Tree Extraction from Black-Box Models

Comprehensive framework for extracting interpretable decision trees from black-box machine learning models. This project focuses on **post-hoc local/global interpretability** through **rule/tree extraction** methods.

## ⚠️ Important Disclaimer

**This is a research/educational tool only.** XAI outputs may be unstable or misleading. This framework is NOT a substitute for human judgment and should NOT be used for regulated decisions without human review. Always validate explanations and consider multiple perspectives.

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Decision-Tree-Extraction-from-Black-Box-Models.git
cd Decision-Tree-Extraction-from-Black-Box-Models

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### Basic Usage

```python
from src.methods.tree_extraction import SimpleTreeExtractor, TrepanExtractor
from src.data.loader import DatasetLoader
from sklearn.ensemble import RandomForestClassifier

# Load data
loader = DatasetLoader()
X, y, feature_names, metadata = loader.load_iris()

# Train black-box model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X, y)

# Extract interpretable tree
extractor = TrepanExtractor(max_depth=5)
tree = extractor.extract_tree(rf_model, X, y)

# Evaluate fidelity
from src.eval.evaluator import TreeExtractionEvaluator
evaluator = TreeExtractionEvaluator()
metrics = evaluator.evaluate_fidelity(rf_model, tree, X, y)
print(f"Agreement: {metrics['agreement']:.3f}")
```

### Run Complete Experiment

```bash
python scripts/run_experiment.py
```

### Launch Interactive Demo

```bash
streamlit run demo/streamlit_demo.py
```

## 📁 Project Structure

```
├── src/                          # Source code
│   ├── methods/                  # Tree extraction methods
│   │   ├── tree_extraction.py    # Core extraction algorithms
│   │   └── __init__.py
│   ├── data/                     # Data loading and preprocessing
│   │   ├── loader.py            # Dataset loaders
│   │   └── __init__.py
│   ├── eval/                     # Evaluation framework
│   │   ├── evaluator.py         # Fidelity and stability metrics
│   │   └── __init__.py
│   ├── viz/                      # Visualization utilities
│   │   ├── visualizer.py        # Plotting functions
│   │   └── __init__.py
│   └── utils/                    # Core utilities
│       ├── core.py              # Configuration and logging
│       └── __init__.py
├── configs/                      # Configuration files
│   └── config.yaml              # Main experiment config
├── scripts/                      # Experiment scripts
│   └── run_experiment.py        # Main experiment runner
├── demo/                         # Interactive demos
│   └── streamlit_demo.py        # Streamlit web app
├── tests/                        # Unit tests
├── assets/                       # Generated plots and reports
├── data/                         # Dataset storage
├── requirements.txt              # Python dependencies
├── pyproject.toml               # Project configuration
└── README.md                    # This file
```

## Tree Extraction Methods

### 1. Simple Tree Extraction
Extracts individual trees from ensemble models (e.g., Random Forest).

**Pros:** Fast, simple, preserves original tree structure
**Cons:** May not capture ensemble behavior well

### 2. Trepan Method
Generates synthetic data using the black-box model and trains a new decision tree.

**Pros:** Better fidelity to black-box model, handles complex decision boundaries
**Cons:** Computationally expensive, requires synthetic data generation

### 3. RuleFit Extraction
Extracts interpretable rules using the RuleFit algorithm.

**Pros:** Human-readable rules, good interpretability
**Cons:** Requires imodels package, may produce many rules

### 4. SHAP-based Tree Extraction
Uses SHAP feature importance to guide tree construction.

**Pros:** Leverages feature importance, good for high-dimensional data
**Cons:** Requires SHAP package, may miss feature interactions

## Evaluation Metrics

### Fidelity Metrics
- **Agreement:** Percentage of predictions where tree matches black-box model
- **Accuracy Difference:** Difference in accuracy between tree and black-box model
- **Jensen-Shannon Divergence:** Probability distribution similarity (for classification)

### Stability Metrics
- **Cross-seed Agreement:** Consistency across different random seeds
- **Coefficient of Variation:** Stability measure for key metrics

### Complexity Metrics
- **Number of Nodes:** Tree size measure
- **Number of Leaves:** Interpretability proxy
- **Average Depth:** Tree complexity indicator

## Supported Datasets

### Built-in Datasets
- **Iris:** Classic 4-feature, 3-class flower classification
- **Wine:** 13-feature wine quality classification
- **Breast Cancer:** 30-feature medical classification

### Synthetic Data
- Configurable tabular data generation
- Customizable number of samples, features, and classes
- Controlled noise levels

## 🛠️ Configuration

The framework uses YAML configuration files for easy experimentation:

```yaml
# configs/config.yaml
experiment:
  name: "tree_extraction_experiment"
  seed: 42

data:
  dataset: "iris"  # iris, wine, breast_cancer, synthetic
  test_size: 0.2

black_box:
  model_type: "random_forest"
  random_forest:
    n_estimators: 100
    max_depth: 10

extraction_methods:
  simple_tree:
    enabled: true
  trepan:
    enabled: true
    max_depth: 5
    n_synthetic_samples: 1000
```

## Visualization Features

### Static Plots
- Decision tree structure visualization
- Fidelity comparison charts
- Prediction agreement scatter plots
- Confusion matrix comparisons
- Feature importance plots

### Interactive Visualizations
- Plotly-based interactive charts
- Method comparison dashboards
- Real-time parameter adjustment

### Reports
- HTML summary reports
- Comprehensive evaluation tables
- Exportable results (JSON, CSV)

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_tree_extraction.py
```

## Development

### Code Quality
- **Black** for code formatting
- **Ruff** for linting
- **Type hints** throughout
- **Google-style docstrings**

### Pre-commit Hooks
```bash
pip install pre-commit
pre-commit install
```

## 🔧 Advanced Usage

### Custom Extraction Methods

```python
from src.methods.tree_extraction import TreeExtractor

class CustomExtractor(TreeExtractor):
    def extract_tree(self, black_box_model, X_train, y_train, **kwargs):
        # Implement your extraction logic
        pass
    
    def evaluate_fidelity(self, black_box_model, extracted_tree, X_test, y_test):
        # Implement your evaluation logic
        pass
```

### Custom Datasets

```python
from src.data.loader import DatasetLoader

loader = DatasetLoader()
# Add your custom dataset loading logic
```

### Custom Evaluation Metrics

```python
from src.eval.evaluator import TreeExtractionEvaluator

evaluator = TreeExtractionEvaluator()
# Add custom metrics to the evaluator
```

## Research Background

This framework implements several state-of-the-art methods for extracting interpretable models from black-box systems:

1. **Trepan:** Craven, M., & Shavlik, J. (1996). Extracting tree-structured representations of trained neural networks.
2. **RuleFit:** Friedman, J. H., & Popescu, B. E. (2008). Predictive learning via rule ensembles.
3. **SHAP:** Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Scikit-learn team for the excellent ML library
- SHAP developers for interpretability tools
- Streamlit team for the web framework
- The broader XAI research community

## Support

For questions, issues, or contributions:
- Open an issue on GitHub
- Check the documentation
- Review the example notebooks

---

**Remember:** This tool is for research and education only. Always validate explanations and consider multiple perspectives when making decisions based on XAI outputs.
# Decision-Tree-Extraction-from-Black-Box-Models
