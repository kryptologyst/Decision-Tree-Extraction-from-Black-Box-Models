"""Streamlit demo for tree extraction from black-box models."""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import plot_tree
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import our modules
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.methods.tree_extraction import SimpleTreeExtractor, TrepanExtractor
from src.eval.evaluator import TreeExtractionEvaluator
from src.utils.core import set_seed


# Page configuration
st.set_page_config(
    page_title="Decision Tree Extraction XAI Demo",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 2rem;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🌳 Decision Tree Extraction from Black-Box Models</h1>', unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="warning-box">
    <h4>⚠️ Important Disclaimer</h4>
    <p><strong>This is a research/educational tool only.</strong> XAI outputs may be unstable or misleading. 
    This tool is NOT a substitute for human judgment and should NOT be used for regulated decisions 
    without human review. Always validate explanations and consider multiple perspectives.</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.header("Configuration")

# Dataset selection
dataset = st.sidebar.selectbox(
    "Select Dataset",
    ["Iris", "Wine", "Breast Cancer"],
    help="Choose a dataset for the experiment"
)

# Model parameters
st.sidebar.subheader("Black-Box Model Parameters")
n_estimators = st.sidebar.slider("Number of Trees", 10, 200, 100)
max_depth = st.sidebar.slider("Max Depth", 3, 20, 10)
test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2)

# Extraction method selection
st.sidebar.subheader("Tree Extraction Methods")
use_simple = st.sidebar.checkbox("Simple Tree Extraction", value=True)
use_trepan = st.sidebar.checkbox("Trepan Method", value=True)

# Trepan parameters
if use_trepan:
    st.sidebar.subheader("Trepan Parameters")
    trepan_depth = st.sidebar.slider("Trepan Max Depth", 3, 10, 5)
    n_synthetic = st.sidebar.slider("Synthetic Samples", 100, 2000, 1000)

# Random seed
random_seed = st.sidebar.number_input("Random Seed", value=42, min_value=0)

# Load data function
@st.cache_data
def load_dataset(dataset_name):
    """Load and preprocess dataset."""
    if dataset_name == "Iris":
        data = load_iris()
        feature_names = data.feature_names
        target_names = data.target_names
    elif dataset_name == "Wine":
        data = load_wine()
        feature_names = data.feature_names
        target_names = data.target_names
    elif dataset_name == "Breast Cancer":
        data = load_breast_cancer()
        feature_names = data.feature_names
        target_names = data.target_names
    
    return data.data, data.target, feature_names, target_names

# Main content
if st.button("🚀 Run Experiment", type="primary"):
    
    # Set random seed
    set_seed(random_seed)
    
    # Load data
    with st.spinner("Loading dataset..."):
        X, y, feature_names, target_names = load_dataset(dataset)
        
        # Preprocess data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=random_seed, stratify=y
        )
    
    # Train black-box model
    with st.spinner("Training black-box model..."):
        rf_model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_seed
        )
        rf_model.fit(X_train, y_train)
        
        # Evaluate black-box model
        train_acc = rf_model.score(X_train, y_train)
        test_acc = rf_model.score(X_test, y_test)
    
    # Display dataset info
    st.subheader("📊 Dataset Information")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", len(X))
    with col2:
        st.metric("Features", len(feature_names))
    with col3:
        st.metric("Classes", len(target_names))
    with col4:
        st.metric("Test Samples", len(X_test))
    
    # Display black-box model performance
    st.subheader("🤖 Black-Box Model Performance")
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Train Accuracy", f"{train_acc:.3f}")
    with col2:
        st.metric("Test Accuracy", f"{test_acc:.3f}")
    
    # Extract trees
    extracted_trees = {}
    results = {}
    
    if use_simple:
        with st.spinner("Extracting simple tree..."):
            simple_extractor = SimpleTreeExtractor()
            simple_tree = simple_extractor.extract_tree(rf_model, X_train, y_train)
            extracted_trees["Simple Tree"] = simple_tree
    
    if use_trepan:
        with st.spinner("Extracting tree using Trepan method..."):
            trepan_extractor = TrepanExtractor(
                max_depth=trepan_depth,
                n_synthetic_samples=n_synthetic,
                random_state=random_seed
            )
            trepan_tree = trepan_extractor.extract_tree(rf_model, X_train, y_train)
            extracted_trees["Trepan"] = trepan_tree
    
    # Evaluate extracted trees
    evaluator = TreeExtractionEvaluator()
    
    for method_name, tree in extracted_trees.items():
        with st.spinner(f"Evaluating {method_name}..."):
            metrics = evaluator.evaluate_fidelity(
                rf_model, tree, X_test, y_test, method_name
            )
            results[method_name] = metrics
    
    # Display results
    st.subheader("📈 Extraction Results")
    
    if results:
        # Create comparison table
        results_df = pd.DataFrame(results).T
        st.dataframe(results_df.round(3), use_container_width=True)
        
        # Visualization
        st.subheader("📊 Visualizations")
        
        # Fidelity comparison chart
        fig = go.Figure()
        
        metrics_to_plot = ["agreement", "tree_accuracy", "accuracy_difference"]
        for metric in metrics_to_plot:
            if metric in results_df.columns:
                fig.add_trace(go.Bar(
                    name=metric.replace('_', ' ').title(),
                    x=results_df.index,
                    y=results_df[metric]
                ))
        
        fig.update_layout(
            title="Tree Extraction Fidelity Comparison",
            xaxis_title="Extraction Method",
            yaxis_title="Score",
            barmode='group',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Tree structure visualization
        st.subheader("🌳 Tree Structure Visualization")
        
        method_to_show = st.selectbox(
            "Select method to visualize:",
            list(extracted_trees.keys())
        )
        
        if method_to_show in extracted_trees:
            tree = extracted_trees[method_to_show]
            
            # Create tree plot
            fig, ax = plt.subplots(figsize=(15, 10))
            plot_tree(
                tree,
                feature_names=feature_names,
                class_names=target_names,
                filled=True,
                rounded=True,
                fontsize=10,
                ax=ax
            )
            ax.set_title(f"{method_to_show} Structure", fontsize=16, fontweight='bold')
            
            st.pyplot(fig)
            
            # Tree complexity metrics
            if hasattr(tree, 'tree_'):
                tree_obj = tree.tree_
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Number of Nodes", tree_obj.node_count)
                with col2:
                    st.metric("Number of Leaves", tree_obj.n_leaves)
                with col3:
                    st.metric("Max Depth", tree_obj.max_depth)
                with col4:
                    st.metric("Agreement", f"{results[method_to_show]['agreement']:.3f}")
        
        # Prediction comparison
        st.subheader("🔍 Prediction Comparison")
        
        # Get predictions
        rf_pred = rf_model.predict(X_test)
        tree_pred = extracted_trees[method_to_show].predict(X_test)
        
        # Create confusion matrices
        from sklearn.metrics import confusion_matrix
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Black-box confusion matrix
        cm_rf = confusion_matrix(y_test, rf_pred)
        sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Black-box Model')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Tree confusion matrix
        cm_tree = confusion_matrix(y_test, tree_pred)
        sns.heatmap(cm_tree, annot=True, fmt='d', cmap='Greens', ax=axes[1])
        axes[1].set_title(f'{method_to_show}')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Agreement scatter plot
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(rf_pred, tree_pred, alpha=0.6)
        ax.plot([min(rf_pred), max(rf_pred)], [min(rf_pred), max(rf_pred)], 'r--', alpha=0.8)
        ax.set_xlabel('Black-box Predictions')
        ax.set_ylabel('Tree Predictions')
        ax.set_title('Prediction Agreement')
        
        agreement = np.mean(rf_pred == tree_pred)
        ax.text(0.05, 0.95, f'Agreement: {agreement:.3f}', 
                transform=ax.transAxes, fontsize=12,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        st.pyplot(fig)
    
    else:
        st.warning("No trees were extracted. Please select at least one extraction method.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d;">
    <p><strong>Decision Tree Extraction XAI Framework</strong></p>
    <p>Research/Educational Use Only • Not for Production Decisions</p>
</div>
""", unsafe_allow_html=True)
