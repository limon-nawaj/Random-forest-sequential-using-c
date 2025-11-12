"""
Random Forest implementation that works with any dataset.
command: python3 random_forest.py churn_100k.csv --n-trees 200 --max-depth 20 --test-size 0.3
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
import time
import sys

def load_and_preprocess_data(filename, label_col=None, test_size=0.2):
    """
    data loader that works with any CSV dataset.
    Returns: X_train, X_test, y_train, y_test, feature_names, label_encoder
    """

    try:
        # Try loading with header
        data = pd.read_csv(filename)

        print(f"\n=== Dataset Loaded ===")
        print(f"Shape: {data.shape}")
        print(f"Columns: {list(data.columns)}")

        # Identify label column
        if label_col is None:
            # Try to auto-detect label column
            possible_label_names = ['label', 'class', 'target', 'diagnosis',
                                   'category', 'y', 'output', 'result', 'quality',
                                   'churn', 'species', 'survived', 'fraud', 'income']

            label_col = None
            for col in data.columns:
                if col.lower() in possible_label_names:
                    label_col = col
                    print(f"Auto-detected label column: '{label_col}'")
                    break

            # If still not found, use first column (common convention)
            if label_col is None:
                label_col = data.columns[0]
                print(f"Using first column as label: '{label_col}'")

        # Separate features and labels
        if isinstance(label_col, str):
            y = data[label_col].copy()
            X = data.drop(columns=[label_col]).copy()
        else:
            y = data.iloc[:, label_col].copy()
            X = data.drop(data.columns[label_col], axis=1).copy()

        feature_names = X.columns.tolist()

        print(f"\n=== Data Split ===")
        print(f"Features: {len(feature_names)} columns")
        print(f"Samples: {len(X)} rows")

        # Handle categorical features (convert to numeric)
        categorical_features = X.select_dtypes(include=['object', 'category']).columns
        if len(categorical_features) > 0:
            print(f"\nConverting {len(categorical_features)} categorical features to numeric:")
            for col in categorical_features:
                print(f"  - {col}: {X[col].nunique()} unique values")
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))

        # Handle missing values
        if X.isnull().any().any():
            print("\nWarning: Missing values detected. Filling with column means...")
            X = X.fillna(X.mean())

        # Encode labels (works for any type: numeric, string, categorical)
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        print(f"\n=== Label Information ===")
        print(f"Original label type: {y.dtype}")
        print(f"Number of classes: {len(label_encoder.classes_)}")
        print(f"Class mapping:")
        for i, label in enumerate(label_encoder.classes_):
            count = np.sum(y_encoded == i)
            print(f"  {label} -> {i} ({count} samples, {count/len(y)*100:.1f}%)")

        # Filter out classes with too few samples (needed for stratified split)
        unique, counts = np.unique(y_encoded, return_counts=True)
        min_samples_per_class = max(2, int(test_size * 10))  # At least 2, or 10x test_size
        rare_classes = unique[counts < min_samples_per_class]

        if len(rare_classes) > 0:
            print(f"\n⚠️  Warning: Removing {len(rare_classes)} rare classes with < {min_samples_per_class} samples")
            print(f"   Rare classes: {[label_encoder.classes_[i] for i in rare_classes]}")

            # Keep only samples from classes with enough samples
            valid_mask = ~np.isin(y_encoded, rare_classes)
            X = X[valid_mask]
            y_encoded = y_encoded[valid_mask]

            # Re-encode labels to have consecutive class indices
            label_encoder_new = LabelEncoder()
            y_encoded = label_encoder_new.fit_transform(y_encoded)
            label_encoder = label_encoder_new

            print(f"   After filtering: {len(X)} samples, {len(label_encoder.classes_)} classes")

        # Convert to numpy arrays
        X = X.values if hasattr(X, 'values') else X
        y = y_encoded

        # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        print(f"\n=== Train/Test Split ===")
        print(f"Train: {len(X_train)} samples ({(1-test_size)*100:.0f}%)")
        print(f"Test:  {len(X_test)} samples ({test_size*100:.0f}%)")

        return X_train, X_test, y_train, y_test, feature_names, label_encoder

    except Exception as e:
        print(f"\nError loading data: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None, None


def train_random_forest(X_train, y_train, n_trees=100, max_depth=None,
                       min_samples_split=2, normalize=False):
    """
    Train Random Forest classifier with optional feature normalization.

    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training labels
    n_trees : int
        Number of trees in the forest
    max_depth : int or None
        Maximum depth of trees (None = unlimited)
    min_samples_split : int
        Minimum samples required to split a node
    normalize : bool
        Whether to normalize features (useful for distance-based algorithms)

    Returns:
    --------
    model, scaler (or None if no normalization)
    """

    print(f"\n=== Training Random Forest ===")
    print(f"Number of trees: {n_trees}")
    print(f"Max depth: {max_depth if max_depth else 'unlimited'}")
    print(f"Min samples split: {min_samples_split}")
    print(f"Feature normalization: {normalize}")

    # Optional normalization
    scaler = None
    if normalize:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        print("Features normalized (mean=0, std=1)")

    # Create and train model
    rf = RandomForestClassifier(
        n_estimators=n_trees,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        max_features='sqrt',
        random_state=42,
        n_jobs=1,
        class_weight='balanced'  # Handle imbalanced datasets
    )

    start_time = time.time()
    rf.fit(X_train, y_train)
    training_time = time.time() - start_time

    print(f"\nTraining completed in {training_time:.2f} seconds")
    print(f"Average time per tree: {training_time/n_trees:.4f} seconds")

    return rf, scaler


def evaluate_model(rf, X_train, X_test, y_train, y_test, label_encoder,
                   feature_names=None, scaler=None):
    """
    Evaluate model and display comprehensive metrics.
    """

    # Apply normalization if used during training
    if scaler is not None:
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)

    # Predictions
    y_train_pred = rf.predict(X_train)
    y_test_pred = rf.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    print(f"\n=== Model Performance ===")
    print(f"Training Accuracy: {train_acc*100:.2f}%")
    print(f"Test Accuracy:     {test_acc*100:.2f}%")

    # Detailed metrics for test set
    print(f"\n=== Test Set Confusion Matrix ===")
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)

    # Classification report
    print(f"\n=== Classification Report ===")
    target_names = [f"{label} ({i})" for i, label in enumerate(label_encoder.classes_)]
    print(classification_report(y_test, y_test_pred, target_names=target_names, zero_division=0))

    # Feature importance
    if feature_names is not None:
        print(f"\n=== Top 10 Most Important Features ===")
        feature_importance = rf.feature_importances_
        indices = np.argsort(feature_importance)[::-1][:10]

        for i, idx in enumerate(indices, 1):
            if idx < len(feature_names):
                print(f"  {i:2d}. {feature_names[idx]:25s} : {feature_importance[idx]:.4f}")
            else:
                print(f"  {i:2d}. Feature {idx:3d}             : {feature_importance[idx]:.4f}")


def main():
    print("=" * 70)
    print("  RANDOM FOREST CLASSIFIER")
    print("  Works with any CSV dataset")
    print("=" * 70)

    # Parse arguments
    if len(sys.argv) < 2:
        print("\nUsage: python3 random_forest.py <csv_file> [options]")
        print("\nOptions:")
        print("  --label-col <name>     Specify label column name or index")
        print("  --n-trees <int>        Number of trees (default: 100)")
        print("  --max-depth <int>      Maximum tree depth (default: None)")
        print("  --test-size <float>    Test set fraction (default: 0.2)")
        print("  --normalize            Normalize features")
        print("\nExamples:")
        print("  python3 random_forest.py data.csv")
        print("  python3 random_forest.py iris.csv --label-col species --n-trees 50")
        print("  python3 random_forest.py titanic.csv --label-col survived --normalize")
        return

    csv_file = sys.argv[1]

    # Parse optional arguments
    label_col = None
    n_trees = 100
    max_depth = None
    test_size = 0.2
    normalize = False

    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == '--label-col' and i + 1 < len(sys.argv):
            label_col = sys.argv[i + 1]
            # Try to convert to int if it's a number
            try:
                label_col = int(label_col)
            except ValueError:
                pass  # Keep as string
            i += 2
        elif sys.argv[i] == '--n-trees' and i + 1 < len(sys.argv):
            n_trees = int(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--max-depth' and i + 1 < len(sys.argv):
            max_depth = int(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--test-size' and i + 1 < len(sys.argv):
            test_size = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--normalize':
            normalize = True
            i += 1
        else:
            print(f"Warning: Unknown option '{sys.argv[i]}'")
            i += 1

    # Load and preprocess data
    X_train, X_test, y_train, y_test, feature_names, label_encoder = \
        load_and_preprocess_data(csv_file, label_col, test_size)

    if X_train is None:
        return

    # Train model
    rf, scaler = train_random_forest(X_train, y_train, n_trees, max_depth,
                                     normalize=normalize)

    # Evaluate model
    evaluate_model(rf, X_train, X_test, y_train, y_test, label_encoder,
                   feature_names, scaler)

    print("\n" + "=" * 70)
    print("  Training completed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()
