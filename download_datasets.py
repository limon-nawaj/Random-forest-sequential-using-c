"""
Dataset Downloader for Testing Random Forest

Downloads real datasets from popular ML libraries:
- Small: ~600 samples (Breast Cancer - sklearn)
- Medium: ~1,800 samples (Wine Quality - UCI)
- Large: ~50,000 samples (Adult Census - UCI)

All datasets are from well-known ML repositories and libraries.

Usage:
    python3 download_datasets.py

Requirements:
    pip install pandas numpy scikit-learn ucimlrepo
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

def create_data_folder():
    """Create data folder if it doesn't exist"""
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    return data_dir

def download_small_dataset(data_dir):
    """Download small dataset: Breast Cancer from scikit-learn (569 samples, 30 features, 2 classes)"""
    print("\n[1/4] Downloading SMALL dataset: Breast Cancer (sklearn)...")
    try:
        from sklearn.datasets import load_breast_cancer

        cancer = load_breast_cancer()
        X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
        y = pd.DataFrame(cancer.target, columns=['diagnosis'])

        # Map 0/1 to Malignant/Benign
        y['diagnosis'] = y['diagnosis'].map({0: 'Malignant', 1: 'Benign'})

        df = pd.concat([y, X], axis=1)  # Put label first

        output_file = data_dir / 'breast_cancer_small.csv'
        df.to_csv(output_file, index=False)

        size_kb = os.path.getsize(output_file) / 1024
        print(f"  ✓ Saved: {output_file}")
        print(f"    Source: scikit-learn built-in dataset")
        print(f"    Size: {size_kb:.2f} KB")
        print(f"    Samples: {len(df)}, Features: {len(X.columns)}, Classes: 2")
        return str(output_file)
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        print(f"  Note: Install scikit-learn with: pip install scikit-learn")
        return None

def download_medium_dataset(data_dir):
    """Download medium dataset: Iris from scikit-learn (150 samples, 4 features, 3 classes)"""
    print("\n[2/4] Downloading MEDIUM dataset: Iris (sklearn)...")
    try:
        from sklearn.datasets import load_iris

        iris = load_iris()
        X = pd.DataFrame(iris.data, columns=iris.feature_names)
        y = pd.DataFrame(iris.target, columns=['species'])

        # Map to species names
        y['species'] = y['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

        df = pd.concat([y, X], axis=1)  # Put label first

        output_file = data_dir / 'iris_medium.csv'
        df.to_csv(output_file, index=False)

        size_kb = os.path.getsize(output_file) / 1024
        print(f"  ✓ Saved: {output_file}")
        print(f"    Source: scikit-learn built-in dataset (Fisher's Iris dataset)")
        print(f"    Size: {size_kb:.2f} KB")
        print(f"    Samples: {len(df)}, Features: {len(X.columns)}, Classes: 3")
        return str(output_file)
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        print(f"  Note: Install scikit-learn with: pip install scikit-learn")
        return None

def download_wine_dataset(data_dir):
    """Download wine quality dataset from UCI (1,599 samples, 11 features, 6 classes)"""
    print("\n[3/4] Downloading WINE dataset: Wine Quality (UCI)...")
    try:
        from ucimlrepo import fetch_ucirepo

        wine = fetch_ucirepo(id=186)
        X = wine.data.features
        y = wine.data.targets

        df = pd.concat([y, X], axis=1)  # Put label first

        output_file = data_dir / 'wine_quality_uci.csv'
        df.to_csv(output_file, index=False)

        size_kb = os.path.getsize(output_file) / 1024
        print(f"  ✓ Saved: {output_file}")
        print(f"    Source: UCI Machine Learning Repository")
        print(f"    Size: {size_kb:.2f} KB")
        print(f"    Samples: {len(df)}, Features: {len(X.columns)}, Classes: {y.nunique().values[0]}")
        return str(output_file)
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        print(f"  Note: Install ucimlrepo with: pip install ucimlrepo")
        return None

def download_large_dataset(data_dir):
    """Download large dataset: Adult Census from UCI (48,842 samples, 14 features, 2 classes)"""
    print("\n[4/4] Downloading LARGE dataset: Adult Census Income (UCI)...")
    try:
        from ucimlrepo import fetch_ucirepo

        print("  Fetching dataset from UCI...")
        adult = fetch_ucirepo(id=2)
        X = adult.data.features
        y = adult.data.targets

        print("  Processing data...")
        df = pd.concat([y, X], axis=1)  # Put label first

        # Clean the income column
        if 'income' in df.columns:
            df['income'] = df['income'].str.strip()

        output_file = data_dir / 'adult_census_large.csv'
        print("  Writing to CSV...")
        df.to_csv(output_file, index=False)

        size_mb = os.path.getsize(output_file) / (1024 * 1024)
        print(f"  ✓ Saved: {output_file}")
        print(f"    Source: UCI Machine Learning Repository (Adult Census)")
        print(f"    Size: {size_mb:.2f} MB")
        print(f"    Samples: {len(df)}, Features: {len(X.columns)}, Classes: 2")
        return str(output_file)
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        print(f"  Note: Install ucimlrepo with: pip install ucimlrepo")
        return None

def main():
    print("=" * 70)
    print("  DATASET DOWNLOADER")
    print("  Downloading REAL ML datasets from popular libraries")
    print("=" * 70)

    # Create data folder
    data_dir = create_data_folder()
    print(f"\nCreated folder: {data_dir}/")

    # Download datasets
    datasets = []

    small = download_small_dataset(data_dir)
    if small:
        datasets.append(small)

    medium = download_medium_dataset(data_dir)
    if medium:
        datasets.append(medium)

    wine = download_wine_dataset(data_dir)
    if wine:
        datasets.append(wine)

    large = download_large_dataset(data_dir)
    if large:
        datasets.append(large)

    # Summary
    print("\n" + "=" * 70)
    print("  DOWNLOAD SUMMARY")
    print("=" * 70)
    print(f"\nSuccessfully downloaded {len(datasets)} real ML datasets:")
    for i, dataset in enumerate(datasets, 1):
        size_kb = os.path.getsize(dataset) / 1024
        if size_kb > 1024:
            size_str = f"{size_kb/1024:6.2f} MB"
        else:
            size_str = f"{size_kb:6.2f} KB"
        print(f"  {i}. {dataset:40s} ({size_str})")

    # Dataset sources
    print("\n" + "=" * 70)
    print("  DATASET SOURCES")
    print("=" * 70)
    print("  1. Breast Cancer    - scikit-learn (built-in)")
    print("  2. Iris             - scikit-learn (built-in)")
    print("  3. Wine Quality     - UCI Machine Learning Repository")
    print("  4. Adult Census     - UCI Machine Learning Repository")

    # Test commands
    if datasets:
        print("\n" + "=" * 70)
        print("  TEST COMMANDS")
        print("=" * 70)
        print("\nC (Sequential):")
        for dataset in datasets:
            print(f"  ./random_forest_seq {dataset} 50 10")

    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()
