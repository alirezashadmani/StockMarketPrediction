"""
K-Nearest Neighbors model for stock market prediction.

Modernized from the original knn.py:
- Uses joblib directly instead of deprecated sklearn.externals.joblib
- Uses PIL-based flat dataset loader
- Uses shared metrics module
"""

import os
import argparse
import time
from datetime import timedelta

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from tensorflow.keras.utils import to_categorical

from utils.dataset_loader_flat import load_flat_dataset
from models.metrics import compute_metrics, save_metrics


def train_knn(
    data_directory: str,
    dimension: int = 50,
    output_file: str = "results.txt",
    n_neighbors: int = 5,
    algorithm: str = 'kd_tree',
    progress_callback=None,
):
    """
    Train and evaluate a KNN classifier on candlestick images.

    Args:
        data_directory: Path to dataset with train/ and test/ subdirs.
        dimension: Image dimension (square). Images are flattened.
        output_file: Path to save results.
        n_neighbors: Number of neighbors to use.
        algorithm: Algorithm for neighbor search.
        progress_callback: Optional callable(message) for progress updates.

    Returns:
        MetricsResult with evaluation metrics.
    """
    start_time = time.monotonic()

    def log(msg):
        print(msg)
        if progress_callback:
            progress_callback(msg)

    log("Loading training dataset (flattened)...")
    X_train, y_train_raw, tags = load_flat_dataset(
        os.path.join(data_directory, 'train'), dimension
    )
    nb_classes = len(tags)
    Y_train = to_categorical(y_train_raw, nb_classes)

    log("Loading testing dataset (flattened)...")
    X_test, y_test_raw, _ = load_flat_dataset(
        os.path.join(data_directory, 'test'), dimension
    )
    Y_test = to_categorical(y_test_raw, nb_classes)

    log(f"Classes: {nb_classes}, Train: {len(X_train)}, Test: {len(X_test)}")

    # Train
    log(f"Training KNN (k={n_neighbors}, algorithm={algorithm})...")
    clf = KNeighborsClassifier(n_neighbors=n_neighbors, algorithm=algorithm)
    clf.fit(X_train, Y_train)

    # Evaluate
    predicted = clf.predict(X_test)
    y_pred = np.argmax(predicted, axis=1)
    y_true = np.argmax(Y_test, axis=1)

    metrics = compute_metrics(y_true, y_pred)
    model_name = f"knn_k{n_neighbors}"
    save_metrics(metrics, output_file, model_name)

    elapsed = timedelta(seconds=time.monotonic() - start_time)
    log(f"KNN training complete. Duration: {elapsed}")
    log(metrics.summary())

    return metrics


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Train KNN for stock market prediction',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('-i', '--input', required=True,
                        help='Dataset directory with train/ and test/ subdirs')
    parser.add_argument('-d', '--dimension', type=int, default=50,
                        help='Image dimension')
    parser.add_argument('-k', '--n_neighbors', type=int, default=5,
                        help='Number of neighbors')
    parser.add_argument('-a', '--algorithm', default='kd_tree',
                        help='Neighbor search algorithm')
    parser.add_argument('-o', '--output', default='results.txt',
                        help='Output results file')
    args = parser.parse_args()

    train_knn(
        data_directory=args.input,
        dimension=args.dimension,
        output_file=args.output,
        n_neighbors=args.n_neighbors,
        algorithm=args.algorithm,
    )


if __name__ == '__main__':
    main()
