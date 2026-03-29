"""
Random Forest model for stock market prediction.

Modernized from the original randomforest.py:
- Uses joblib directly instead of deprecated sklearn.externals.joblib
- Uses PIL-based flat dataset loader
- Uses shared metrics module
"""

import os
import argparse
import time
from datetime import timedelta

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras.utils import to_categorical

from utils.dataset_loader_flat import load_flat_dataset
from models.metrics import compute_metrics, save_metrics


def train_random_forest(
    data_directory: str,
    dimension: int = 50,
    output_file: str = "results.txt",
    n_estimators: int = 100,
    progress_callback=None,
):
    """
    Train and evaluate a Random Forest classifier on candlestick images.

    Args:
        data_directory: Path to dataset with train/ and test/ subdirs.
        dimension: Image dimension (square). Images are flattened.
        output_file: Path to save results.
        n_estimators: Number of trees in the forest.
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
    log(f"Training Random Forest (n_estimators={n_estimators})...")
    clf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1)
    clf.fit(X_train, Y_train)

    # Save model
    model_name = f"randomforest_{n_estimators}trees"
    model_path = f"{model_name}.pkl"
    joblib.dump(clf, model_path)
    log(f"Model saved to {model_path}")

    # Evaluate
    predicted = clf.predict(X_test)
    y_pred = np.argmax(predicted, axis=1)
    y_true = np.argmax(Y_test, axis=1)

    metrics = compute_metrics(y_true, y_pred)
    save_metrics(metrics, output_file, model_name)

    elapsed = timedelta(seconds=time.monotonic() - start_time)
    log(f"Random Forest training complete. Duration: {elapsed}")
    log(metrics.summary())

    return metrics


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Train Random Forest for stock market prediction',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('-i', '--input', required=True,
                        help='Dataset directory with train/ and test/ subdirs')
    parser.add_argument('-d', '--dimension', type=int, default=50,
                        help='Image dimension')
    parser.add_argument('-n', '--n_estimators', type=int, default=100,
                        help='Number of trees')
    parser.add_argument('-o', '--output', default='results.txt',
                        help='Output results file')
    args = parser.parse_args()

    train_random_forest(
        data_directory=args.input,
        dimension=args.dimension,
        output_file=args.output,
        n_estimators=args.n_estimators,
    )


if __name__ == '__main__':
    main()
