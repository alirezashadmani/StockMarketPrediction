"""
DeepCNN model for stock market prediction.

Modernized from the original myDeepCNN.py:
- TensorFlow 2.x (tensorflow.keras) instead of standalone Keras
- Removed tf.ConfigProto / tf.Session boilerplate
- Fixed deprecated layer parameters
- Uses shared metrics module
"""

import os
import argparse
import time
from datetime import timedelta

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, Conv2D, MaxPooling2D, Dropout, Flatten
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

from utils.dataset_loader import load_image_dataset
from models.metrics import compute_metrics, save_metrics


def build_deep_cnn(input_shape, nb_classes, seed=None):
    """
    Build a Deep CNN model for binary classification.

    Architecture: 4 Conv2D blocks with MaxPooling, followed by Dense layers.

    Args:
        input_shape: Tuple (height, width, channels).
        nb_classes: Number of output classes.
        seed: Random seed for reproducibility.

    Returns:
        Compiled Keras Model.
    """
    if seed:
        np.random.seed(seed)
        tf.random.set_seed(seed)

    input_layer = Input(shape=input_shape)

    # Block 1
    x = Conv2D(32, (3, 3), kernel_initializer='glorot_uniform',
               padding='same', activation='relu')(input_layer)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    # Block 2
    x = Conv2D(48, (3, 3), kernel_initializer='glorot_uniform',
               padding='same', activation='relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.25)(x)

    # Block 3
    x = Conv2D(64, (3, 3), kernel_initializer='glorot_uniform',
               padding='same', activation='relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    # Block 4
    x = Conv2D(96, (3, 3), kernel_initializer='glorot_uniform',
               padding='same', activation='relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.25)(x)

    # Flatten + Dense
    x = Flatten()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(nb_classes, activation='softmax')(x)

    model = Model(input_layer, x)
    return model


def train_deep_cnn(
    data_directory: str,
    dimension: int = 50,
    channel: int = 3,
    epochs: int = 10,
    batch_size: int = 64,
    output_file: str = "results.txt",
    learning_rate: float = 1e-4,
    progress_callback=None,
):
    """
    Train and evaluate the DeepCNN model.

    Args:
        data_directory: Path to dataset with train/ and test/ subdirs.
        dimension: Image dimension (square).
        channel: Number of image channels.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        output_file: Path to save results.
        learning_rate: Adam optimizer learning rate.
        progress_callback: Optional callable(message) for progress updates.

    Returns:
        MetricsResult with evaluation metrics.
    """
    start_time = time.monotonic()
    input_shape = (dimension, dimension, channel)

    def log(msg):
        print(msg)
        if progress_callback:
            progress_callback(msg)

    log("Loading training dataset...")
    X_train, y_train, tags = load_image_dataset(
        os.path.join(data_directory, 'train'), dimension
    )
    nb_classes = len(tags)
    Y_train = to_categorical(y_train, nb_classes)

    log("Loading testing dataset...")
    X_test, y_test, _ = load_image_dataset(
        os.path.join(data_directory, 'test'), dimension
    )
    Y_test = to_categorical(y_test, nb_classes)

    log(f"Classes: {nb_classes}, Train: {len(X_train)}, Test: {len(X_test)}")

    # Build and compile
    model = build_deep_cnn(input_shape, nb_classes)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    log(f"Training DeepCNN for {epochs} epochs...")
    model.fit(
        X_train, Y_train,
        batch_size=batch_size,
        epochs=epochs,
        verbose=1,
    )

    # Save model
    model_name = f"{epochs}ep_{batch_size}bs_deepcnn"
    model_path = f"{model_name}.h5"
    model.save(model_path, overwrite=True)
    log(f"Model saved to {model_path}")

    # Evaluate
    predicted = model.predict(X_test)
    y_pred = np.argmax(predicted, axis=1)
    y_true = np.argmax(Y_test, axis=1)

    metrics = compute_metrics(y_true, y_pred)
    save_metrics(metrics, output_file, model_name)

    elapsed = timedelta(seconds=time.monotonic() - start_time)
    log(f"DeepCNN training complete. Duration: {elapsed}")
    log(metrics.summary())

    return metrics


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Train DeepCNN for stock market prediction',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('-i', '--input', required=True,
                        help='Dataset directory with train/ and test/ subdirs')
    parser.add_argument('-d', '--dimension', type=int, default=50,
                        help='Image dimension')
    parser.add_argument('-c', '--channel', type=int, default=3,
                        help='Image channels')
    parser.add_argument('-e', '--epochs', type=int, default=10,
                        help='Number of epochs')
    parser.add_argument('-b', '--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('-o', '--output', default='results.txt',
                        help='Output results file')
    args = parser.parse_args()

    train_deep_cnn(
        data_directory=args.input,
        dimension=args.dimension,
        channel=args.channel,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_file=args.output,
    )


if __name__ == '__main__':
    main()
