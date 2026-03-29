"""
VGG19 model for stock market prediction.

Modernized from the original myVgg19.py:
- TensorFlow 2.x (tensorflow.keras) instead of standalone Keras
- Removed tf.ConfigProto / tf.Session boilerplate
- Uses shared metrics module
"""

import os
import argparse
import time
from datetime import timedelta

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, Conv2D, MaxPooling2D, Flatten
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import backend as K

from utils.dataset_loader import load_image_dataset
from models.metrics import compute_metrics, save_metrics


def build_vgg19(input_shape, nb_classes, seed=None):
    """
    Build a VGG19-style model.

    VGG19 differs from VGG16 by having an extra conv layer in blocks 3, 4, and 5.

    Args:
        input_shape: Tuple (height, width, channels).
        nb_classes: Number of output classes.
        seed: Random seed for reproducibility.

    Returns:
        Keras Model.
    """
    if seed:
        np.random.seed(seed)
        tf.random.set_seed(seed)

    input_layer = Input(shape=input_shape)

    # Block 1
    x = Conv2D(64, (3, 3), activation='relu', padding='same',
               name='block1_conv1')(input_layer)
    x = Conv2D(64, (3, 3), activation='relu', padding='same',
               name='block1_conv2')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), name='block1_pool')(x)

    # Block 2
    x = Conv2D(128, (3, 3), activation='relu', padding='same',
               name='block2_conv1')(x)
    x = Conv2D(128, (3, 3), activation='relu', padding='same',
               name='block2_conv2')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), name='block2_pool')(x)

    # Block 3 (4 conv layers in VGG19)
    x = Conv2D(256, (3, 3), activation='relu', padding='same',
               name='block3_conv1')(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same',
               name='block3_conv2')(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same',
               name='block3_conv3')(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same',
               name='block3_conv4')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), name='block3_pool')(x)

    # Block 4 (4 conv layers in VGG19)
    x = Conv2D(512, (3, 3), activation='relu', padding='same',
               name='block4_conv1')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same',
               name='block4_conv2')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same',
               name='block4_conv3')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same',
               name='block4_conv4')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), name='block4_pool')(x)

    # Block 5 (4 conv layers in VGG19)
    x = Conv2D(512, (3, 3), activation='relu', padding='same',
               name='block5_conv1')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same',
               name='block5_conv2')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same',
               name='block5_conv3')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same',
               name='block5_conv4')(x)

    # Dense layers
    x = Flatten(name='flatten')(x)
    x = Dense(4096, activation='relu', name='fc1')(x)
    x = Dense(4096, activation='relu', name='fc2')(x)
    x = Dense(nb_classes, activation='softmax', name='predictions')(x)

    model = Model(input_layer, x)
    return model


def train_vgg19(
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
    Train and evaluate the VGG19 model.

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

    model = build_vgg19(input_shape, nb_classes)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    log(f"Training VGG19 for {epochs} epochs...")
    model.fit(X_train, Y_train, batch_size=batch_size, epochs=epochs, verbose=1)

    model_name = f"{epochs}ep_{batch_size}bs_vgg19"
    model_path = f"{model_name}.h5"
    model.save(model_path, overwrite=True)
    log(f"Model saved to {model_path}")

    predicted = model.predict(X_test)
    y_pred = np.argmax(predicted, axis=1)
    y_true = np.argmax(Y_test, axis=1)

    metrics = compute_metrics(y_true, y_pred)
    save_metrics(metrics, output_file, model_name)

    elapsed = timedelta(seconds=time.monotonic() - start_time)
    log(f"VGG19 training complete. Duration: {elapsed}")
    log(metrics.summary())

    return metrics


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Train VGG19 for stock market prediction',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('-i', '--input', required=True,
                        help='Dataset directory with train/ and test/ subdirs')
    parser.add_argument('-d', '--dimension', type=int, default=50)
    parser.add_argument('-c', '--channel', type=int, default=3)
    parser.add_argument('-e', '--epochs', type=int, default=10)
    parser.add_argument('-b', '--batch_size', type=int, default=64)
    parser.add_argument('-o', '--output', default='results.txt')
    args = parser.parse_args()

    train_vgg19(
        data_directory=args.input,
        dimension=args.dimension,
        channel=args.channel,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_file=args.output,
    )


if __name__ == '__main__':
    main()
