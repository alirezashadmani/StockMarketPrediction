"""
ResNet50-style model for stock market prediction.

Modernized from the original resnet50.py:
- TensorFlow 2.x (tensorflow.keras) instead of standalone Keras
- Removed tf.ConfigProto / tf.Session boilerplate
- Fixed deprecated layer parameters (subsample → strides)
- Uses shared metrics module
"""

import os
import argparse
import time
from datetime import timedelta

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, Conv2D, MaxPooling2D, AveragePooling2D,
    ZeroPadding2D, Flatten, Activation, add, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import backend as K

from utils.dataset_loader import load_image_dataset
from models.metrics import compute_metrics, save_metrics


def identity_block(input_tensor, kernel_size, filters, stage, block):
    """
    Identity block: no conv layer at shortcut.

    Args:
        input_tensor: Input tensor.
        kernel_size: Kernel size of middle conv layer.
        filters: List of 3 filter sizes.
        stage: Stage label for layer naming.
        block: Block label for layer naming.
    """
    filters1, filters2, filters3 = filters
    bn_axis = 3 if K.image_data_format() == 'channels_last' else 1
    conv_name = f'res{stage}{block}_branch'
    bn_name = f'bn{stage}{block}_branch'

    x = Conv2D(filters1, (1, 1), name=conv_name + '2a')(input_tensor)
    x = BatchNormalization(axis=bn_axis, name=bn_name + '2a')(x)
    x = Activation('relu')(x)

    x = Conv2D(filters2, kernel_size, padding='same',
               name=conv_name + '2b')(x)
    x = BatchNormalization(axis=bn_axis, name=bn_name + '2b')(x)
    x = Activation('relu')(x)

    x = Conv2D(filters3, (1, 1), name=conv_name + '2c')(x)
    x = BatchNormalization(axis=bn_axis, name=bn_name + '2c')(x)

    x = add([x, input_tensor])
    x = Activation('relu')(x)
    return x


def conv_block(input_tensor, kernel_size, filters, stage, block,
               strides=(2, 2)):
    """
    Conv block: conv layer at shortcut.

    Args:
        input_tensor: Input tensor.
        kernel_size: Kernel size of middle conv layer.
        filters: List of 3 filter sizes.
        stage: Stage label for layer naming.
        block: Block label for layer naming.
        strides: Strides for the first conv layer.
    """
    filters1, filters2, filters3 = filters
    bn_axis = 3 if K.image_data_format() == 'channels_last' else 1
    conv_name = f'res{stage}{block}_branch'
    bn_name = f'bn{stage}{block}_branch'

    x = Conv2D(filters1, (1, 1), strides=strides,
               name=conv_name + '2a')(input_tensor)
    x = BatchNormalization(axis=bn_axis, name=bn_name + '2a')(x)
    x = Activation('relu')(x)

    x = Conv2D(filters2, kernel_size, padding='same',
               name=conv_name + '2b')(x)
    x = BatchNormalization(axis=bn_axis, name=bn_name + '2b')(x)
    x = Activation('relu')(x)

    x = Conv2D(filters3, (1, 1), name=conv_name + '2c')(x)
    x = BatchNormalization(axis=bn_axis, name=bn_name + '2c')(x)

    shortcut = Conv2D(filters3, (1, 1), strides=strides,
                      name=conv_name + '1')(input_tensor)
    shortcut = BatchNormalization(axis=bn_axis,
                                 name=bn_name + '1')(shortcut)

    x = add([x, shortcut])
    x = Activation('relu')(x)
    return x


def build_resnet50(input_shape, nb_classes, seed=None):
    """
    Build a ResNet50-style model.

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

    bn_axis = 3 if K.image_data_format() == 'channels_last' else 1

    input_layer = Input(shape=input_shape)

    x = ZeroPadding2D((3, 3))(input_layer)
    x = Conv2D(64, (7, 7), strides=(2, 2), name='conv1')(x)
    x = BatchNormalization(axis=bn_axis, name='bn_conv1')(x)
    x = Activation('relu')(x)

    # Stage 2
    x = conv_block(x, 3, [64, 64, 256], stage=2, block='a', strides=(1, 1))
    x = identity_block(x, 3, [64, 64, 256], stage=2, block='b')
    x = identity_block(x, 3, [64, 64, 256], stage=2, block='c')

    # Stage 3
    x = conv_block(x, 3, [128, 128, 512], stage=3, block='a')
    x = identity_block(x, 3, [128, 128, 512], stage=3, block='b')
    x = identity_block(x, 3, [128, 128, 512], stage=3, block='c')
    x = identity_block(x, 3, [128, 128, 512], stage=3, block='d')

    # Stage 4
    x = conv_block(x, 3, [256, 256, 1024], stage=4, block='a')
    x = identity_block(x, 3, [256, 256, 1024], stage=4, block='b')
    x = identity_block(x, 3, [256, 256, 1024], stage=4, block='c')
    x = identity_block(x, 3, [256, 256, 1024], stage=4, block='d')
    x = identity_block(x, 3, [256, 256, 1024], stage=4, block='e')
    x = identity_block(x, 3, [256, 256, 1024], stage=4, block='f')

    # Stage 5
    x = conv_block(x, 3, [512, 512, 2048], stage=5, block='a')
    x = identity_block(x, 3, [512, 512, 2048], stage=5, block='b')
    x = identity_block(x, 3, [512, 512, 2048], stage=5, block='c')

    x = Flatten()(x)
    x = Dense(nb_classes, activation='softmax', name='fc_out')(x)

    model = Model(input_layer, x)
    return model


def train_resnet50(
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
    Train and evaluate the ResNet50 model.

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

    model = build_resnet50(input_shape, nb_classes)
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    log(f"Training ResNet50 for {epochs} epochs...")
    model.fit(X_train, Y_train, batch_size=batch_size, epochs=epochs, verbose=1)

    model_name = f"{epochs}ep_{batch_size}bs_resnet50"
    model_path = f"{model_name}.h5"
    model.save(model_path, overwrite=True)
    log(f"Model saved to {model_path}")

    predicted = model.predict(X_test)
    y_pred = np.argmax(predicted, axis=1)
    y_true = np.argmax(Y_test, axis=1)

    metrics = compute_metrics(y_true, y_pred)
    save_metrics(metrics, output_file, model_name)

    elapsed = timedelta(seconds=time.monotonic() - start_time)
    log(f"ResNet50 training complete. Duration: {elapsed}")
    log(metrics.summary())

    return metrics


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Train ResNet50 for stock market prediction',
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

    train_resnet50(
        data_directory=args.input,
        dimension=args.dimension,
        channel=args.channel,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_file=args.output,
    )


if __name__ == '__main__':
    main()
