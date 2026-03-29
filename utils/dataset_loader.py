"""
Image dataset loader for CNN-based models.

Loads images from a directory structure like:
    base_dir/
        class_0/
            img1.png
            img2.png
        class_1/
            img3.png
            img4.png

Returns numpy arrays ready for CNN training.
Replaces the deprecated scipy.misc.imread with PIL.
"""

import os
from collections import defaultdict

import numpy as np
from PIL import Image


def load_image_dataset(base_dir: str, img_size: int = 50):
    """
    Load images from a directory structure into numpy arrays.

    Args:
        base_dir: Path to the dataset directory (e.g., 'dataset/train').
                  Should contain subdirectories named by class label.
        img_size: Target image dimension (images are resized to img_size x img_size).

    Returns:
        X: numpy array of shape (N, img_size, img_size, 3), float32
        y: numpy array of shape (N,), int labels
        tags: sorted list of class names (subdirectory names)
    """
    d = defaultdict(list)

    for root, subdirs, files in os.walk(base_dir):
        for filename in files:
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                continue
            file_path = os.path.join(root, filename)
            if not file_path.startswith(base_dir):
                continue
            suffix = file_path[len(base_dir):].lstrip(os.sep)
            label = suffix.split(os.sep)[0]
            d[label].append(file_path)

    tags = sorted(d.keys())

    X = []
    y = []

    for class_index, class_name in enumerate(tags):
        filenames = d[class_name]
        for filepath in filenames:
            try:
                img = Image.open(filepath).convert('RGB')
                img = img.resize((img_size, img_size), Image.LANCZOS)
                img_array = np.array(img, dtype=np.float32)
                assert img_array.shape == (img_size, img_size, 3), \
                    f"Unexpected shape {img_array.shape} for {filepath}"
                X.append(img_array)
                y.append(class_index)
            except Exception as e:
                print(f"Warning: Could not load {filepath}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    return X, y, tags
