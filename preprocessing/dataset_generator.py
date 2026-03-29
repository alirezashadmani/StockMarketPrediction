"""
Dataset generator: organize candlestick images into train/test class directories.

Takes a directory of images (named with label prefix) and sorts them
into the standard structure:
    target_dir/
        train/
            0/  (down)
            1/  (up)
        test/
            0/
            1/

Refactored from the original generatedata.py with proper function interface.
"""

import os
import argparse
from shutil import copyfile


def generate_dataset(
    path_dir: str,
    origin_dir: str,
    target_dir: str,
    progress_callback=None,
):
    """
    Organize labeled images into train/test class subdirectories.

    Images are expected to have filenames starting with '0' or '1' (the label)
    and containing 'train' or 'test' in the name.

    Args:
        path_dir: Base path containing the origin directory.
        origin_dir: Subdirectory within path_dir containing the source images.
        target_dir: Name of the target directory to create within path_dir.
        progress_callback: Optional callable(msg) for progress updates.

    Returns:
        (train_count, test_count): Number of images sorted into train and test.
    """
    full_target = os.path.join(path_dir, target_dir)

    # Create output directory structure
    for split in ['train', 'test']:
        for cls in ['0', '1']:
            d = os.path.join(full_target, split, cls)
            os.makedirs(d, exist_ok=True)

    full_origin = os.path.join(path_dir, origin_dir)
    count_test = 0
    count_train = 0

    for root, dirs, files in os.walk(full_origin):
        for filename in files:
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            label_char = filename[0]
            if label_char not in ('0', '1'):
                continue

            origin_path = os.path.join(root, filename)

            if 'test' in filename.lower():
                dest = os.path.join(full_target, 'test', label_char, filename)
                copyfile(origin_path, dest)
                count_test += 1
            elif 'train' in filename.lower():
                dest = os.path.join(full_target, 'train', label_char, filename)
                copyfile(origin_path, dest)
                count_train += 1

    msg = f"Dataset generated: {count_train} train, {count_test} test images"
    print(msg)
    if progress_callback:
        progress_callback(msg)

    return count_train, count_test


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Generate train/test dataset from labeled images',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('path_dir', help='Base directory path')
    parser.add_argument('origin_dir', help='Source subdirectory with images')
    parser.add_argument('target_dir', help='Target subdirectory name')
    args = parser.parse_args()

    generate_dataset(args.path_dir, args.origin_dir, args.target_dir)


if __name__ == '__main__':
    main()
