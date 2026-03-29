"""
Create binary labels from stock OHLCV data.

Label = 1 if the closing price goes UP after the sequence window.
Label = 0 if the closing price goes DOWN or stays the same.

Replaces deprecated pandas df.ix with df.iloc.
"""

import os
import argparse

import pandas as pd


def create_labels(
    csv_path: str,
    seq_len: int = 20,
    output_path: str = None,
):
    """
    Generate binary label file from a stock CSV.

    For each sequence window of length seq_len, the label is:
        1 if Close[i + seq_len] > Close[i + seq_len - 1]
        0 otherwise

    Args:
        csv_path: Path to the OHLCV CSV file.
        seq_len: Length of the candlestick window.
        output_path: Path for the output label file.
                     If None, auto-generates from csv_path.

    Returns:
        output_path: Path to the generated label file.
        count: Number of labels generated.
    """
    basename = os.path.basename(csv_path)
    name_no_ext = basename.replace('.csv', '')

    if output_path is None:
        output_path = f"{name_no_ext}_label_{seq_len}.txt"

    # Remove existing label file to avoid appending to stale data
    if os.path.exists(output_path):
        os.remove(output_path)

    df = pd.read_csv(csv_path, parse_dates=True, index_col=0)
    df = df.fillna(0)
    df.reset_index(inplace=True)

    # Normalize column names
    col_map = {}
    for col in df.columns:
        if col.lower() == 'close':
            col_map[col] = 'Close'
    df.rename(columns=col_map, inplace=True)

    count = 0
    with open(output_path, 'w') as f:
        for i in range(len(df)):
            c = df.iloc[i:i + seq_len + 1]
            if len(c) == seq_len + 1:
                starting = c['Close'].iloc[-2]
                end_value = c['Close'].iloc[-1]
                label = 1 if end_value > starting else 0

                f.write(f"{name_no_ext}-{i},{label}\n")
                count += 1

    print(f"Created {count} labels → {output_path}")
    return output_path, count


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Create binary labels from OHLCV CSV data',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('-i', '--input', required=True,
                        help='Path to OHLCV CSV file')
    parser.add_argument('-l', '--seq_len', type=int, default=20,
                        help='Sequence length')
    parser.add_argument('-o', '--output', default=None,
                        help='Output label file path')
    args = parser.parse_args()

    create_labels(
        csv_path=args.input,
        seq_len=args.seq_len,
        output_path=args.output,
    )


if __name__ == '__main__':
    main()
