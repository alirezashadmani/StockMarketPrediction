"""
Convert OHLCV stock data to candlestick chart images.

Uses mplfinance (modern replacement for mpl_finance).
Replaces deprecated pandas df.ix with df.iloc.
"""

import os
import argparse

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np


def ohlc_to_candlestick(
    csv_path: str,
    seq_len: int = 20,
    dataset_type: str = 'training',
    dimension: int = 50,
    use_volume: bool = False,
    output_base: str = 'dataset',
    progress_callback=None,
):
    """
    Convert OHLCV CSV data to candlestick chart images.

    The CSV must have columns: Date, Open, High, Low, Close, Volume.

    Args:
        csv_path: Path to the OHLCV CSV file.
        seq_len: Number of trading days per candlestick window.
        dataset_type: 'training' or 'testing'.
        dimension: Image dimension (width = height = dimension pixels).
        use_volume: Whether to overlay volume bars.
        output_base: Base directory for output images.
        progress_callback: Optional callable(current, total) for progress updates.

    Returns:
        output_dir: Path to the directory where images were saved.
        count: Number of images generated.
    """
    # Extract symbol from filename
    basename = os.path.basename(csv_path)
    symbol = basename.split('_')[0]

    # Build output directory
    output_dir = os.path.join(
        output_base, f"{seq_len}_{dimension}", symbol, dataset_type
    )
    os.makedirs(output_dir, exist_ok=True)

    # Read CSV
    df = pd.read_csv(csv_path, parse_dates=True, index_col=0)
    df = df.fillna(0)
    df.reset_index(inplace=True)

    # Ensure proper column names
    col_map = {}
    for col in df.columns:
        cl = col.lower()
        if cl == 'date':
            col_map[col] = 'Date'
        elif cl == 'open':
            col_map[col] = 'Open'
        elif cl == 'high':
            col_map[col] = 'High'
        elif cl == 'low':
            col_map[col] = 'Low'
        elif cl == 'close':
            col_map[col] = 'Close'
        elif cl == 'volume':
            col_map[col] = 'Volume'
    df.rename(columns=col_map, inplace=True)

    plt.style.use('dark_background')
    my_dpi = 96
    count = 0
    total = len(df)
    name_base = basename.replace('.csv', '')

    for i in range(0, len(df)):
        c = df.iloc[i:i + seq_len]
        if len(c) == seq_len:
            fig, ax = plt.subplots(
                figsize=(dimension / my_dpi, dimension / my_dpi),
                dpi=my_dpi,
            )

            # Draw candlesticks manually using bar charts
            for idx in range(len(c)):
                row = c.iloc[idx]
                color = '#77d879' if row['Close'] >= row['Open'] else '#db3f3f'

                # Draw the wick (high-low line)
                ax.plot(
                    [idx, idx],
                    [row['Low'], row['High']],
                    color=color, linewidth=0.5,
                )
                # Draw the body (open-close bar)
                body_bottom = min(row['Open'], row['Close'])
                body_height = abs(row['Close'] - row['Open'])
                if body_height < 1e-10:
                    body_height = (row['High'] - row['Low']) * 0.01
                ax.bar(
                    idx, body_height, bottom=body_bottom,
                    color=color, width=0.8, edgecolor=color,
                )

            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.xaxis.set_visible(False)
            ax.yaxis.set_visible(False)
            ax.grid(False)
            ax.axis('off')

            if use_volume and 'Volume' in c.columns:
                ax2 = ax.twinx()
                for idx in range(len(c)):
                    row = c.iloc[idx]
                    color = '#77d879' if row['Close'] >= row['Open'] else '#db3f3f'
                    ax2.bar(idx, row['Volume'], color=color, alpha=0.3, width=0.8)
                ax2.set_xticklabels([])
                ax2.set_yticklabels([])
                ax2.xaxis.set_visible(False)
                ax2.yaxis.set_visible(False)
                ax2.grid(False)
                ax2.axis('off')

            png_path = os.path.join(output_dir, f"{name_base}-{i}.png")
            fig.savefig(png_path, pad_inches=0, transparent=False,
                        bbox_inches='tight')
            plt.close(fig)
            count += 1

            if progress_callback and count % 50 == 0:
                progress_callback(count, total)

    print(f"Generated {count} candlestick images in {output_dir}")
    return output_dir, count


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Convert OHLCV data to candlestick chart images',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('-i', '--input', required=True,
                        help='Path to OHLCV CSV file')
    parser.add_argument('-l', '--seq_len', type=int, default=20,
                        help='Sequence length (trading days per window)')
    parser.add_argument('-t', '--dataset_type', default='training',
                        choices=['training', 'testing'],
                        help='Dataset type')
    parser.add_argument('-d', '--dimension', type=int, default=50,
                        help='Image dimension in pixels')
    parser.add_argument('-v', '--use_volume', action='store_true',
                        help='Include volume overlay')
    parser.add_argument('-o', '--output_base', default='dataset',
                        help='Base output directory')
    args = parser.parse_args()

    ohlc_to_candlestick(
        csv_path=args.input,
        seq_len=args.seq_len,
        dataset_type=args.dataset_type,
        dimension=args.dimension,
        use_volume=args.use_volume,
        output_base=args.output_base,
    )


if __name__ == '__main__':
    main()
