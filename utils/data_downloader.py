"""
Stock data downloader using yfinance.

Replaces the deprecated fix_yahoo_finance and pandas_datareader approach.
"""

import os
import time
import argparse

import pandas as pd
import yfinance as yf


def download_stock_data(
    ticker: str,
    start_date: str,
    end_date: str,
    output_path: str,
    max_attempts: int = 5,
    overwrite: bool = False,
):
    """
    Download historical stock data from Yahoo Finance.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', '2880.TW').
        start_date: Start date in 'YYYY-MM-DD' format.
        end_date: End date in 'YYYY-MM-DD' format.
        output_path: Path to save the CSV file.
        max_attempts: Maximum download retry attempts.
        overwrite: If False and file exists, skip download.

    Returns:
        Path to the saved CSV file.
    """
    if os.path.exists(output_path) and not overwrite:
        print(f"File already exists: {output_path}")
        return output_path

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    for attempt in range(max_attempts):
        try:
            data = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                progress=False,
            )
            if data.empty:
                raise ValueError(f"No data returned for {ticker}")

            data.to_csv(output_path)
            print(f"Downloaded {ticker} data to {output_path} "
                  f"({len(data)} rows)")
            return output_path

        except Exception as e:
            if attempt < max_attempts - 1:
                print(f"Attempt {attempt + 1}/{max_attempts} failed: {e}")
                time.sleep(2)
            else:
                raise RuntimeError(
                    f"Failed to download {ticker} after {max_attempts} attempts: {e}"
                )


def main():
    """CLI entry point for downloading stock data."""
    parser = argparse.ArgumentParser(
        description='Download stock data from Yahoo Finance',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('-t', '--ticker', required=True, nargs='+',
                        help='Ticker symbol(s) to download')
    parser.add_argument('-sd', '--start_date', default='2000-01-01',
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('-ed', '--end_date', default='2024-12-31',
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('-o', '--output_dir', default='stockdatas',
                        help='Output directory for CSV files')
    parser.add_argument('-p', '--prefix', default='',
                        help='Prefix to add to output filenames')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing files')
    args = parser.parse_args()

    for ticker in args.ticker:
        suffix = f"_{args.prefix}" if args.prefix else ""
        fname = os.path.join(args.output_dir, f"{ticker}{suffix}.csv")
        download_stock_data(
            ticker=ticker,
            start_date=args.start_date,
            end_date=args.end_date,
            output_path=fname,
            overwrite=args.overwrite,
        )


if __name__ == '__main__':
    main()
