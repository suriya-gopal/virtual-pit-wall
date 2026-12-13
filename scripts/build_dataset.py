"""Build data/processed/table.parquet from data/raw/ and print a summary.

Usage:
    python scripts/build_dataset.py
"""
import pandas as pd

from vpw import config, dataset


def main() -> None:
    table = dataset.build_table()
    pd.set_option("display.width", 200)
    print(f"Saved {len(table):,} eligible rows to {config.PROCESSED_DIR / 'table.parquet'}\n")
    print(pd.read_csv(config.PROCESSED_DIR / "data_summary.csv", index_col=0).to_string())
    print("\nPit events (for the label audit):", config.PROCESSED_DIR / "pit_events.csv")


if __name__ == "__main__":
    main()
