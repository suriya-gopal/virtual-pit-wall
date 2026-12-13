"""Download FastF1 race data for all project seasons (or one season).

Each race runs with a time limit and automatic retries, because F1's servers sometimes
leave a request hanging forever. Rerunning is always safe: saved races are skipped.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --season 2024
    python scripts/download_data.py --timeout 300 --pause 10
"""
import argparse

from vpw import config, data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, help="single season to download")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--timeout", type=int, default=240,
                        help="seconds before a stuck race is killed and retried")
    parser.add_argument("--pause", type=int, default=5,
                        help="seconds to wait between races")
    args = parser.parse_args()

    data.enable_cache()
    seasons = [args.season] if args.season else config.ALL_SEASONS

    all_failed = {}
    for season in seasons:
        failed = data.download_season(
            season, overwrite=args.overwrite, pause_s=args.pause, timeout_s=args.timeout
        )
        if failed:
            all_failed[season] = failed

    if all_failed:
        print("\nFailed rounds (re-run the script to retry):", all_failed)
    else:
        print("\nAll races downloaded.")


if __name__ == "__main__":
    main()
