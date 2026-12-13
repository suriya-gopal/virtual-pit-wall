# Virtual Pit Wall

Predicting Formula 1 pit stops three laps ahead. CS 441 (Applied Machine Learning),
UIUC, Fall 2026. Suriya Gopal and Parul Mudaliar.

## Setup

```bash
# Option A: conda
conda create -n vpw python=3.11 -y
conda activate vpw
pip install -r requirements.txt
pip install -e .

# Option B: venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Get the data (run once, takes a while)

```bash
python scripts/download_data.py            # all seasons 2022 to 2025
python scripts/download_data.py --season 2024   # or one season at a time
```

This caches raw FastF1 data in `data/cache/` and saves one parquet file per race in
`data/raw/`. Neither folder is committed to git. Once one of us has downloaded it, we can
share `data/raw/` (small) through Box or Google Drive instead of both downloading.

## Run tests

```bash
pytest
```

## Docs

- `docs/spec.md`: task, labels, features, metrics
- `docs/decisions.md`: design notes (data, labels, features, models, evaluation)
