# Project

A reproducible data-science project combining tabular machine learning,
geospatial analysis, and US Census data — with model interpretability (SHAP)
and distribution-free uncertainty quantification via conformal prediction
(MAPIE).

> Rename this project and flesh out this description once the scope is set.

## Project structure

```
.
├── config.py              # Loads .env; canonical paths & API keys
├── requirements.txt       # Python dependencies
├── .env.example           # Template for environment variables (copy to .env)
├── .gitignore
├── data/
│   ├── raw/               # Immutable source data (git-ignored)
│   ├── processed/         # Cleaned/derived data (git-ignored)
│   └── external/          # Third-party reference data (tracked)
├── notebooks/             # Jupyter notebooks for exploration & reporting
├── src/                   # Importable project source code (Python package)
├── outputs/
│   ├── figures/           # Generated plots & maps
│   └── tables/            # Generated tables & summaries
└── tests/                 # pytest test suite
```

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env        # then edit .env and add your keys
```

> **Note:** `geopandas` and the gradient-boosting libraries
> (`xgboost`, `lightgbm`, `catboost`) have system-level dependencies. If `pip`
> install fails, consider installing them via `conda` / `mamba`.

## Configuration

All paths and secrets are centralized in [`config.py`](config.py), which loads
variables from `.env` at import time. Import it anywhere instead of hard-coding
paths:

```python
import config

df = pd.read_csv(config.RAW_DATA_DIR / "source.csv")
fig.savefig(config.FIGURES_DIR / "result.png")
api_key = config.CENSUS_API_KEY
```

Run `python config.py` to print the resolved paths and create any missing
directories (`config.ensure_dirs()`).

### Environment variables

| Variable          | Purpose                                  | Required |
| ----------------- | ---------------------------------------- | -------- |
| `CENSUS_API_KEY`  | US Census Bureau API access              | for Census data |
| `DATA_DIR`        | Override the data directory (`data`)     | no       |
| `OUTPUT_DIR`      | Override the output directory (`outputs`)| no       |

## Testing

```bash
pytest
```

## Data policy

`data/raw/` and `data/processed/` are **git-ignored** — keep large or sensitive
data out of version control. The folders are preserved via `.gitkeep` files.
Small, shareable reference data may live in `data/external/`, which is tracked.

## Key dependencies

- **ML / stats:** scikit-learn, statsmodels, xgboost, lightgbm, catboost
- **Data I/O:** pandas, numpy, pyreadstat (SPSS/Stata/SAS), requests, census
- **Geospatial:** geopandas, mapclassify
- **Visualization:** matplotlib
- **Interpretability & uncertainty:** shap, mapie (conformal prediction)
- **Tooling:** python-dotenv, pytest
