# Canonical Market Intelligence Terminal — Public Data

This directory contains **public, read-only, machine-readable snapshots** for the canonical Indian F&O dashboard.

## Current dataset

- [Stock classifications (CSV)](stock-classifications.csv)
- [Stock classifications (JSON)](stock-classifications.json)
- [Dataset index (JSON)](index.json)

## Universe validation

- 221 unique F&O stocks
- 11 sectors
- 54 microsectors
- Source of truth: `data/fno_sector_microsector_master.csv`

## Important

These files are static repository snapshots, not a live API. They are readable and downloadable by anyone. Public readers cannot modify this repository unless they separately have GitHub write permission. Do not place API keys, access tokens, Streamlit secrets, personal information, or private configuration in this directory.

Raw URLs are stable for automated readers:

- CSV: https://raw.githubusercontent.com/powertrader-frontpage/MARKET-UPDATES/phase1-canonical-microsector-preview/public_data/stock-classifications.csv
- JSON: https://raw.githubusercontent.com/powertrader-frontpage/MARKET-UPDATES/phase1-canonical-microsector-preview/public_data/stock-classifications.json
- Index: https://raw.githubusercontent.com/powertrader-frontpage/MARKET-UPDATES/phase1-canonical-microsector-preview/public_data/index.json
