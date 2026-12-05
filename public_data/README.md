# Canonical Market Intelligence Terminal — Public Data

Public, read-only, machine-readable snapshots for the canonical Indian F&O dashboard.

## Dataset index

[Open the JSON dataset index](index.json)

## Canonical stock universe

- [Stock classifications (CSV)](stock-classifications.csv)
- [Stock classifications (JSON)](stock-classifications.json)

## Dynamic dashboard snapshots

The following files are published when the matching dashboard section refreshes successfully:

| Dataset | CSV | JSON |
|---|---|---|
| Sector rotation | [CSV](sector-rotation.csv) | [JSON](sector-rotation.json) |
| Microsector rotation | [CSV](microsector-rotation.csv) | [JSON](microsector-rotation.json) |
| F&O stock rotation | [CSV](stock-rotation.csv) | [JSON](stock-rotation.json) |
| HVQ + PPV scan | [CSV](hvq-ppv.csv) | [JSON](hvq-ppv.json) |
| Daily MACD | [CSV](momentum-daily.csv) | [JSON](momentum-daily.json) |
| Weekly MACD | [CSV](momentum-weekly.csv) | [JSON](momentum-weekly.json) |
| Fresh Breakdown | [CSV](fresh-breakdown.csv) | [JSON](fresh-breakdown.json) |

## Universe validation

- 221 unique F&O stocks
- 11 sectors
- 54 microsectors
- Source of truth: `data/fno_sector_microsector_master.csv`

## Freshness and access

Dynamic JSON files contain `generated_at`, `record_count`, `metadata`, and `records`. Updates are throttled to limit GitHub commits. A dataset may not exist until its dashboard section has completed a successful refresh.

Anyone can read and download these files. Public readers cannot modify this repository unless separately granted GitHub write permission. These are static snapshots, not a live API.

Never place API keys, access tokens, Streamlit secrets, personal information, or private configuration in this directory.
