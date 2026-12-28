# FYERS live acceptance · 20 December 2026

Scope: optimized Streamlit preview and `phase1-fyers-performance-optimized` only. No production branch, credentials, master assignments, snapshot history or indicator parameters were changed.

## Hosted checks

- The sleeping preview was ready at the first complete observation, 45.4 seconds after wake (regime panel not visible at 36.9 seconds). Warm browser reload to regime panel: 17.3 seconds. After authentication, switching back to the overview took 6.6 seconds. Rotation workspace controls appeared after 1.6 seconds, and the historical route's load button after another 0.9 seconds. Archive read and heading render took 2.4 seconds; microsector and stock changes took 1.3 and 2.2 seconds.
- The visual fixes in `7ca8f87` cleared the fixed toolbar and widened archive labels. Hosted W51 renders showed all three archived levels: 11 sector, 93 microsector and 441 stock rows. Verified original entry dates and zone colours were shown; the underlying archive was read-only.
- With the FYERS account connected, the service returned NIFTY 50, Bank NIFTY and India VIX quotes. The NIFTY chain returned 21 strikes for both tested expiries. OI PCR was 0.92 for 22 December and 1.01 for 29 December. This verifies authenticated data retrieval and expiry selection on a non-trading day, not live tick delivery during market hours.
- The hosted SMI PPV page displayed the last published result, generated 16 December 2026 at 16:50 UTC: 450 symbols scanned, 2 daily and 4 weekly signals. No new full-universe SMI publication was dispatched.

## Exact RS discrepancy and verified quote aliases

A comparison of the hosted 440-row unfiltered RS export to the 450-key master yielded the ten keys below. No extra tickers were in the export. The frozen [18 December OHLCV snapshot](https://github.com/powertrader-frontpage/MARKET-UPDATES/blob/aac13078aabb21d448d0277aaf4572c6bd01af95/data/ranking_invariance_snapshot.json) independently reproduced 441 with usable prices and 440 ranked. Nine keys had no usable price series; ICICIPRULI had 105 sessions through 17 December, too short for the existing 30-week and longer-reference ranking checks.

| Master key retained | Current provider ticker | Equity ISIN | Primary verification |
| --- | --- | --- | --- |
| AJANTAPHARM | AJANTPHARM | INE031B01049 | [NSE issuer filing](https://nsearchives.nseindia.com/corporate/ixbrl/INTEGRATED_FILING_INDAS_207120_30102026151430_iXBRL_WEB.html) |
| ANTONY | AWHCL | INE01BK01022 | [NSE issuer filing](https://nsearchives.nseindia.com/corporate/ixbrl/INTEGRATED_FILING_INDAS_210709_05112026195431_iXBRL_WEB.html) |
| BOROSIL | BOROLTD | INE02PY01013 | [NSE listing circular](https://nsearchives.nseindia.com/content/circulars/CML64733.pdf#page=4) |
| EMS | EMSLIMITED | INE0OV601013 | [NSE issuer filing](https://nsearchives.nseindia.com/corporate/ixbrl/INTEGRATED_FILING_INDAS_213181_12112026205928_iXBRL_WEB.html) |
| GUJGASLTD | GUJENERGY | INE844O01030 | [NSE symbol change](https://nsearchives.nseindia.com/content/circulars/CML74850.pdf) |
| ICICIPRULI | ICICILIFE | INE726G01019 | [NSE symbol change](https://nsearchives.nseindia.com/content/circulars/CML76967.pdf) |
| LTIM | LTM | INE214T01019 | [NSE symbol change](https://nsearchives.nseindia.com/content/circulars/CML72948.pdf) |
| SWANENERGY | SWANCORP | INE665A01038 | [NSE symbol change](https://nsearchives.nseindia.com/content/circulars/CML69907.pdf) |
| TATAMOTORS | TMPV | INE155A01022 | [NSE symbol change](https://nsearchives.nseindia.com/content/circulars/CML70875.pdf) |
| GFL | No alias applied | Unresolved intended issuer | [NSE lists GFLLIMITED (INE538A01037) and FLUOROCHEM (INE09N301011) separately](https://archives.nseindia.com/content/circulars/CML51846.pdf#page=16) |

The nine replacement price symbols each returned 495–496 vendor daily closes through 18 December 2026 and all 53 recent weekly checkpoints. None was already present in the master; the resulting lookup map has 450 distinct ticker keys. Historical/master symbols and all sector/microsector assignments remain intact. Price caches use the resolved feed symbol to avoid overlaying pre-existing data cached under another key. No old/new time series were manually stitched. The exported CSV exposes both the master key and current NSE symbol.

GFL Limited files as an [NBFC](https://nsearchives.nseindia.com/corporate/ixbrl/INTEGRATED_FILING_NBFC_INDAS_163692_29052026172454_iXBRL_WEB.html). The master groups GFL under Fluorochemicals alongside FLUOROCHEM. Those exchange listings have distinct ISINs, so neither merging the two nor sourcing GFL Limited under that sector without confirmation is justified.
