# FYERS preview optimization audit · 20 December 2026

Scope: `phase1-fyers-performance-optimized` only. This audit does not authorize publishing to production, writing production history, or running the manual full-universe publisher.

| Milestone | Verified preview commits |
| --- | --- |
| Initial cache and quote-call optimization | `8d74a81` |
| Independent dashboard and research module loading | `7c5042b`, `ce87651` |
| Unified read-only historical heatmaps | `b9e4d28` |
| Compact market overview and drilldowns | `557b1be` |
| Additional headline and option-chain cache improvements | `734e35d` |
| Original SMI/PPV parity and completed-week gating | `bdbb350` |

## Verification

- 34 offline tests passed. The real Streamlit-entry smoke test opened the default overview, performed a warm redraw, opened the two trend charts, and loaded the read-only bundled archive when live archive credentials were unavailable.
- Tracked Python files compiled. The FYERS master, Weinstein universe and ranking snapshot integrity scripts passed. The legacy canonical alias and ranking audit scripts require `data/price_symbol_alias_map.csv`, which was absent on the approved preview branch before this work. No substitute mapping was introduced.
- Compared against the starting preview commit `ea2a950`: all original top-level navigation routes remain, and 13 selected regime, sentiment, sector, and microsector formula assignments are unchanged at the syntax-tree level. The stock-selection, RSI/ADX, hourly, and Weinstein engines, master, tracked data, and Streamlit configuration did not change.
- The SMI/PPV engine and parameter file match the original FYERS branch at `aac1307` byte for byte. The scanner now gates the current weekly bar on the final known session and requires that session's data to have arrived. The official 2026 Friday holidays are documented in [NSE cash-market circular CMTR71775](https://archives.nseindia.com/content/circulars/CMTR71775.pdf); new holiday years need explicit calendar maintenance.

## Local performance evidence

One offline run with synthetic prices measured 10.121 s cold and 8.654 s warm for Streamlit AppTest. The fixture recorded one bulk-provider request at cold start and none on the warm redraw. The isolated quote test also verified no automatic quote calls off the overview even after cache expiry. These are local, mocked measurements, not authenticated provider or hosted preview performance.

## Not verified

Authenticated FYERS quotes and option-chain responses, hosted performance and mobile layout, and a real full-universe refresh/publication were not tested in this audit. Production branches and production history were not modified.
