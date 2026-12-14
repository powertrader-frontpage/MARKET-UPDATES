"""Single source of truth for all SMI + PPV parameters. Edit on FYERS only."""
SMI_LENGTH = 21
SMI_SMOOTHING = 5
SMI_SIGNAL = 5
SMI_OVERBOUGHT = 40.0
SMI_OVERSOLD = -40.0
PPV_LOOKBACK = 10
ROTATION_RS_LENGTH = 20
ROTATION_MOMENTUM_LENGTH = 5
ROTATION_MIN_BARS = 25
BENCHMARK = "^NSEI"
SECTOR_INDEX = {
    "IT": "^CNXIT", "Pharma": "^CNXPHARMA", "Auto": "^CNXAUTO",
    "Metal": "^CNXMETAL", "Energy": "^CNXENERGY", "FMCG": "^CNXFMCG",
    "Realty": "^CNXREALTY", "Financial Services": "NIFTY_FIN_SERVICE.NS",
    "PSU Bank": "^CNXPSUBANK", "Media": "^CNXMEDIA",
    "Infrastructure": "^CNXINFRA", "Consumption": "^CNXCONSUM",
}
