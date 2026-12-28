"""Verified NSE price-feed symbols for the FYERS RS screener, not master edits."""

# (current NSE symbol, NSE equity ISIN). The historical/master keys stay stable.
# Evidence and issuer distinctions are recorded in the preview acceptance audit.
RS_PRICE_ALIASES = {
    "AJANTAPHARM": ("AJANTPHARM", "INE031B01049"),
    "ANTONY": ("AWHCL", "INE01BK01022"),
    "BOROSIL": ("BOROLTD", "INE02PY01013"),
    "EMS": ("EMSLIMITED", "INE0OV601013"),
    "GUJGASLTD": ("GUJENERGY", "INE844O01030"),
    "ICICIPRULI": ("ICICILIFE", "INE726G01019"),
    "LTIM": ("LTM", "INE214T01019"),
    "SWANENERGY": ("SWANCORP", "INE665A01038"),
    "TATAMOTORS": ("TMPV", "INE155A01022"),
}


def provider_symbol(master_symbol: str) -> str:
    """Replace only known master keys; keep any Yahoo exchange suffix."""
    suffix = ".NS" if master_symbol.endswith(".NS") else ""
    base = master_symbol.removesuffix(".NS")
    return RS_PRICE_ALIASES.get(base, (base, None))[0] + suffix


def provider_tickers(tickers):
    """Do not fetch or rank the same resolved security twice."""
    mapping = {ticker: provider_symbol(ticker) for ticker in tickers}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate resolved NSE symbols in the FYERS RS universe.")
    return mapping
