"""Streamlit multipage entry for the FYERS SMI + PPV Screener."""
import streamlit as st
from fyers_master import load_fyers_master
from smi_ppv_screener import render_smi_ppv_screener

st.set_page_config(page_title="SMI + PPV Screener", page_icon="📊", layout="wide")
try:
    master = load_fyers_master()
    render_smi_ppv_screener(master)
except Exception as exc:
    st.error(f"SMI + PPV Screener could not load: {type(exc).__name__}: {exc}")
