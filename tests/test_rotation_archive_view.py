import json
import pandas as pd
from copy import deepcopy
from pathlib import Path

from rotation_archive_view import archive_matrix, archive_records


def test_real_archive_keeps_each_saved_zone_and_entry_date():
    data = json.loads((Path(__file__).resolve().parents[1] / "data/weekly_rotation_history.json").read_text())
    original = deepcopy(data)
    for level, key, zone_key in [
        ("Sector", "sector_rotation", "Current zone"),
        ("Microsector", "micro_sector_rotation", "Zone"),
        ("Stock", "micro_sector_stocks", "Stock Rotation Zone"),
    ]:
        data_rows = archive_records(data["snapshots"], level)
        source = [row for snapshot in data["snapshots"] for row in snapshot[key]]
        assert data_rows["Zone"].fillna("").tolist() == [r.get(zone_key) or "" for r in source]
        assert data_rows["Zone entry date"].fillna("").tolist() == [r.get("Zone entry date") or "" for r in source]
        matrix, zones = archive_matrix(data_rows)
        assert not matrix.empty
        for snap in data["snapshots"]:
            assert f"{snap['week']} · {snap['captured_date']}" in matrix.columns
        assert zones.index.equals(matrix.index)
    assert data == original


def test_same_stock_different_microsector_and_missing_week_remain_distinct():
    samples = [
        {"week": "2026-W01", "captured_date": "03 Jan 2026", "micro_sector_stocks": [
            {"Stock": "XYZ", "Micro sector": "A", "Stock Rotation Zone": "Improving", "Zone entry date": "02 Jan 2026"},
            {"Stock": "XYZ", "Micro sector": "B", "Stock Rotation Zone": "Weakening", "Zone entry date": "31 Dec 2025"},
        ]},
        {"week": "2026-W02", "captured_date": "09 Jan 2026", "micro_sector_stocks": [
            {"Stock": "XYZ", "Micro sector": "A", "Stock Rotation Zone": "Lagging"},
        ]},
    ]
    matrix, zones = archive_matrix(archive_records(samples, "Stock"))
    assert list(matrix.index) == ["XYZ · A", "XYZ · B"]
    assert matrix.iloc[0, 0] == "Improving · 02 Jan 2026"
    assert matrix.iloc[1, 1] == "—"
    assert zones.iloc[1, 0] == "Weakening"
    assert pd.isna(zones.iloc[1, 1])


def test_conflicting_archive_cells_are_not_reclassified():
    samples = [{"week": "2026-W01", "sector_rotation": [
        {"Sector": "Pharma", "Current zone": "Leading"},
        {"Sector": "Pharma", "Current zone": "Lagging"},
    ]}]
    matrix, zones = archive_matrix(archive_records(samples, "Sector"))
    assert matrix.iloc[0, 0] == "Conflicting saved entries"
    assert pd.isna(zones.iloc[0, 0])


def test_streamlit_renders_the_saved_archive():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string("""
import json
import streamlit as st
from rotation_archive_view import render_rotation_archive
from pathlib import Path
data = json.loads(Path("data/weekly_rotation_history.json").read_text())
render_rotation_archive(st, data, lambda zone: "background-color: #166534" if zone == "Leading" else "")
""").run(timeout=25)
    assert not at.exception
    assert "Historical rotation heatmaps" in at.header[0].value
    assert len(at.dataframe) == 1
    assert any("2026-W" in column for column in at.dataframe[0].value.columns)
