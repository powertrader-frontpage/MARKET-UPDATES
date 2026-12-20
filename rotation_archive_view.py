"""Read-only views of saved rotation zones; never recompute archived labels."""
from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

LEVELS = {
    "Sector": ("sector_rotation", "Sector", None, "Current zone"),
    "Microsector": ("micro_sector_rotation", "Micro sector", None, "Zone"),
    "Stock": ("micro_sector_stocks", "Stock", "Micro sector", "Stock Rotation Zone"),
}


def archive_records(snapshots, level):
    """Copy exact source values into a common display schema."""
    key, name_key, group_key, zone_key = LEVELS[level]
    records = []
    for snapshot in snapshots:
        week = snapshot.get("week")
        if not isinstance(week, str) or not week.strip():
            continue
        for row in snapshot.get(key, []):
            if not isinstance(row, Mapping):
                continue
            name = row.get(name_key)
            if not isinstance(name, str) or not name.strip():
                continue
            group = row.get(group_key) if group_key else None
            records.append({
                "Entity": name, "Group": group, "Saved week": week,
                "Captured date": snapshot.get("captured_date"),
                "Data date": snapshot.get("data_date"),
                "Zone": row.get(zone_key), "Zone entry date": row.get("Zone entry date"),
            })
    return pd.DataFrame(records, columns=[
        "Entity", "Group", "Saved week", "Captured date", "Data date",
        "Zone", "Zone entry date",
    ])


def archive_matrix(records):
    """Return text and zone grids with matching axes; do not fill missing periods."""
    if records.empty:
        return pd.DataFrame(), pd.DataFrame()
    rows = records.copy()
    rows["Item"] = [
        f"{name} · {group}" if isinstance(group, str) and group else name
        for name, group in zip(rows["Entity"], rows["Group"])
    ]
    rows["Snapshot"] = [
        f"{week} · {captured}" if isinstance(captured, str) and captured else week
        for week, captured in zip(rows["Saved week"], rows["Captured date"])
    ]
    order = rows.sort_values(["Saved week", "Captured date"], na_position="last")["Snapshot"].drop_duplicates().tolist()
    labels = sorted(rows["Item"].unique(), key=str.casefold)
    text = pd.DataFrame("—", index=labels, columns=order)
    zones = pd.DataFrame(None, index=labels, columns=order, dtype="object")
    for (item, snapshot), cells in rows.groupby(["Item", "Snapshot"], sort=False):
        values = cells[["Zone", "Zone entry date"]].drop_duplicates()
        if len(values) != 1:
            text.loc[item, snapshot] = "Conflicting saved entries"
            continue
        zone, entry = values.iloc[0]
        zones.loc[item, snapshot] = zone if isinstance(zone, str) else None
        if isinstance(zone, str) and zone:
            text.loc[item, snapshot] = f"{zone} · {entry}" if isinstance(entry, str) and entry else zone
        elif isinstance(entry, str) and entry:
            text.loc[item, snapshot] = f"— · {entry}"
    return text, zones


def render_rotation_archive(st, data, zone_css):
    st.header("Historical rotation heatmaps")
    st.caption("Read-only weekly snapshots. Each cell shows the saved zone and its original entry date. The column date is the archive capture date, not a recalculated trading date.")
    snapshots = data.get("snapshots", []) if isinstance(data, Mapping) else []
    snapshots = [s for s in snapshots if isinstance(s, Mapping) and isinstance(s.get("week"), str) and s["week"].strip()]
    if not snapshots:
        st.info("No saved rotation snapshots are available.")
        return
    level = st.segmented_control("Archive level", list(LEVELS), default="Sector", key="history_heatmap_level") or "Sector"
    limit = st.selectbox("Saved weeks", [4, 8, 12, 26, 60], index=2, key="history_heatmap_weeks")
    latest = sorted({s["week"] for s in snapshots})[-limit:]
    records = archive_records([s for s in snapshots if s["week"] in latest], level)
    query = st.text_input("Filter by name or symbol", key="history_heatmap_filter").strip()
    if query:
        contains = records["Entity"].str.contains(query, case=False, regex=False, na=False)
        contains |= records["Group"].fillna("").astype(str).str.contains(query, case=False, regex=False, na=False)
        records = records.loc[contains]
    cells, zones = archive_matrix(records)
    if cells.empty:
        st.info("No saved entries match this view.")
        return
    size = 60
    pages = max(1, (len(cells) + size - 1) // size)
    page = st.selectbox("Page", list(range(1, pages + 1)), key=f"history_heatmap_page_{level}") if pages > 1 else 1
    page = page if 1 <= page <= pages else 1
    visible = cells.iloc[(page - 1) * size:page * size]
    visible_zones = zones.reindex(visible.index)
    st.dataframe(
        visible.style.apply(lambda _: visible_zones.apply(lambda col: col.map(zone_css)), axis=None),
        use_container_width=True, height=min(620, 40 + len(visible) * 35),
        column_config={
            "_index": st.column_config.TextColumn(
                "Stock · microsector" if level == "Stock" else level,
                width={"Sector": 190, "Microsector": 270, "Stock": 330}[level],
            ),
        },
    )
    st.caption(f"{len(cells)} matching entries. A dash means the archive has no saved zone for that item and week.")
    st.download_button(
        "Download saved entries CSV", records.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"fyers_historical_{level.lower()}_rotation.csv", mime="text/csv",
        key="history_heatmap_download",
    )
