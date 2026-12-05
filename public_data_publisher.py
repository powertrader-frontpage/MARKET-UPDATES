"""Publish read-only, throttled market-data snapshots to a separate GitHub branch."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

REPOSITORY = "powertrader-frontpage/MARKET-UPDATES"
PUBLIC_BRANCH = "canonical-public-data"
PUBLIC_ROOT = "public_data"
IST = ZoneInfo("Asia/Kolkata")
API_ROOT = f"https://api.github.com/repos/{REPOSITORY}/contents"


def _token() -> str:
    # GitHub Actions supplies its short-lived repository token as GH_TOKEN.
    for key in ("GH_TOKEN", "GITHUB_TOKEN", "MARKET_HISTORY_GITHUB_TOKEN"):
        value = os.environ.get(key, "").strip()
        if value:
            return value
    # Retain Streamlit Secrets support for dashboard-triggered publishing.
    for key in ("MARKET_HISTORY_GITHUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
        try:
            value = str(st.secrets[key]).strip()
            if value:
                return value
        except Exception:
            continue
    return ""


def _headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _records(frame: pd.DataFrame) -> list[dict]:
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return []
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _read_existing(session: requests.Session, headers: dict, path: str):
    response = session.get(f"{API_ROOT}/{path}", headers=headers,
                           params={"ref": PUBLIC_BRANCH}, timeout=20)
    if response.status_code == 404:
        return None, None
    response.raise_for_status()
    payload = response.json()
    raw = base64.b64decode(payload.get("content", "")).decode("utf-8")
    return json.loads(raw), payload.get("sha")


def _read_sha(session: requests.Session, headers: dict, path: str) -> str | None:
    response = session.get(f"{API_ROOT}/{path}", headers=headers,
                           params={"ref": PUBLIC_BRANCH}, timeout=20)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json().get("sha")


def _write_file(session: requests.Session, headers: dict, path: str,
                content: str, sha: str | None, message: str) -> None:
    body = {
        "message": message,
        "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
        "branch": PUBLIC_BRANCH,
    }
    if sha:
        body["sha"] = sha
    response = session.put(f"{API_ROOT}/{path}", headers=headers,
                           json=body, timeout=25)
    response.raise_for_status()


def publish_dataset(dataset: str, frame: pd.DataFrame, metadata: dict | None = None,
                    min_interval_seconds: int = 900) -> tuple[bool, str]:
    """Publish one JSON + CSV dataset; throttle updates and skip unchanged data."""
    token = _token()
    if not token:
        return False, "Public data publisher needs MARKET_HISTORY_GITHUB_TOKEN in Streamlit Secrets."
    slug = re.sub(r"[^a-z0-9-]+", "-", str(dataset).strip().lower()).strip("-")
    if not slug:
        return False, "Invalid public dataset name."
    records = _records(frame)
    canonical = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    now = datetime.now(IST)
    json_path = f"{PUBLIC_ROOT}/{slug}.json"
    csv_path = f"{PUBLIC_ROOT}/{slug}.csv"
    session = requests.Session()
    headers = _headers(token)
    try:
        previous, previous_sha = _read_existing(session, headers, json_path)
        csv_sha = _read_sha(session, headers, csv_path)
        if previous and previous.get("content_sha256") == fingerprint and csv_sha is not None:
            return True, f"{slug}: unchanged; existing public snapshot retained."
        if previous and previous.get("generated_at"):
            old = datetime.fromisoformat(str(previous["generated_at"]).replace("Z", "+00:00"))
            if old.tzinfo is None:
                old = old.replace(tzinfo=IST)
            elapsed = (now - old.astimezone(IST)).total_seconds()
            if elapsed < max(0, int(min_interval_seconds)):
                return True, f"{slug}: changed, publication deferred by the {min_interval_seconds // 60}-minute throttle."
        payload = {
            "schema_version": 1,
            "dataset": slug,
            "generated_at": now.isoformat(),
            "timezone": "Asia/Kolkata",
            "source": "Canonical Market Intelligence Terminal",
            "record_count": len(records),
            "content_sha256": fingerprint,
            "metadata": metadata or {},
            "records": records,
        }
        json_text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        csv_text = frame.to_csv(index=False, lineterminator="\n") if isinstance(frame, pd.DataFrame) else ""
        _write_file(session, headers, json_path, json_text, previous_sha,
                    f"Publish {slug} public JSON snapshot")
        _write_file(session, headers, csv_path, csv_text, csv_sha,
                    f"Publish {slug} public CSV snapshot")
        return True, f"{slug}: published {len(records)} records at {now.strftime('%Y-%m-%d %H:%M IST')}."
    except Exception as exc:
        return False, f"{slug}: publication failed ({exc.__class__.__name__})."
    finally:
        session.close()
