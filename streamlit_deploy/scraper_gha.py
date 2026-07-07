"""
Scraper versi "single-shot" untuk dijalankan oleh GitHub Actions terjadwal
(bukan loop tak berhenti seperti scraper/twitch_scraper.py di versi PySpark).

Tiap run:
  1. Ambil snapshot top streams dari Twitch Helix API.
  2. Append ke data/streams_log.csv (dibuat kalau belum ada).
  3. Buang baris yang lebih tua dari LOG_RETENTION_DAYS (supaya file tidak
     membengkak tanpa batas dan setiap `git commit` tetap ringan).

GitHub Actions workflow (.github/workflows/scrape.yml) yang men-commit &
push perubahan file ini ke repo -- sehingga Streamlit app (yang baca file
ini langsung dari repo) selalu punya data terbaru tanpa perlu proses
background sendiri.

ENV yang dibutuhkan (di-set sebagai GitHub Secrets):
  TWITCH_CLIENT_ID, TWITCH_CLIENT_SECRET
"""

import os
import sys
import datetime as dt

import requests
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config_light import LOG_CSV_PATH, LOG_RETENTION_DAYS  # noqa: E402

CLIENT_ID = os.environ.get("TWITCH_CLIENT_ID")
CLIENT_SECRET = os.environ.get("TWITCH_CLIENT_SECRET")

TOKEN_URL = "https://id.twitch.tv/oauth2/token"
STREAMS_URL = "https://api.twitch.tv/helix/streams"

PAGE_LIMIT = 100
PAGES_PER_RUN = 3  # ~300 stream teratas per run, cukup untuk demo & hemat rate limit

COLUMNS = [
    "stream_id", "user_login", "game_name", "tags", "language",
    "viewer_count", "started_at", "captured_at",
]


def get_app_access_token() -> str:
    resp = requests.post(
        TOKEN_URL,
        params={"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET, "grant_type": "client_credentials"},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def fetch_top_streams(token: str) -> list[dict]:
    headers = {"Authorization": f"Bearer {token}", "Client-Id": CLIENT_ID}
    all_streams, cursor = [], None
    for _ in range(PAGES_PER_RUN):
        params = {"first": PAGE_LIMIT}
        if cursor:
            params["after"] = cursor
        resp = requests.get(STREAMS_URL, headers=headers, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        all_streams.extend(payload.get("data", []))
        cursor = payload.get("pagination", {}).get("cursor")
        if not cursor:
            break
    return all_streams


def normalize(raw: dict, captured_at: str) -> dict:
    return {
        "stream_id": raw["id"],
        "user_login": raw["user_login"],
        "game_name": raw.get("game_name") or "unknown",
        "tags": ";".join(raw.get("tags", [])),
        "language": raw.get("language", "unknown"),
        "viewer_count": int(raw.get("viewer_count", 0)),
        "started_at": raw.get("started_at"),
        "captured_at": captured_at,
    }


def prune_old_rows(df: pd.DataFrame) -> pd.DataFrame:
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=LOG_RETENTION_DAYS)
    captured = pd.to_datetime(df["captured_at"], utc=True, errors="coerce")
    return df[captured >= cutoff]


def main():
    if not CLIENT_ID or not CLIENT_SECRET:
        print("[scraper_gha] ERROR: TWITCH_CLIENT_ID / TWITCH_CLIENT_SECRET tidak diset.", file=sys.stderr)
        sys.exit(1)

    try:
        token = get_app_access_token()
        streams = fetch_top_streams(token)
    except requests.RequestException as e:
        # Sengaja exit 1 (bukan raise mentah) supaya log GitHub Actions jelas,
        # TAPI tidak mengubah/merusak streams_log.csv yang sudah ada.
        print(f"[scraper_gha] gagal fetch dari Twitch API: {e}", file=sys.stderr)
        sys.exit(1)

    if not streams:
        print("[scraper_gha] warning: 0 stream diterima, tidak menulis apa pun.")
        return

    captured_at = dt.datetime.now(dt.timezone.utc).isoformat()
    new_rows = pd.DataFrame([normalize(s, captured_at) for s in streams], columns=COLUMNS)

    os.makedirs(os.path.dirname(LOG_CSV_PATH), exist_ok=True)
    if os.path.exists(LOG_CSV_PATH):
        existing = pd.read_csv(LOG_CSV_PATH)
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows

    combined = prune_old_rows(combined)
    combined.to_csv(LOG_CSV_PATH, index=False)

    print(f"[scraper_gha] {captured_at}: +{len(new_rows)} baris baru, "
          f"total {len(combined)} baris setelah pruning ({LOG_RETENTION_DAYS} hari terakhir).")


if __name__ == "__main__":
    main()
