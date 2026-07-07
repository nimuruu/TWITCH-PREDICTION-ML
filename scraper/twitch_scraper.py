"""
Scraper resmi menggunakan Twitch Helix API.

Polling GET https://api.twitch.tv/helix/streams setiap POLL_INTERVAL_SECONDS,
menyimpan snapshot semua live stream (top N berdasarkan viewer count) sebagai
baris JSON (JSONL) ke file baru per poll di data/raw/.

Folder data/raw/ inilah yang berperan sebagai "sumber streaming": Spark
Structured Streaming akan mem-watch folder ini dan memproses file baru yang
terus muncul.

Menjalankan file ini dalam waktu lama (jam/hari) akan sekaligus:
  1. Membangun dataset historis untuk training (etl/batch_feature_engineering.py)
  2. Menjadi live feed untuk scoring real-time (streaming/structured_streaming_predict.py)

Butuh TWITCH_CLIENT_ID & TWITCH_CLIENT_SECRET di file .env (lihat README).
"""

import os
import sys
import json
import time
import datetime as dt

import requests
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RAW_DATA_DIR  # noqa: E402

load_dotenv()

CLIENT_ID = os.environ.get("TWITCH_CLIENT_ID")
CLIENT_SECRET = os.environ.get("TWITCH_CLIENT_SECRET")

TOKEN_URL = "https://id.twitch.tv/oauth2/token"
STREAMS_URL = "https://api.twitch.tv/helix/streams"

POLL_INTERVAL_SECONDS = 60
PAGE_LIMIT = 100          # max per request diizinkan Helix API
PAGES_PER_POLL = 5        # ambil ~500 stream teratas tiap poll


def get_app_access_token() -> str:
    resp = requests.post(
        TOKEN_URL,
        params={
            "client_id": CLIENT_ID,
            "client_secret": CLIENT_SECRET,
            "grant_type": "client_credentials",
        },
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def fetch_top_streams(token: str) -> list[dict]:
    """Ambil beberapa halaman stream dengan viewer terbanyak (default sort Helix)."""
    headers = {"Authorization": f"Bearer {token}", "Client-Id": CLIENT_ID}
    all_streams = []
    cursor = None

    for _ in range(PAGES_PER_POLL):
        params = {"first": PAGE_LIMIT}
        if cursor:
            params["after"] = cursor

        resp = requests.get(STREAMS_URL, headers=headers, params=params, timeout=10)
        if resp.status_code == 401:
            # token kadaluarsa di tengah jalan -> minta baru dan hentikan poll ini
            raise PermissionError("token expired")
        resp.raise_for_status()
        payload = resp.json()

        all_streams.extend(payload.get("data", []))
        cursor = payload.get("pagination", {}).get("cursor")
        if not cursor:
            break

    return all_streams


def normalize_record(raw: dict, captured_at: str) -> dict:
    return {
        "stream_id": raw["id"],
        "user_login": raw["user_login"],
        "game_id": raw.get("game_id"),
        "game_name": raw.get("game_name") or "unknown",
        "title": raw.get("title", ""),
        "tags": raw.get("tags", []),
        "language": raw.get("language", "unknown"),
        "viewer_count": int(raw.get("viewer_count", 0)),
        "started_at": raw.get("started_at"),
        "captured_at": captured_at,
    }


def run():
    if not CLIENT_ID or not CLIENT_SECRET:
        raise SystemExit(
            "TWITCH_CLIENT_ID / TWITCH_CLIENT_SECRET belum di-set. Isi file .env dulu (lihat README)."
        )

    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    token = get_app_access_token()
    print(f"[scraper] mulai polling tiap {POLL_INTERVAL_SECONDS}s -> {RAW_DATA_DIR}")

    while True:
        captured_at = dt.datetime.now(dt.timezone.utc).isoformat() + "Z"
        try:
            streams = fetch_top_streams(token)
        except PermissionError:
            print("[scraper] token expired, refreshing...")
            token = get_app_access_token()
            continue
        except requests.RequestException as e:
            print(f"[scraper] request gagal: {e}, retry setelah jeda")
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        ts_label = captured_at.replace(":", "").replace("-", "")
        out_path = os.path.join(RAW_DATA_DIR, f"streams_{ts_label}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for raw in streams:
                record = normalize_record(raw, captured_at)
                f.write(json.dumps(record) + "\n")

        print(f"[scraper] {captured_at}: {len(streams)} stream ditulis ke {os.path.basename(out_path)}")
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    run()
