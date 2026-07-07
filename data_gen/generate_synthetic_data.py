"""
Generator data sintetis dengan pola yang realistis, dipakai untuk mencoba
seluruh pipeline (ETL -> training -> streaming) tanpa perlu Twitch API key.

Menghasilkan banyak "stream" virtual, masing-masing dipoll setiap 1 menit
simulasi dari menit ke-0 sampai menit ke-90, lalu ditulis sebagai file JSONL
per timestamp poll ke data/raw/ — persis format yang dihasilkan
scraper/twitch_scraper.py, supaya job ETL & streaming bisa langsung dipakai.

Pola yang disimulasikan:
  - Tiap stream punya "growth regime" acak (lambat / sedang / cepat / viral)
  - viewer_count naik mengikuti kurva logistik + noise, growth rate awal
    berkorelasi dengan viewer_count akhir (menit ke-60)
  - game_name & tags diambil dari daftar populer, stream dengan tag populer
    cenderung tumbuh lebih cepat
"""

import os
import sys
import json
import random
import datetime as dt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RAW_DATA_DIR, POPULAR_TAGS  # noqa: E402

random.seed(42)

GAMES = ["Valorant", "League of Legends", "Just Chatting", "Minecraft",
         "Fortnite", "Counter-Strike 2", "Dota 2", "Grand Theft Auto V", "Apex Legends"]
LANGUAGES = ["en", "id", "pt", "es", "ko"]
ALL_TAGS = list(POPULAR_TAGS) + ["chill", "casual", "musicshow", "cozy", "variety"]

NUM_STREAMS = 400
DURATION_MINUTES = 90
POLL_INTERVAL_MINUTES = 1


def make_stream_profile(stream_idx: int):
    regime = random.choices(
        ["slow", "medium", "fast", "viral"], weights=[0.45, 0.30, 0.18, 0.07]
    )[0]
    base = {
        "slow": (5, 0.15),
        "medium": (20, 0.35),
        "fast": (50, 0.7),
        "viral": (100, 1.4),
    }[regime]
    start_viewers, growth_k = base
    start_viewers += random.randint(-3, 10)
    start_viewers = max(start_viewers, 1)

    num_tags = random.randint(0, 3)
    tags = random.sample(ALL_TAGS, num_tags)
    if regime in ("fast", "viral") and random.random() < 0.6:
        tags.append(random.choice(list(POPULAR_TAGS)))

    return {
        "stream_id": f"synthetic_{stream_idx}",
        "user_login": f"streamer_{stream_idx}",
        "game_name": random.choice(GAMES),
        "language": random.choice(LANGUAGES),
        "tags": list(set(tags)),
        "start_viewers": start_viewers,
        "growth_k": growth_k,
    }


def viewer_count_at(profile, minute: int) -> int:
    """Kurva logistik: naik cepat di awal lalu melandai, plus noise kecil."""
    capacity = profile["start_viewers"] * (1 + profile["growth_k"] * 25)
    k = profile["growth_k"] / 8.0
    midpoint = 20
    logistic = capacity / (1 + pow(2.71828, -k * (minute - midpoint)))
    value = profile["start_viewers"] * 0.3 + logistic
    noise = random.uniform(-0.05, 0.05) * value
    return max(int(value + noise), 0)


def run():
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    profiles = [make_stream_profile(i) for i in range(NUM_STREAMS)]

    # started_at acak dalam beberapa jam terakhir supaya stream "tumpang tindih"
    now = dt.datetime.now(dt.timezone.utc)
    started_at_map = {
        p["stream_id"]: now - dt.timedelta(minutes=random.randint(0, 30))
        for p in profiles
    }

    files_written = 0
    for minute in range(0, DURATION_MINUTES, POLL_INTERVAL_MINUTES):
        captured_at = now + dt.timedelta(minutes=minute)
        captured_at_str = captured_at.isoformat() + "Z"
        rows = []
        for profile in profiles:
            started_at = started_at_map[profile["stream_id"]]
            elapsed = (captured_at - started_at).total_seconds() / 60.0
            if elapsed < 0:
                continue  # belum mulai live
            rows.append({
                "stream_id": profile["stream_id"],
                "user_login": profile["user_login"],
                "game_id": None,
                "game_name": profile["game_name"],
                "title": f"{profile['game_name']} stream",
                "tags": profile["tags"],
                "language": profile["language"],
                "viewer_count": viewer_count_at(profile, int(elapsed)),
                "started_at": started_at.isoformat() + "Z",
                "captured_at": captured_at_str,
            })

        if not rows:
            continue

        ts_label = captured_at_str.replace(":", "").replace("-", "")
        out_path = os.path.join(RAW_DATA_DIR, f"streams_{ts_label}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        files_written += 1

    print(f"[data_gen] selesai: {files_written} file JSONL ditulis ke {RAW_DATA_DIR}")
    print("[data_gen] Tip: untuk mensimulasikan streaming beneran (file muncul bertahap "
          "dari waktu ke waktu), jalankan structured_streaming_predict.py dulu di satu "
          "terminal, lalu copy file-file ini satu-satu dengan jeda ke data/raw/ di terminal lain.")


if __name__ == "__main__":
    run()
