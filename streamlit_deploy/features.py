"""
Feature engineering bersama, dipakai oleh retrain_gha.py (untuk training)
dan app.py (untuk scoring live) -- supaya logikanya tidak duplikat & tidak
diam-diam beda antara training dan inference (sumber klasik "code rusak").
"""

import ast
import numpy as np
import pandas as pd

from config_light import (
    T0_MINUTE, T_EARLY_MINUTE, T_TARGET_MINUTE,
    TIME_TOLERANCE_MINUTES, POPULAR_TAGS,
)


def load_log(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["started_at"] = pd.to_datetime(df["started_at"], utc=True, errors="coerce")
    df["captured_at"] = pd.to_datetime(df["captured_at"], utc=True, errors="coerce")
    df = df.dropna(subset=["stream_id", "started_at", "captured_at"])

    def parse_tags(val):
        if pd.isna(val) or val == "":
            return []
        try:
            parsed = ast.literal_eval(val) if val.strip().startswith("[") else val.split(";")
            return [t for t in parsed if t]
        except (ValueError, SyntaxError):
            return [t for t in str(val).split(";") if t]

    df["tags"] = df["tags"].apply(parse_tags)
    df["elapsed_minutes"] = (df["captured_at"] - df["started_at"]).dt.total_seconds() / 60.0
    return df


def _closest_snapshot(group: pd.DataFrame, target_minute: float):
    """Baris dengan elapsed_minutes paling dekat ke target_minute, dalam toleransi."""
    diffs = (group["elapsed_minutes"] - target_minute).abs()
    within = diffs <= TIME_TOLERANCE_MINUTES
    if not within.any():
        return None
    idx = diffs[within].idxmin()
    return group.loc[idx]


def build_features_for_stream(group: pd.DataFrame):
    """Dari seluruh snapshot historis 1 stream_id, hasilkan 1 baris fitur
    (tanpa label) jika data menit ke-0 dan ke-10 tersedia. Dipakai untuk
    live inference di Streamlit app."""
    group = group.sort_values("elapsed_minutes")

    row_t0 = _closest_snapshot(group, T0_MINUTE)
    row_t10 = _closest_snapshot(group, T_EARLY_MINUTE)
    if row_t0 is None or row_t10 is None:
        return None  # stream masih terlalu baru, belum ada data menit ke-10

    first_row = group.iloc[0]
    tags = first_row["tags"] or []
    num_tags = len(tags)
    has_popular_tag = int(len(set(tags) & POPULAR_TAGS) > 0)

    t0_vc = float(row_t0["viewer_count"])
    t10_vc = float(row_t10["viewer_count"])
    growth_rate = (t10_vc - t0_vc) / float(T_EARLY_MINUTE - T0_MINUTE)
    growth_ratio = t10_vc / (t0_vc + 1.0)

    return {
        "stream_id": first_row["stream_id"],
        "game_name": first_row["game_name"],
        "language": first_row["language"],
        "num_tags": num_tags,
        "has_popular_tag": has_popular_tag,
        "viewer_count_t0": t0_vc,
        "viewer_count_t10": t10_vc,
        "growth_rate_per_min": growth_rate,
        "growth_ratio": growth_ratio,
    }


def build_training_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Bangun dataset training lengkap (dengan label viewer_count_t60) dari
    seluruh log historis. Dipakai oleh retrain_gha.py."""
    rows = []
    for stream_id, group in df.groupby("stream_id"):
        features = build_features_for_stream(group)
        if features is None:
            continue
        row_t60 = _closest_snapshot(group, T_TARGET_MINUTE)
        if row_t60 is None:
            continue  # stream belum berjalan sampai menit ke-60 -> tidak punya label
        features["viewer_count_t60"] = float(row_t60["viewer_count"])
        rows.append(features)

    return pd.DataFrame(rows)


def group_rare_games(df: pd.DataFrame, top_games: list) -> pd.DataFrame:
    df = df.copy()
    df["game_name"] = df["game_name"].where(df["game_name"].isin(top_games), "other")
    return df
